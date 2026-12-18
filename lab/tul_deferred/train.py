"""Match language-model exposure and learn when the four-token return pays for an early call."""
from pathlib import Path
import time
import json
import hydra
import torch
import wandb
from omegaconf import OmegaConf
import score_active as reference
from lab.tul_stores.train import runtime, archive, load, training_data, signature, metadata
from lab.tul_deferred.model import objective, attach
from lxtul.build import make_optimizer
from lxtul.pcalm.compile_check import grad_check
from lxtul.pcalm.train_lm import groups_manifest
from experiments.runtime import apply_schedule, schedule
from unpack import check, parent, save, sha


HERE = Path(__file__).resolve().parent


def experiment(cfg):
    config = signature(cfg)
    config["files"].update({"deferred/"+f:sha(HERE/f) for f in
                            ("train.py", "deferred.yaml", "model.py", "paired.py")})
    return config


class Arm:
    def __init__(self, cfg, key):
        torch.manual_seed(cfg.seed)
        m, _ = parent(cfg, "cpu")
        self.model = m.to(cfg.device).train()
        m.backbone.compile_blocks()
        self.net = make_optimizer(m, cfg)
        self.stream = torch.cuda.Stream()
        # Attach after optimizer construction. The detached head has a separate
        # optimizer. Never change the language model via action-value gradients.
        attach(m, cfg, key)
        self.actor = None
        self.watched = {"core":m.backbone.blocks[0].q_proj.weight, "input":next(m.chunk_in.parameters()),
                        "read":m.detail.gate, "mouth":m.mouth.cond_proj.weight}
        if m.trigger is not None:
            d = cfg.deferred
            self.actor = torch.optim.AdamW(m.trigger.parameters(), lr=d.policy_lr, betas=d.policy_betas,
                       eps=d.policy_epsilon, weight_decay=d.policy_weight_decay)
            self.watched["trigger"] = m.trigger.net[-1].weight
        self.clipped = [p for g in self.net.param_groups for p in g["params"]]
        if self.actor:
            check({id(p) for p in self.clipped}.isdisjoint(id(p) for p in m.trigger.parameters()),
                  "actor must not share an optimizer")
        self.stats = []

    def restore(self, state):
        self.model.load_state_dict(state["model"], strict=True)
        self.net.load_state_dict(state["net"])
        if self.actor:
            self.actor.load_state_dict(state["actor"])

    def snapshot(self, final=False):
        data = {"model":self.model.state_dict()}
        if not final:
            data["net"] = self.net.state_dict()
            if self.actor:
                data["actor"] = self.actor.state_dict()
        return data

    def compute(self, x, keep):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, policy, costs, stats = objective(self.model, x, keep)
        return (loss if policy is None else loss+policy), costs, stats

    def update(self, cfg, x, keep, values):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.model.zero_grad(set_to_none=True)
            apply_schedule(self.net, values)
            loss, costs, counts = self.compute(x, keep)
            loss.backward()
            clip = torch.nn.utils.clip_grad_norm_
            gn = clip(self.clipped, cfg.training.grad_clip, error_if_nonfinite=True)
            if self.actor:
                clip(self.model.trigger.parameters(), cfg.deferred.policy_clip, error_if_nonfinite=True)
                self.actor.step()
            self.net.step()
            self.stats.append(torch.cat([costs.sum((0,1)),keep.sum((0,1)).float(),counts,gn.detach().view(1)]))

    def summarize(self):
        n = len(self.stats)
        totals = torch.stack(self.stats).sum(0)
        self.stats.clear()
        row = dict(ce=float(totals[:8].sum()/totals[8:16].sum()), late=float(totals[4:8].sum()/totals[12:16].sum()),
                   norm=float(totals[-1]/n))
        if self.actor:
            check(totals[16] > 0, "missing returns")
            row.update(refresh=float(totals[17]/totals[16]),profitable=float(totals[18]/totals[16]),
                       saving=float(totals[19]/totals[16]))
        return row


@hydra.main(config_path=".", config_name="deferred", version_base=None)
def main(cfg):
    keys = runtime(cfg)
    check(cfg.action == "train" and cfg.training.compile and cfg.trained is None, "wrong task")
    out, t = Path(cfg.out), cfg.training
    ids, lengths = training_data(cfg)
    sig = experiment(cfg)
    arms = {k:Arm(cfg,k) for k in keys}
    start, curve, elapsed = 0, [], 0.
    if cfg.resume:
        saved = load(Path(cfg.resume), sig)
        start, curve, elapsed = saved["step"], saved["curve"], saved["elapsed"]
        check(0 < start < t.steps and curve[-1]["step"] == start, "invalid checkpoint")
        for k,a in arms.items():
            a.restore(saved["arms"][k])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    info = metadata(cfg,keys)
    info.update(source=sig["files"], first_step=start, optimizer_groups={k:groups_manifest(a.net)
              for k,a in arms.items()}, parameters={k:sum(p.numel() for p in a.model.parameters())
              for k,a in arms.items()})
    save(out/"config.json",info)
    print("loaded", info["arms"], start, flush=True)
    with wandb.init(project=cfg.project, mode="offline", dir=str(out), name=out.name, config=info) as wb, (
            out/"metrics.jsonl").open("x",buffering=1) as log:
        positions = torch.arange(8, t.length, device=cfg.device)
        for i in range(start,t.steps):
            x = torch.tensor(ids[i], dtype=torch.long, device=cfg.device)
            n = torch.tensor(lengths[i], dtype=torch.long, device=cfg.device)
            keep = (positions[None] < n[:,None]).unflatten(1,(-1,8))
            for a in arms.values():
                a.model.backbone.set_step(i)
            values = schedule(sig["settings"],t.batch_rows,i)
            for name in ("lr","muon_lr"):
                values[name] *= min(1.,(i+1)/t.warmup_steps)
            if i == start:
                gates = {}
                for k,a in arms.items():
                    gates[k] = grad_check(a.model,lambda:a.compute(x,keep)[0],t.compile_check_tol)
                    print("gradient gate",k,gates[k],flush=True)
                save(out/"gate.json",gates)
                before = {(k,n):p.detach().clone() for k,a in arms.items() for n,p in a.watched.items()}
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                clock = time.monotonic()
            for a in arms.values():
                a.update(cfg,x,keep,values)
            torch.cuda.synchronize()
            if i == start:
                updates = {k:{name:float((p.detach()-before[k,name]).abs().max()) for name,p in a.watched.items()}
                           for k,a in arms.items()}
                save(out/"updates.json", updates)
                check(all(v>0 for d in updates.values() for v in d.values()), "missing updates")
                print("updates",updates,flush=True)
                del before
            time.sleep(cfg.rest_seconds)
            step = i+1
            checkpoint = step == cfg.training.log_every*2 or step%t.save_every == 0
            if step%t.log_every == 0 or step == t.steps or checkpoint:
                delta = time.monotonic()-clock
                elapsed += delta
                row = dict(step=step,elapsed=elapsed,lr=values["lr"],
                           pair_tps=len(arms)*x.numel()*len(arms[keys[0]].stats)/delta,
                           peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                for k,a in arms.items():
                    row.update({k+"/"+label:value for label,value in a.summarize().items()})
                curve.append(row)
                log.write(json.dumps(row,allow_nan=False)+"\n")
                wb.log(row,step=step)
                print("step",step, {k:round(row[k+"/ce"],5) for k in keys},"refresh",
                      round(row["triggered/refresh"],4),"total tok/s",int(row["pair_tps"]),flush=True)
                if checkpoint and step < t.steps:
                    archive(out/f"step{step}.pt",dict(signature=sig,step=step,curve=curve,elapsed=elapsed,
                        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                        arms={k:a.snapshot() for k,a in arms.items()}))
                clock = time.monotonic()
        check(curve[-1]["step"] == t.steps,"missing updates")
        save(out/"curve.json",curve)
        digest = archive(out/"final.pt",dict(signature=sig,step=t.steps,
                         arms={k:a.snapshot(final=True) for k,a in arms.items()}))
        save(out/"summary.json",dict(complete=True,trained_steps=t.steps,keys=keys,scored_per_arm=cfg.scored,
            peak_GiB=max(r["peak_GiB"] for r in curve),wandb=wb.id,data_sha=cfg.stream_sha,sha=digest,
            seconds=elapsed,pair_tps=len(arms)*ids.size/elapsed))
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
