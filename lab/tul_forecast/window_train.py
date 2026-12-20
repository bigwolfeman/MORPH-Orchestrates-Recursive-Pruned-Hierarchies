"""Matched continuation workers for bounded gates and frozen-route corrections."""
import json
from pathlib import Path
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from experiments.runtime import apply_schedule, schedule
from lxtul.build import make_optimizer
from lxtul.pcalm.train_lm import groups_manifest
from lab.tul_stages import model, restart, train
from unpack import check, read, sha
from . import bounded, forecast, gate
from .inherit import inherit


class Gates:
    sources = ("bounded.py", "fast.yaml", "gate.yaml", "test_batched.py")
    validate = staticmethod(gate.validate)

    @staticmethod
    def build(cfg, recipe, old, key):
        check(tuple(cfg.arms)==forecast.GATES and cfg.route_precision=="bf16"
              and cfg.teacher=="bounded_replay", "wrong gate configuration")
        m = parent(cfg,recipe,old)
        forecast.attach(m,key,cfg.adapter)
        opt = make_optimizer(m,recipe) if cfg.resume else inherit(m,recipe,old["opts"][cfg.parent])
        return m,opt

    @staticmethod
    def objective(cfg,m,ids,u,keep,shared):
        evidence,r = bounded.observe(m,ids,u,keep,limit=cfg.pass_limit)
        check(r["residual_rate"] <= cfg.residual_limit, f"bf16 residual above tolerance {r}")
        loss,ce,stats = bounded.train_cost(m,ids,u,keep,evidence)
        for name, value in (("teacher_passes",r["observed_passes"]),("eligible",r["eligible"]),
                            ("residual",r["residual"]),("affected_batches",int(r["residual"]>0))):
            stats[name] = ids.new_tensor(value)
        return loss,ce,stats,evidence.local,evidence.full


def parent(cfg,recipe,old):
    m = model.build(recipe,cfg.parent)
    m.load_state_dict(old["models"][cfg.parent],strict=True)
    torch.manual_seed(cfg.adapter_seed)
    return m


def setup(cfg, backend):
    path = Path(cfg.checkpoint)
    info = read(path.parent/"config.json")
    recipe = OmegaConf.create(info["settings"])
    x,n,web,_,sig,_ = train.initialize(recipe)
    check(sig["sources"]==info["source"] and cfg.parent=="learned_revision" and
          cfg.start==recipe.until==12000 and cfg.end==15000 and cfg.witness_step==12004,
          "source or continuation mismatch")
    free,total = torch.cuda.mem_get_info()
    cap = min(cfg.cap_gib*2**30, free-cfg.reserve_gib*2**30)
    check(cap>0,"insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    options = OmegaConf.to_container(cfg,resolve=True)
    sig[cfg.comparison] = {k:v for k,v in options.items() if k not in ("out","stop_at","resume")}
    for name in ("window_train.py","gate.py","inherit.py","batched.py","forecast.py","checks.py",*backend.sources):
        sig["sources"][name] = sha(Path(__file__).with_name(name))
    sig["sources"]["cache.py"] = sha(Path(train.__file__).with_name("cache.py"))
    check(sha(path)==cfg.checkpoint_sha,"wrong 12k source")
    old = torch.load(path,weights_only=False,mmap=True,map_location="cpu")
    check(old["step"]==cfg.start and old["signature"]["settings"]==sig["settings"],"wrong recipe")
    models,opts = {},{}
    for k in cfg.arms:
        models[k],opts[k] = backend.build(cfg,recipe,old,k)
    if cfg.resume:
        state = restart.restore(Path(cfg.resume),sig,models,opts)
    else:
        if cfg.comparison == "factorial":
            # Only optimizer slots for the trainable subspace should exist.
            expected = next(iter(models.values())).state_dict()
            for k, m in models.items():
                actual = m.state_dict()
                check(actual.keys() == expected.keys() and all(
                    torch.equal(t, actual[name]) for name,t in expected.items()),
                    f"{k}: mismatched initial tensors")
        else:
            check(len(set(restart.state_digest(models,opts).values()))==1,"different initial weights or moments")
        state = cfg.start,[],{},None
    meta = dict(settings=options,parent_config=info,signature=sig,gpu=torch.cuda.get_device_name(),
                start=state[0],cap_bytes=cap,optimizer_groups={k:groups_manifest(o) for k,o in opts.items()},
                params={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()})
    return recipe,(x,n,web),sig,models,opts,state,meta

def advance(cfg, backend, wb, log, recipe, data, sig, models, opts, state, meta):
    out = Path(cfg.out)
    start, curve, history, checked = state
    path = Path(cfg.resume) if cfg.resume else None
    check(cfg.start <= start < cfg.end and (checked or start <= cfg.witness_step), "invalid cursor")
    if checked:
        check(sha(checked["path"]) == checked["sha"], "replay changed")
    if start == cfg.start:
        history["parity"] = backend.validate(cfg, recipe, data, models, wb)
    else:
        check(sha(history["parity"]["path"]) == history["parity"]["sha"], "gate evidence changed")
    if time.time() >= cfg.stop_at:
        print("No time for a new update", flush=True)
        return 0
    for m in models.values():
        m.backbone.compile_blocks()
    if start == cfg.witness_step and not path.with_name("witness.digest.json").exists():
        path = restart.snapshot(out, sig, start, models, opts, curve, history, checked)
    t = recipe.training
    bins = {k:[] for k in models}
    elapsed = curve[-1]["elapsed"] if curve else 0.
    last = start
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    for i in range(start, cfg.end):
        ids, keep, web, u = gate.batch(recipe, data, i)
        rates = schedule(sig["settings"], t.batch_rows, i)
        if i == cfg.witness_step:
            seen = dict(before=restart.state_digest(models, opts), batch=restart.batch_hash(ids, keep, u))
        changes, shared = {}, {}
        for k, m in models.items():
            opt = opts[k]
            apply_schedule(opt, rates)
            m.backbone.set_step(recipe.base_updates + i)
            opt.zero_grad(set_to_none=True)
            if i == cfg.start:
                before = [p.detach().clone() for p in m.forecast.parameters()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, ce, stats, local, full = backend.objective(cfg, m, ids, u, keep, shared)
            if i == cfg.witness_step:
                seen[k] = restart.batch_hash(local, full)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), t.grad_clip, error_if_nonfinite=True)
            opt.step()
            if i == cfg.start:
                changes[k] = [float((p.detach()-old).abs().max())
                              for p,old in zip(m.forecast.parameters(),before,strict=True)]
                check(min(changes[k]) > 0, f"no projection update for {k}")
            opt.zero_grad(set_to_none=True)
            metrics = dict(nll=ce.sum(), web_nll=(ce*web[:,None]).sum(), norm=norm,
                           objective=loss.detach(), **stats)
            bins[k].append(torch.stack([v.detach().float() for v in metrics.values()]))
            del loss, ce, stats, local, full
        if changes:
            restart.seal(out/"updates.json", changes)
        step = i + 1
        # The first sealed state must support the cross-process replay.
        pause = (time.time() >= cfg.stop_at or (out.parent/"PAUSE").exists()) and step > cfg.witness_step
        snap = step % t.save_every == 0 or step in (cfg.witness_step, cfg.end) or pause
        if not (snap or step % t.log_every == 0 or i == cfg.witness_step):
            continue
        torch.cuda.synchronize()
        dt = time.monotonic() - tick
        elapsed += dt
        count = step - last
        targets = int((data[1][last:step].astype(np.int64) - 8).sum())
        web_count = count * 6 * (t.length - 8)
        row = dict(step=step, elapsed=elapsed, lr=rates["lr"], targets=targets,
                   web_targets=web_count, peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                   pair_tps=count * ids.numel() * len(models) / dt)
        for k in models:
            sums = dict(zip(metrics, torch.stack(bins[k]).sum(0).tolist(), strict=True))
            check(len(bins[k]) == count and sums["n_scored"] == targets, "wrong exposure")
            sums.update(ce=sums["nll"]/targets, web_ce=sums["web_nll"]/web_count)
            means = ("norm","rate","objective","policy","teacher_passes")
            row.update({k+"/"+n:v/count if n in means else v for n,v in sums.items()})
            bins[k].clear()
        last = step
        if i == cfg.witness_step:
            if not restart.witness(out, path, recipe, models, opts, seen, row, rates):
                print("Reference saved, cold restart required", flush=True)
                return 75
            checked = dict(path=str(out/"replay.json"), sha=sha(out/"replay.json"))
        curve.append(row)
        log.write(json.dumps(row, allow_nan=False)+"\n")
        wb.log(row, step=step)
        print("step", step, "web", {k:round(row[k+"/web_ce"],5) for k in models},
              "teacher passes", row[next(iter(models))+"/teacher_passes"],
              "positions/s", round(row["pair_tps"]), flush=True)
        if snap:
            path = restart.snapshot(out, sig, step, models, opts, curve, history, checked)
        if pause or step == cfg.end:
            restart.seal(out/"summary.json", dict(complete=step==cfg.end, step=step, wandb=wb.id,
                         checkpoint=str(path), replay=checked, history=history, elapsed=elapsed,
                         distinct=sum(r["targets"] for r in curve),
                         web_distinct=sum(r["web_targets"] for r in curve)))
            print("window sealed",step,flush=True)
            return 0
        tick = time.monotonic()
    raise RuntimeError("no stop record")


@hydra.main(config_path=".", config_name="fast", version_base=None)
def main(cfg):
    if cfg.comparison == "gate":
        backend = Gates
    elif cfg.comparison == "factorial":
        from .factorial import Factorial
        backend = Factorial
    elif cfg.comparison == "reset":
        from .reset_job import Resets
        backend = Resets
    elif cfg.comparison == "local":
        from .local_job import Corrections
        backend = Corrections
    else:
        raise ValueError(f"unknown comparison {cfg.comparison}")
    args = setup(cfg, backend)
    out = Path(cfg.out)
    restart.seal(out/"config.json",args[-1])
    with wandb.init(project=args[0].project,dir=str(out),mode="offline",name=out.name,config=args[-1]) as wb, (
            out/"metrics.jsonl").open("x",buffering=1) as log:
        code = advance(cfg,backend,wb,log,*args)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
