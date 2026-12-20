"""Independent paired readout worker. The two-stage control jobs remain untouched."""
import fcntl
import json
from pathlib import Path
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from experiments.runtime import apply_schedule, schedule
from lab.tul_stages import restart, train as parent
from lxtul.build import make_optimizer
from lxtul.pcalm.train_lm import groups_manifest
from unpack import check, read, sha
from . import checks, evaluate, model


HERE = Path(__file__).resolve().parent


class Pause(InterruptedError):
    """Checkpoint available or user stopped before the first update."""


def paused(cfg):
    root = Path(cfg.out).parent
    if (root/"STOP").exists():
        raise InterruptedError("operator requested immediate stop")
    return time.time() >= cfg.stop_at or (root/"PAUSE").exists()


def setup(cfg):
    check(Path(cfg.out).is_absolute() and cfg.pair=="readout"
          and cfg.until==12000 and list(cfg.eval_steps)==[0,3000,6000,12000]
          and cfg.training.warmup_steps==128 and cfg.training.save_every==750 and cfg.replay.step==32,
          "readout exposure differs from parent")
    x, lengths, web, names, sig, data = parent.initialize(cfg)
    check(tuple(names)==tuple(cfg.readout.names)==model.ARMS and cfg.validation.prefix%4==0,
          "wrong arm order or position alignment")
    sig["settings"].pop("stop_at")
    for file in ("readout.yaml","model.py","cache.py","checks.py","evaluate.py","train.py"):
        sig["sources"]["readout/"+file] = sha(HERE/file)
    sig["sources"]["cache.py"] = sha(HERE.parent/"tul_stages/cache.py")
    sig["sources"]["tokenizer"] = sha(cfg.samples.tokenizer)
    free,total = torch.cuda.mem_get_info()
    cap = min(cfg.cap_gib*(1<<30), free-cfg.reserve_gib*(1<<30))
    check(cap > 0, "insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    machines, opts = {}, {}
    for k in names:
        m = model.build(cfg,k)
        machines[k],opts[k] = m,make_optimizer(m,cfg)
    if cfg.resume:
        state = restart.restore(Path(cfg.resume),sig,machines,opts)
        start, _, history, checked = state
        check(0 < start <= cfg.until and (checked or start <= cfg.replay.step), "invalid resume cursor")
        if checked:
            check(sha(checked["path"]) == checked["sha"], "changed replay witness")
        for previous in history.values():
            path = Path(previous["folder"])/"summary.json"
            check(sha(path) == previous["sha"] and sha(path.parent/"scores.npz") == read(path)["sha"],
                  "held-out archive changed")
    else:
        check(len(set(restart.state_digest(machines,opts).values())) == 1,
              "readout partners have unequal initial weights")
        state = (0,[],{},None)
    info = dict(settings=OmegaConf.to_container(cfg,resolve=True),start=state[0],
                parent=read(Path(cfg.parent)/"config.json"),stream=data,
                data_recipe=read(Path(cfg.stream)/"config.json"),signature=sig,
                params={k:sum(p.numel() for p in m.parameters()) for k,m in machines.items()},
                optimizer_groups={k:groups_manifest(opt) for k,opt in opts.items()},
                readout_costs=model.counts(cfg.readout),gpu=torch.cuda.get_device_name(),
                initial_free=free,cap_bytes=cap)
    return (x,lengths,web),sig,machines,opts,state,info


def batch(cfg, stream, i):
    x,n,web = stream
    ids = torch.tensor(x[i],device=cfg.device,dtype=torch.long)
    lengths = torch.tensor(n[i],device=cfg.device,dtype=torch.long)
    keep = torch.arange(8,ids.size(1),device=cfg.device) < lengths[:,None]
    is_web = torch.tensor(web[i],device=cfg.device)[:,None]
    rng = torch.Generator(device=cfg.device).manual_seed(cfg.policy.seed+i)
    tape = torch.rand(*ids.shape,2,device=cfg.device,generator=rng)
    return ids, tape, keep, is_web


def validation(cfg,machines,history,step,wb):
    def guard():
        if paused(cfg):
            raise Pause("interrupted validation")
    guard()
    folder = Path(cfg.out)/f"at{step}"
    folder.mkdir()
    for m in machines.values():
        m.eval()
        m.backbone.set_step(cfg.base_updates+step)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            history[str(step)] = evaluate.evaluate(cfg,machines,folder,wb,step,guard)
    finally:
        for m in machines.values():
            m.train()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run(cfg,wb,log,stream,sig,machines,opts,state,info):
    out = Path(cfg.out)
    cursor,curve,history,checked = state
    path = Path(cfg.resume) if cfg.resume else None
    t = cfg.training
    elapsed = curve[-1]["elapsed"] if curve else 0.
    started = last = cursor
    names = tuple(machines)
    streams = {k:torch.cuda.Stream() for k in names}
    bins = {k:[] for k in names}
    if cursor == cfg.replay.step and not path.with_name("witness.digest.json").exists():
        path = restart.snapshot(out,sig,cursor,machines,opts,curve,history,checked)
    try:
        if cursor in cfg.eval_steps and str(cursor) not in history:
            validation(cfg,machines,history,cursor,wb)
        if cursor < cfg.until:
            for m in machines.values():
                m.backbone.compile_blocks()
            ids,u,keep,_ = batch(cfg,stream,cursor)
            gates = {}
            for k,m in machines.items():
                if paused(cfg):
                    raise Pause("operator pause before gradient check")
                m.backbone.set_step(cfg.base_updates+cursor)
                gates[k] = checks.gradients(m,ids,u,keep,cfg)
                print("gradient check",k,gates[k],flush=True)
            restart.seal(out/"gradients.json",gates)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        for i in range(cursor,cfg.until):
            ids,u,keep,web = batch(cfg,stream,i)
            rates = schedule(sig["settings"],t.batch_rows,i)
            for field in ("lr","muon_lr"):
                rates[field] *= min(1., (i+1)/t.warmup_steps)
            for k,m in machines.items():
                m.backbone.set_step(cfg.base_updates+i)
                apply_schedule(opts[k],rates)
            if i == started:
                if paused(cfg):
                    raise Pause("operator pause before update")
                before = {(k,n):p.detach().clone() for k,m in machines.items()
                          for n,p in checks.watch(m).items()}
            if i == cfg.replay.step:
                seen = dict(batch=restart.batch_hash(ids,keep,u,web),before=restart.state_digest(machines,opts))
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    for k,m in machines.items():
                        trace = model.stages.plan(m,ids,u,keep=keep)
                        seen[k] = restart.batch_hash(trace.local,trace.full)
                restart.seal(out/"before_update.json",seen)
            # Same stream concurrency as the two-stage pair. Both models see
            # the same immutable inputs, masks and schedule, no accumulation.
            for k,m in machines.items():
                worker, opt = streams[k],opts[k]
                worker.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(worker):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss,ce,stats = model.objective(m,ids,u,keep)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(m.parameters(),t.grad_clip,error_if_nonfinite=True)
                    opt.step()
                    metrics = dict(nll=ce.sum(),targets=keep.sum(),web_nll=(ce*web).sum(),
                                   web_targets=(keep & web).sum(),gn=gn,objective=loss.detach(),**stats)
                    bins[k].append(torch.stack([v.detach().float() for v in metrics.values()]))
                    del loss,ce,stats
            torch.cuda.synchronize()
            if i == started:
                changes = {k:{name:float((p.detach()-before[k,name]).abs().max())
                              for name,p in checks.watch(m).items()} for k,m in machines.items()}
                restart.seal(out/"updates.json",changes)
                check(all(value > 0 for items in changes.values() for value in items.values()),
                      "missing candidate, selector or original parameter update")
                del before
            cursor = i+1
            pause = paused(cfg)
            snap = cursor == cfg.replay.step or cursor%t.save_every == 0 or cursor in cfg.eval_steps or pause
            if not (snap or cursor%t.log_every == 0 or i == cfg.replay.step):
                continue
            dt = time.monotonic()-tick
            elapsed += dt
            row = dict(step=cursor,lr=rates["lr"],elapsed=elapsed,
                       pair_tps=(cursor-last)*len(names)*ids.numel()/dt,
                       peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            expected = int((stream[1][last:cursor].astype(np.int64)-8).sum())
            for k in names:
                sums = dict(zip(metrics,torch.stack(bins[k]).sum(0).tolist(),strict=True))
                count = len(bins[k])
                check(count==cursor-last and sums["targets"]==expected==sums["n_scored"]
                      and sums["web_targets"]==count*6*1016, "unequal training exposure")
                sums.update(ce=sums["nll"]/expected,web_ce=sums["web_nll"]/sums["web_targets"])
                row.update({k+"/"+a:v/count if a in ("gn","objective","policy","rate") else v
                            for a,v in sums.items()})
                bins[k].clear()
            last = cursor
            if i == cfg.replay.step:
                if not restart.witness(out,path,cfg,machines,opts,seen,row,rates):
                    print("Reference update recorded. Restart from",path,flush=True)
                    return 75
                checked = dict(path=str(out/"replay.json"),sha=sha(out/"replay.json"))
            curve.append(row)
            log.write(json.dumps(row,allow_nan=False)+"\n")
            wb.log(row)
            print("step",cursor,"web",{k:round(row[k+"/web_ce"],5) for k in names},
                  "positions/s",int(row["pair_tps"]),flush=True)
            if snap:
                path = restart.snapshot(out,sig,cursor,machines,opts,curve,history,checked)
            if pause:
                raise Pause("operator pause at checkpoint")
            if cursor in cfg.eval_steps:
                for opt in opts.values():
                    opt.zero_grad(set_to_none=True)
                validation(cfg,machines,history,cursor,wb)
            tick = time.monotonic()
    except Pause as reason:
        restart.seal(out/"summary.json",dict(complete=False,reason=str(reason),step=cursor,wandb=wb.id,
                     checkpoint=str(path) if path else None,history=history,replay=checked))
        print(reason,cursor,path,flush=True)
        return 0
    check(cursor == cfg.until and checked and sha(checked["path"]) == checked["sha"]
          and set(history)=={str(i) for i in cfg.eval_steps}, "missing replay or evaluation")
    web_scored = sum(row[names[0]+"/web_targets"] for row in curve)
    check(web_scored == 73152000, "wrong 12k web count")
    restart.seal(out/"curve.json",curve)
    restart.seal(out/"summary.json",dict(complete=True,step=cursor,wandb=wb.id,keys=names,history=history,
                 checkpoint=str(path),replay=checked,data_sha=cfg.stream_sha,
                 scored=sum(row[names[0]+"/targets"] for row in curve),web_scored=int(web_scored),
                 positions_per_arm=cursor*t.batch_rows*t.length,peak_GiB=max(r["peak_GiB"] for r in curve),
                 pair_tps=cursor*len(names)*t.batch_rows*t.length/elapsed))
    print("Readout pair complete",cursor,flush=True)
    return 0


@hydra.main(config_path=".",config_name="readout",version_base=None)
def main(cfg):
    check(not paused(cfg), "stop before worker setup")
    out = Path(cfg.out)
    with (Path.home()/"morph-scratch/gpu.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        args = setup(cfg)
        info = args[-1]
        restart.seal(out/"config.json",info)
        with wandb.init(project=cfg.project,mode="offline",name=out.name,dir=str(out),config=info) as wb, (
                out/"metrics.jsonl").open("x",buffering=1) as log:
            code = run(cfg,wb,log,*args)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
