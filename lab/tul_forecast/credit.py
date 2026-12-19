"""Bounded continuation of Twice Learned with matched two-route estimators."""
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
from . import paired


def setup(cfg):
    path = Path(cfg.checkpoint)
    info = read(path.parent/"config.json")
    recipe = OmegaConf.create(info["settings"])
    x, lengths, web, _, sig, _ = train.initialize(recipe)
    check(sig["sources"] == info["source"] and cfg.replicas == 2
          and cfg.start == recipe.until and cfg.end == 15000
          and [v.sibling for v in cfg.arms.values()] == [True, False],
          "source, exposure or estimator mismatch")
    print("Initializing paired continuation", flush=True)
    free, total = torch.cuda.mem_get_info()
    cap = min(cfg.cap_gib*2**30, free-cfg.reserve_gib*2**30)
    check(cap>0, "insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    options = OmegaConf.to_container(cfg, resolve=True)
    sig["credit"] = {k:v for k,v in options.items() if k not in ("out","stop_at","resume")}
    for name in ("credit.py","credit.yaml","paired.py"):
        sig["sources"][name] = sha(Path(__file__).with_name(name))
    models, opts = {}, {}
    for key in cfg.arms:
        m = model.build(recipe,cfg.parent)
        m.backbone.compile_blocks()
        models[key] = m
        opts[key] = make_optimizer(m,recipe)
        check(groups_manifest(opts[key]) == info["optimizer_groups"][cfg.parent],
              "optimizer groups changed")
    if cfg.resume:
        state = restart.restore(Path(cfg.resume),sig,models,opts)
    else:
        check(sha(path)==cfg.checkpoint_sha, "parent checksum mismatch")
        old = torch.load(path,weights_only=False,mmap=True,map_location="cpu")
        check(old["step"] == cfg.start and old["signature"]["settings"] == sig["settings"],
              "incompatible continuation")
        for key,m in models.items():
            m.load_state_dict(old["models"][cfg.parent],strict=True)
            opts[key].load_state_dict(old["opts"][cfg.parent])
        check(len(set(restart.state_digest(models,opts).values()))==1, "unequal starting states")
        state = cfg.start, [], {}, None
    meta = dict(credit=options,parent_config=info,signature=sig,gpu=torch.cuda.get_device_name(),
                start=state[0],cap_bytes=cap,optimizer_groups={k:groups_manifest(o) for k,o in opts.items()})
    return recipe,x,lengths,web,models,opts,sig,state,meta


def advance(cfg,wb,log,recipe,x,lengths,web,models,opts,sig,state,meta):
    out = Path(cfg.out)
    t = recipe.training
    start,curve,history,checked = state
    check(cfg.start<=start<cfg.end and (checked or start<=cfg.witness_step), "unsafe cursor")
    if checked:
        check(sha(Path(checked["path"]))==checked["sha"], "replay evidence changed")
    path = Path(cfg.resume) if cfg.resume else None
    pos = torch.arange(8,t.length,device=recipe.device)
    bins = {k:[] for k in models}
    last = start
    elapsed = curve[-1]["elapsed"] if curve else 0.
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    for i in range(start,cfg.end):
        ids = torch.tensor(x[i],device="cuda",dtype=torch.long)
        keep = pos[None,:] < torch.tensor(lengths[i],device="cuda",dtype=torch.long)[:,None]
        is_web = torch.tensor(web[i],device="cuda")[:,None,None]
        u = torch.rand(len(ids),cfg.replicas,t.length,2,device="cuda",
                       generator=torch.Generator(device="cuda").manual_seed(recipe.policy.seed+i))
        rates = schedule(sig["settings"],t.batch_rows,i)
        if i == cfg.witness_step:
            seen = dict(before=restart.state_digest(models,opts), batch=restart.batch_hash(ids,keep,u))
        initial = {}
        for k,m in models.items():
            opt = opts[k]
            apply_schedule(opt,rates)
            m.backbone.set_step(recipe.base_updates+i)
            opt.zero_grad(set_to_none=True)
            if i == cfg.witness_step:
                with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
                    trace = model.plan(m,ids.repeat_interleave(2,0),u.flatten(0,1),keep.repeat_interleave(2,0))
                    seen[k] = restart.batch_hash(trace.local,trace.full)
                    del trace
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss,ce,stats = paired.objective(m,ids,u,keep,sibling=cfg.arms[k].sibling)
            loss.backward()
            if i == cfg.start:
                initial[k] = [ce.clone(),m.lower.boundary.weight.grad.clone(),m.upper.boundary.weight.grad.clone()]
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(),t.grad_clip,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            metrics = dict(nll=ce.sum(),web_nll=(ce*is_web).sum(),gn=gn,objective=loss.detach(),**stats)
            bins[k].append(torch.stack([v.detach().float() for v in metrics.values()]))
            del loss,ce,stats
        if initial:
            a,b = initial.values()
            changes = [float((l-r).abs().max()) for l,r in zip(a,b,strict=True)]
            restart.seal(out/"initial.json",dict(cost_lower_upper=changes))
            check(changes[0]==0 and min(changes[1:])>0, f"estimator mismatch {changes}")
        step = i+1
        pause = time.time() >= cfg.stop_at or (out.parent/"PAUSE").exists()
        snap = step%t.save_every==0 or step in (cfg.witness_step,cfg.end) or pause
        if not (snap or step%t.log_every==0 or i==cfg.witness_step):
            continue
        torch.cuda.synchronize()
        dt = time.monotonic()-tick
        elapsed += dt
        count = step-last
        distinct = int((lengths[last:step].astype(np.int64)-8).sum())
        web_count = count*6*(t.length-8)
        row = dict(step=step,elapsed=elapsed,lr=rates["lr"],targets=distinct,web_targets=web_count,
                   evaluated_per_arm=distinct*cfg.replicas,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                   pair_tps=count*ids.numel()*len(models)*cfg.replicas/dt)
        for k in models:
            sums = dict(zip(metrics,torch.stack(bins[k]).sum(0).tolist(),strict=True))
            check(len(bins[k])==count and sums["n_scored"]==distinct*cfg.replicas,"wrong exposure")
            sums.update(ce=sums["nll"]/sums["n_scored"],web_ce=sums["web_nll"]/(web_count*cfg.replicas))
            row.update({k+"/"+n:v/count if n in ("gn","objective","rate","policy") else v
                        for n,v in sums.items()})
            bins[k].clear()
        if i==cfg.witness_step:
            if not restart.witness(out,path,recipe,models,opts,seen,row,rates):
                print("Witness recorded. Cold restart required.",flush=True)
                return 75
            checked = dict(path=str(out/"replay.json"),sha=sha(out/"replay.json"))
        last = step
        curve.append(row)
        log.write(json.dumps(row,allow_nan=False)+"\n")
        wb.log(row,step=step)
        print("step",step,"web",{k:round(row[k+"/web_ce"],5) for k in models},
              "positions/s",round(row["pair_tps"]),"peak GiB",round(row["peak_GiB"],2),flush=True)
        if snap:
            path = restart.snapshot(out,sig,step,models,opts,curve,history,checked)
        if pause or step==cfg.end:
            restart.seal(out/"summary.json",dict(complete=step==cfg.end,step=step,wandb=wb.id,
                         checkpoint=str(path),replay=checked,distinct=sum(r["targets"] for r in curve),
                         web_distinct=sum(r["web_targets"] for r in curve),elapsed=elapsed))
            print("training complete" if step==cfg.end else "window sealed",step,flush=True)
            return 0
        tick = time.monotonic()
    raise RuntimeError("no stop record")


@hydra.main(config_path=".",config_name="credit",version_base=None)
def main(cfg):
    args = setup(cfg)
    out = Path(cfg.out)
    restart.seal(out/"config.json",args[-1])
    with wandb.init(project=args[0].project,dir=str(out),mode="offline",name=out.name,config=args[-1]) as wb, (
            out/"metrics.jsonl").open("x",buffering=1) as log:
        code = advance(cfg,wb,log,*args)
    if code:
        raise SystemExit(code)


if __name__=="__main__":
    main()
