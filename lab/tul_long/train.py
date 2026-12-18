"""Continue the trained storage pair with fresh data. Measure before moving past each milestone."""
import json
from pathlib import Path
import time

import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

from lab.tul_stores import train as base
from lab.tul_long.quality import evaluate
from unpack import check, save, read, sha


def fingerprint(cfg):
    info = base.signature(cfg)
    for name in ("long.yaml", "train.py", "stream.py", "quality.py"):
        info["files"]["long/"+name] = sha(Path(__file__).with_name(name))
    return info


def pair(cfg, keys, sig):
    if cfg.resume:
        state = base.load(Path(cfg.resume), sig)
    else:
        folder = Path(cfg.history.root)/cfg.history.training
        summary = read(folder/"summary.json")
        check(summary["sha"] == cfg.history.previous_sha == read(folder/"final.digest.json")["sha"]
              and summary["data_sha"] == cfg.previous_sha and summary["keys"] == keys
              and summary["scored_per_arm"] == cfg.previous_scored, "baseline mismatch")
        old = OmegaConf.create(read(folder/"config.json")["settings"])
        check(cfg.design == old.design and cfg.seed == old.seed and cfg.optimizer == old.optimizer and
              cfg.policy.seed == old.policy.seed + cfg.previous_steps and
              cfg.policy.eval_draw_seed == old.policy.eval_draw_seed and
              all(cfg.variants[k]==old.variants[k] for k in keys), "architecture or policy drift")
        state = base.load(folder/"final.pt", base.signature(old))
        check(state["step"] == cfg.previous_steps,"unexpected warm start")
    models, opts, streams = {}, {}, {}
    for key in keys:
        model = base.build(cfg,key)
        model.load_state_dict(state["models"][key], strict=True)
        model.train()
        model.backbone.compile_blocks()
        opt = base.make_optimizer(model,cfg)
        if cfg.resume:
            opt.load_state_dict(state["opts"][key])
        models[key],opts[key],streams[key] = model,opt,torch.cuda.Stream()
    if cfg.resume:
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, curve, elapsed = state["step"],state["curve"],state["elapsed"]
        check(0 < start <= cfg.training.steps and curve[-1]["step"]==start,"bad restart")
    else:
        start,curve,elapsed = 0,[],0.
    return models,opts,streams,start,curve,elapsed


def validation(cfg,models,wb,step,out,scored):
    total = cfg.previous_steps+step
    stage = out/f"at{total}"
    stage.mkdir()
    print("held-out evaluation",total,flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for model in models.values():
        model.eval()
    # Use identical eager measurement math to the previous all-active comparison.
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        result = evaluate(cfg,models,stage,wb)
    result.update(total_steps=total, fresh_steps=step, fresh_scored=scored,
                  previous_scored=cfg.previous_scored, stream_sha=cfg.stream_sha,
                  complete=True,wandb=wb.id)
    save(stage/"summary.json",result)
    for model in models.values():
        model.train()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("validated",total,result["interaction"],flush=True)


@hydra.main(config_path=".",config_name="long",version_base=None)
def main(cfg):
    source = read(Path(cfg.stream)/"summary.json")
    check(source["complete"] and cfg.previous_steps==3000 and cfg.training.steps==9000 and
          cfg.history.optimizer=="reset_both_once" and cfg.training.compile, "wrong extension")
    cfg.stream_sha,cfg.scored = source["data_sha"],source["scored"]
    keys = base.runtime(cfg)
    sig = fingerprint(cfg)
    t, out = cfg.training,Path(cfg.out)
    data, lengths = base.training_data(cfg)
    count = lambda j:int(lengths[:j].astype(np.int64).sum()-8*lengths[:j].size)
    models,opts,streams,start,curve,elapsed = pair(cfg,keys,sig)
    meta = base.metadata(cfg,keys)
    meta.update(source=sig["files"],preparation=source,first_step=start,
                optimizer_groups={k:base.groups_manifest(o) for k,o in opts.items()})
    save(out/"config.json",meta)
    print("starting",keys,"from",start+cfg.previous_steps,"fresh stream",cfg.stream_sha,flush=True)
    with wandb.init(project=cfg.project,mode="offline",name=out.name,dir=str(out),config=meta) as wb, (
            out/"metrics.jsonl").open("x",buffering=1) as log:
        if start in cfg.history.checkpoints:
            validation(cfg,models,wb,start,out,count(start))
        bins = {k:[] for k in keys}
        positions = torch.arange(8,t.length,device=cfg.device)
        cuts = torch.arange(2,7,device=cfg.device)
        torch.cuda.synchronize()
        for i in range(start,t.steps):
            ids = torch.tensor(data[i],device=cfg.device,dtype=torch.long)
            n = torch.tensor(lengths[i],device=cfg.device,dtype=torch.long)
            keep = (positions[None]<n[:,None]).unflatten(1,(-1,8))
            draws = torch.rand(len(ids),t.length//8,5,device=cfg.device,
                               generator=torch.Generator(device=cfg.device).manual_seed(cfg.policy.seed+i))
            values = base.schedule(sig["settings"], t.batch_rows,i)
            for name in ("lr","muon_lr"):
                values[name] *= min(1.,(i+1)/t.warmup_steps)
            def forward(m):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    return base.objective(m,ids,draws,keep)
            for key in keys:
                models[key].backbone.set_step(i+cfg.previous_steps)
                base.apply_schedule(opts[key],values)
            if i==start:
                gates = {}
                for k,m in models.items():
                    gates[k] = base.grad_check(m,lambda:forward(m)[0],t.compile_check_tol)
                    print("gradient gate",k,gates[k],flush=True)
                save(out/"gate.json",gates)
                before = {(k,a):p.detach().clone() for k,m in models.items() for a,p in base.watch(m).items()}
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                clock=time.monotonic()
            for k in keys:
                m,opt,stream = models[k],opts[k],streams[k]
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    opt.zero_grad(set_to_none=True)
                    loss,ce,split=forward(m)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(m.parameters(),t.grad_clip,error_if_nonfinite=True)
                    opt.step()
                    hist = ((split[...,None]==cuts)&keep.all(-1,keepdim=True)).sum((0,1))
                    bins[k].append(torch.cat((ce.sum().view(1),keep.sum().float().view(1),
                                              gn.detach().view(1),hist.float())))
                    del loss,ce,split
            torch.cuda.synchronize()
            if i==start:
                changed = {k:{a:float((p.detach()-before[k,a]).abs().max()) for a,p in base.watch(m).items()}
                           for k,m in models.items()}
                save(out/"updates.json",changed)
                check(all(v>0 for row in changed.values() for v in row.values()),"missing update")
                del before
            time.sleep(cfg.rest_seconds)
            step = i+1
            snap = step%t.save_every==0 or step==cfg.design.check_step or step in cfg.history.checkpoints
            if snap or step%t.log_every==0:
                delta=time.monotonic()-clock
                elapsed+=delta
                row=dict(step=step,total=step+cfg.previous_steps,elapsed=elapsed,lr=values["lr"],
                         pair_tps=len(bins[keys[0]])*len(keys)*ids.numel()/delta,
                         peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                for k in keys:
                    v = torch.stack(bins[k]).sum(0).tolist()
                    row.update({k+"/ce":v[0]/v[1],k+"/gn":v[2]/len(bins[k])})
                    row.update({k+"/split_"+str(q):int(z) for q,z in enumerate(v[3:],2)})
                    bins[k].clear()
                log.write(json.dumps(row,allow_nan=False)+"\n")
                curve.append(row)
                wb.log(row)
                print("step",row["total"],{k:round(row[k+"/ce"],5) for k in keys},
                      "pair tok/s",int(row["pair_tps"]),flush=True)
                if snap:
                    base.archive(out/f"step{step}.pt",dict(signature=sig,step=step,curve=curve,elapsed=elapsed,
                          models={k:m.state_dict() for k,m in models.items()},
                          opts={k:o.state_dict() for k,o in opts.items()},
                          cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
                    print("resume point",step,flush=True)
                if step in cfg.history.checkpoints:
                    validation(cfg,models,wb,step,out,count(step))
                clock=time.monotonic()
        check(curve[-1]["step"]==t.steps,"incomplete continuation")
        save(out/"curve.json",curve)
        save(out/"summary.json",dict(complete=True,wandb=wb.id,fresh_steps=t.steps,
             total_steps=t.steps+cfg.previous_steps,scored=cfg.scored,sha=cfg.stream_sha,
             peak_GiB=max(r["peak_GiB"] for r in curve),pair_tps=2*data.size/elapsed))
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
