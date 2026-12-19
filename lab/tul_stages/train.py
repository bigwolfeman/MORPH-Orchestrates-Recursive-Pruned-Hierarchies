"""One resumable portion of the matched 48k TUL and Flat14 schedule."""
import json
import os
from pathlib import Path
import random
import subprocess
import time
import inspect

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from experiments.runtime import schedule, apply_schedule
from lxtul import ce
from lxtul.build import make_optimizer
from lxtul.pcalm import ar_train
from lxtul.pcalm.compile_check import grad_check
from lxtul.pcalm.train_lm import groups_manifest
from lab.tul_deferred import flat
from lab.tul_stores.train import training_data
from lab.tul_stages import quality, restart
from lab.tul_stages.restart import seal
from unpack import check, read, sha, ROOT

HERE = Path(__file__).resolve().parent


def initialize(cfg):
    check(cfg.replay.deterministic and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == cfg.replay.cublas_workspace,
          "deterministic CUDA workspace required before importing torch")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = cfg.training.recompile_limit
    torch._dynamo.config.accumulated_recompile_limit = 4 * cfg.training.recompile_limit
    import torch._inductor.config as ind
    ind.max_fusion_size = cfg.training.compile_max_fusion
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    check(cfg.training.compile and cfg.threads == 1 and cfg.precision == "bf16" and
          torch.cuda.is_bf16_supported() and cfg.device == "cuda", "unexpected training environment")
    check(subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],text=True).strip()
          == cfg.revision and not subprocess.check_output(
              ["git", "-C", str(ROOT), "status", "--porcelain", "--", "lxtul", "recpre", "experiments/runtime.py"]),
          "Parcae source changed")
    check(cfg.until in (12000,24000,48000) and cfg.initial_prefix == 8 and
          (cfg.training.steps, cfg.training.batch_rows, cfg.training.length) == (48000,8,1024),
          "unexpected training horizon or mask")
    root = Path(cfg.stream)
    data = read(root/"summary.json")
    check(data["complete"] and data["wandb"], "unfinished mixed stream")
    cfg.stream_sha, cfg.scored = data["data_sha"], data["scored"]
    x, n = training_data(cfg)
    for name, digest in data["files"].items():
        check(sha(root/name) == digest, f"changed artifact {name}")
    web = np.load(root/"web_mask.npy", mmap_mode="r")
    sources = np.load(root/"source_ids.npy", mmap_mode="r")
    check(web.dtype == np.bool_ and web.shape == n.shape and
          (web.sum(1)==6).all() and (web == (sources == -1)).all() and
          (n[web] == cfg.training.length).all() and (n >= cfg.initial_prefix).all() and
          (n <= cfg.training.length).all(), "invalid scored mask or source")
    expected = np.repeat(np.arange(4), [4,4,2,4])
    blocks = sources[~web][:-2].reshape(-1,14)
    check((np.sort(blocks,axis=1)==expected).all() and
          (sources[~web][-2:] >= 0).all() and (sources[~web][-2:] < 4).all(),
          "wrong synthetic proportions")
    check(data["web_scored"] == 292608000 and data["web_scored"] + data["synthetic_scored"] == cfg.scored,
          "wrong number of scored positions")
    files = ["train.py", "stages.yaml", "restart.py", "quality.py"]
    if cfg.pair != "flat":
        files += ["model.py", "model.yaml", "tul.yaml", "ragged.py"]
    sources = {name:sha(HERE/name) for name in files}
    import unpack
    from lab.tul_stores import encoder
    from placement import detail_read
    sources.update({str(p):sha(p) for p in [Path(flat.__file__),Path(ar_train.__file__),
                   Path(ce.__file__),Path(quality.prior.__file__),Path(encoder.__file__),
                   Path(unpack.__file__),Path(inspect.getfile(detail_read)),
                   Path(inspect.getfile(training_data)),Path(quality.ref.__file__)]})
    sig = restart.signature(cfg,sources,data)
    keys = list(cfg.pairs[cfg.pair])
    return x,n,web,keys,sig,data


def construct(cfg,keys):
    models, opts, streams = {}, {}, {}
    for key in keys:
        if key == "flat14":
            m = flat.load(cfg).train()
            for block in m.transformer.h:
                block.compile(backend="inductor", dynamic=False)
        else:
            from lab.tul_stages import model
            m = model.build(cfg,key).train()
            m.backbone.compile_blocks()
        models[key] = m
        opts[key] = make_optimizer(m,cfg)
        streams[key] = torch.cuda.Stream()
    return models, opts, streams


def forward(key,m,ids,u,keep):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        if key != "flat14":
            from lab.tul_stages import model
            return model.objective(m,ids,u,keep)
        vocab = m.config.vocab_size
        h = ar_train.hidden(m,ids)[:,7:-1]
        labels = ids[:,8:].masked_fill(~keep,-100)
        losses = ce.linear_ce_tokens(h.flatten(0,1),m.transformer.wte.weight[:vocab+1],
                                     labels.flatten(),1.,vocab).reshape_as(keep)
        return losses.sum()/keep.sum(),losses.detach(),{}


def gate(cfg, models, ids,u,keep):
    limits = {}
    for key,m in models.items():
        def scalar():
            return forward(key,m,ids,u,keep)[0]
        if key == "flat14":
            n = cfg.probe_tokens
            with torch.compiler.set_stance("force_eager"), torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
                x = ids[:1,:n].contiguous()
                scores = m(x,return_logits=True)["logits"][:,7:-1,:cfg.flat.vocab_size]
                expected = torch.nn.functional.cross_entropy(scores.flatten(0,1), x[:,8:].flatten(),
                                                              reduction="none")
                actual = forward(key,m,x,None,keep[:1,:n-8])[1]
                torch.testing.assert_close(expected[keep[0,:n-8]], actual[keep[:1,:n-8]], atol=.001,rtol=.001)
        limits[key] = grad_check(m,scalar,cfg.training.compile_check_tol)
        print("gradient check",key,limits[key],flush=True)
    return limits


@torch.no_grad()
def evaluate(cfg, step, models, out, history, wb):
    stage = out/f"at{step}"
    stage.mkdir()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for m in models.values():
        m.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.compiler.set_stance("force_eager"):
        report = quality.evaluate(cfg,models,stage,wb,step=step)
    check(report["sha"] == sha(stage/"scores.npz"),"score drift")
    report.update(complete=True,wandb=wb.id)
    seal(stage/"summary.json",report)
    history[str(step)] = dict(folder=str(stage),sha=sha(stage/"summary.json"))
    for m in models.values():
        m.train()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def watch(key,m):
    if key == "flat14":
        return {"embedding":m.transformer.wte.weight,
                "block":next(p for p in m.transformer.h[0].parameters() if p.ndim==2)}
    from lab.tul_stages import model
    return model.watch(m)


def train(cfg):
    x,n,web,keys,sig,data = initialize(cfg)
    out = Path(cfg.out)
    t = cfg.training
    models,opts,streams = construct(cfg,keys)
    start,curve,history,checked = 0,[],{},None
    replay_path = None
    if cfg.resume:
        replay_path = Path(cfg.resume)
        start,curve,history,checked = restart.restore(replay_path,sig,models,opts)
        check(0 < start <= cfg.until and (checked or start<=cfg.replay.step), "invalid restart cursor")
        for previous in history.values():
            summary = Path(previous["folder"])/"summary.json"
            check(previous["sha"]==sha(summary) and read(summary)["sha"]==sha(summary.parent/"scores.npz"),
                  "prior evaluation drift")
    info = dict(settings=OmegaConf.to_container(cfg,resolve=True),start=start,source=sig["sources"],
                torch=sig["torch"],cuda=sig["cuda"],gpu=torch.cuda.get_device_name(),stream=data,
                data_recipe=read(Path(cfg.stream)/"config.json"),
                parent=read(Path(cfg.parent)/"config.json"),
                flat_parent=read(Path(cfg.flat.path).parent/"config.json"),
                optimizer_groups={k:groups_manifest(o) for k,o in opts.items()},
                params={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()})
    seal(out/"config.json",info)
    print("starting",keys,"from",start,"until",cfg.until,info["params"],flush=True)
    cursor = start
    with wandb.init(project=cfg.project,mode="offline",name=out.name,dir=str(out),config=info) as wb, (
            out/"metrics.jsonl").open("x",buffering=1) as log:
        if start in cfg.eval_steps and str(start) not in history:
            evaluate(cfg,start,models,out,history,wb)
        pos = torch.arange(cfg.initial_prefix,t.length,device=cfg.device)
        if start == cfg.replay.step and not replay_path.with_name("witness.digest.json").exists():
            replay_path = restart.snapshot(out,sig,start,models,opts,curve,history,checked)
        last = start
        elapsed = curve[-1]["elapsed"] if curve else 0.
        bins = {k:[] for k in keys}
        for i in range(start,cfg.until):
            ids = torch.tensor(x[i],device="cuda",dtype=torch.long)
            lengths = torch.tensor(n[i],device="cuda",dtype=torch.long)
            keep = pos < lengths[:,None]
            is_web = torch.tensor(web[i],device="cuda")[:,None]
            u = torch.rand(*ids.shape,2,device="cuda",
                           generator=torch.Generator(device="cuda").manual_seed(cfg.policy.seed+i))
            rates = schedule(sig["settings"],t.batch_rows,i)
            for field in ("lr","muon_lr"):
                rates[field] *= min(1.,(i+1)/t.warmup_steps)
            for key,m in models.items():
                if key != "flat14":
                    m.backbone.set_step(cfg.base_updates+i)
                apply_schedule(opts[key],rates)
            if i == start:
                seal(out/"gate.json",gate(cfg,models,ids,u,keep))
                before = {(k,a):p.detach().clone() for k,m in models.items() for a,p in watch(k,m).items()}
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                tick = time.monotonic()
            if i == cfg.replay.step:
                seen = dict(batch=restart.batch_hash(ids,keep,u),scored=int(keep.sum()),
                            before=restart.state_digest(models,opts))
                seal(out/"before_update.json",seen)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    for key,m in models.items():
                        if key!="flat14":
                            from lab.tul_stages.model import plan
                            route = plan(m,ids,u,keep)
                            seen[key] = restart.batch_hash(route.local,route.full)
            for key,m in models.items():
                stream,opt = streams[key],opts[key]
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    opt.zero_grad(set_to_none=True)
                    loss,ce_values,stats = forward(key,m,ids,u,keep)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(m.parameters(),t.grad_clip,error_if_nonfinite=True)
                    opt.step()
                    metrics = dict(nll=ce_values.sum(), targets=keep.sum(),
                                   web_nll=(ce_values*is_web).sum(), web_targets=(keep & is_web).sum(),
                                   gn=gn, objective=loss.detach(), **stats)
                    bins[key].append(torch.stack([v.detach().float() for v in metrics.values()]))
                    del loss,ce_values,stats
            torch.cuda.synchronize()
            if i == start:
                updates = {k:{a:float((p.detach()-before[k,a]).abs().max())
                              for a,p in watch(k,m).items()} for k,m in models.items()}
                seal(out/"updates.json",updates)
                check(all(v>0 for s in updates.values() for v in s.values()),"missing first-step parameter update")
                del before
            step = cursor = i+1
            pause = (out.parent/"PAUSE").exists()
            snap = step%t.save_every==0 or step in cfg.eval_steps or step==cfg.replay.step or pause
            if snap or step%t.log_every==0 or i==cfg.replay.step:
                dt = time.monotonic()-tick
                elapsed += dt
                row = dict(step=step,lr=rates["lr"],elapsed=elapsed,
                           pair_tps=(step-last)*len(models)*ids.numel()/dt,
                           peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                for k in keys:
                    tensor = torch.stack(bins[k])
                    sums = dict(zip(metrics,tensor.sum(0).tolist(),strict=True))
                    count = len(bins[k])
                    check(sums["targets"]==int(n[last:step].astype(np.int64).sum()-8*n[last:step].size)
                          and sums["web_targets"]==count*6*(t.length-8), "invalid scored exposure")
                    sums.update(ce=sums["nll"]/sums["targets"],web_ce=sums["web_nll"]/sums["web_targets"])
                    row.update({k+"/"+a:v/count if a in ("gn","objective","policy","rate") else v
                                for a,v in sums.items()})
                    bins[k].clear()
                last = step
                if i==cfg.replay.step:
                    if not restart.witness(out,replay_path,cfg,models,opts,seen,row,rates):
                        print("reference update recorded, restarting from disk",flush=True)
                        return 75
                    checked = dict(path=str(out/"replay.json"),sha=sha(out/"replay.json"))
                curve.append(row)
                log.write(json.dumps(row,allow_nan=False)+"\n")
                wb.log(row)
                print("step",step,"web",{k:round(row[k+"/web_ce"],5) for k in keys},
                      "positions/s",int(row["pair_tps"]),flush=True)
                if snap:
                    replay_path = restart.snapshot(out,sig,step,models,opts,curve,history,checked)
                if pause and step<cfg.until:
                    print("user pause",step,flush=True)
                    return 76
                if step in cfg.eval_steps:
                    evaluate(cfg,step,models,out,history,wb)
                tick = time.monotonic()
        check(cursor==cfg.until and checked and sha(Path(checked["path"]))==checked["sha"],
              "missing replay verification")
        check(set(history)=={str(i) for i in cfg.eval_steps if i<=cursor},"missing evaluation")
        seal(out/"curve.json",curve)
        seal(out/"summary.json",dict(complete=True,step=cursor,wandb=wb.id,keys=keys,history=history,
             checkpoint=str(replay_path),replay=checked,data_sha=cfg.stream_sha,
             scored=int(n[:cursor].astype(np.int64).sum()-8*n[:cursor].size),
             web_scored=cursor*6*(t.length-8),peak_GiB=max(r["peak_GiB"] for r in curve),
             pair_tps=cursor*len(models)*t.length*t.batch_rows/elapsed))
    print("__DONE__",flush=True)
    return 0


@hydra.main(config_path=".",config_name="stages",version_base=None)
def main(cfg):
    code = train(cfg)
    if code:
        raise SystemExit(code)


if __name__=="__main__":
    main()
