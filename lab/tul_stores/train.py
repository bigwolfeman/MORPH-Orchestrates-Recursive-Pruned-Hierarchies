"""Matched mixed continuations. Each pair has independent models, streams and optimizers."""
import hashlib
import json
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

import score_active as ref
from experiments.runtime import apply_schedule, schedule
from lxtul.build import make_optimizer
from lxtul.pcalm.compile_check import grad_check
from lxtul.pcalm.train_lm import groups_manifest
from unpack import check, parent, read, save, sha
from lab.tul_stores.model import attach, objective


HERE = Path(__file__).resolve().parent


def signature(cfg):
    files = {p: sha(HERE/p) for p in ("train.py", "model.py", "wave.yaml", "encoder.py",
                                      "associative.py", "duplex.py")}
    from event_policy import HERE as event
    from unpack import HERE as base
    for folder, name in ((event, "event_policy.py"), (base, "unpack.py"),
                         (base.parent/"2026-12-17-which-boundaries-survive-the-mouth", "events.py"),
                         (base.parent/"2026-12-16-learn-when-to-correct", "placement.py")):
        files[name] = sha(folder/name)
    settings = OmegaConf.to_container(cfg, resolve=True)
    for key in ("out", "resume", "action", "trained"):
        settings.pop(key)
    return dict(files=files, settings=settings)


def runtime(cfg):
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = cfg.training.recompile_limit
    import torch._inductor.config as inductor
    inductor.max_fusion_size = cfg.training.compile_max_fusion
    check(cfg.precision == "bf16" and torch.cuda.is_bf16_supported() and cfg.threads == 1,
          "wrong GPU runtime")
    keys = list(cfg.pairs[cfg.pair])
    check(len(set(keys)) == len(keys) == 2, "two distinct arms required")
    return keys


def metadata(cfg, keys):
    return dict(settings=OmegaConf.to_container(cfg, resolve=True), source=signature(cfg)["files"],
                parent=read(Path(cfg.parent)/"config.json"), arms={k: cfg.variants[k].name for k in keys},
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)


def archive(path, data):
    part = path.with_suffix(".writing")
    check(not path.exists() and not part.exists(), "refusing overwrite")
    torch.save(data, part)
    digest = sha(part)
    part.rename(path)
    save(path.with_suffix(".digest.json"), dict(sha=digest))
    return digest


def load(path, sig):
    check(read(path.with_suffix(".digest.json"))["sha"] == sha(path), "bad snapshot digest")
    data = torch.load(path, map_location="cpu", weights_only=False)
    check(data["signature"] == sig, "source, pair or recipe drift")
    return data


def build(cfg, key):
    torch.manual_seed(cfg.seed)
    model, _ = parent(cfg, "cpu")
    torch.manual_seed(cfg.seed)
    return attach(model, cfg, key).to(cfg.device)


def training_data(cfg):
    d = Path(cfg.stream)
    x = np.load(d/"tokens.npy", mmap_mode="r")
    n = np.load(d/"lengths.npy", mmap_mode="r")
    digest = hashlib.sha256(n)
    digest.update(x)
    t = cfg.training
    check(cfg.stream_sha == digest.hexdigest() == read(d/"summary.json")["data_sha"], "changed stream")
    check(x.shape == (t.steps, t.batch_rows, t.length) and n.shape == x.shape[:2] and
          cfg.scored == int(n.astype(np.int64).sum()-8*n.size), "wrong training exposure")
    return x, n


def watch(model):
    params = dict(encoder=model.encoder.project.weight, core=model.backbone.blocks[0].q_proj.weight,
                  reader=model.detail.gate, mouth=model.mouth.cond_proj.weight)
    if model.variant.routing == "learned":
        params["policy"] = model.encoder.boundary.weight
    if hasattr(model, "store"):
        params["store"] = next(p for p in model.store.parameters() if p.ndim == 2)
    return params


def train(cfg):
    keys = runtime(cfg)
    t, out = cfg.training, Path(cfg.out)
    check(cfg.action == "train" and t.compile and cfg.trained is None, "training parameters")
    x, lengths = training_data(cfg)
    sig = signature(cfg)
    start, history, elapsed = 0, [], 0.
    models, opts, streams = {}, {}, {}
    for key in keys:
        m = models[key] = build(cfg, key).train()
        m.backbone.compile_blocks()
        opts[key] = make_optimizer(m, cfg)
        streams[key] = torch.cuda.Stream()
    if cfg.resume:
        saved = load(Path(cfg.resume), sig)
        start, history, elapsed = saved["step"], saved["curve"], saved["elapsed"]
        check(0 < start < t.steps and history[-1]["step"] == start, "bad resume point")
        for key in keys:
            models[key].load_state_dict(saved["models"][key], strict=True)
            opts[key].load_state_dict(saved["opts"][key])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    info = metadata(cfg, keys)
    info.update(first_step=start, optimizer_groups={k:groups_manifest(o) for k,o in opts.items()},
                parameters={k:sum(p.numel() for p in m.parameters() if p.requires_grad) for k,m in models.items()})
    save(out/"config.json", info)
    print("Loaded", info["arms"], "starting step", start, flush=True)
    with wandb.init(project=cfg.project, mode="offline", dir=str(out), config=info, name=out.name) as wb, (
            out/"metrics.jsonl").open("x", buffering=1) as log:
        windows = {k:[] for k in keys}
        steps = torch.arange(8, t.length, device=cfg.device)
        cuts = torch.arange(2, 9, device=cfg.device)
        torch.cuda.synchronize()
        for i in range(start, t.steps):
            ids = torch.as_tensor(x[i].astype(np.int64), device=cfg.device)
            n = torch.as_tensor(lengths[i].astype(np.int64), device=cfg.device)
            keep = (steps[None] < n[:,None]).unflatten(1, (-1,8))
            draws = torch.rand(len(ids), t.length//8, 5, device=cfg.device,
                               generator=torch.Generator(device=cfg.device).manual_seed(cfg.policy.seed+i))
            vals = schedule(sig["settings"], t.batch_rows, i)
            for a in ("lr","muon_lr"):
                vals[a] *= min(1., (i+1)/t.warmup_steps)
            def forward(m):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return objective(m, ids, draws, keep)
            for key in keys:
                models[key].backbone.set_step(i)
                apply_schedule(opts[key], vals)
            if i == start:
                gates = {}
                for key,m in models.items():
                    gates[key] = grad_check(m, lambda: forward(m)[0], t.compile_check_tol)
                    print("compiled parity", key, gates[key], flush=True)
                torch.cuda.synchronize()
                save(out/"gate.json", gates)
                before = {k:{a:p.detach().clone() for a,p in watch(m).items()} for k,m in models.items()}
                torch.cuda.reset_peak_memory_stats()
                clock = time.monotonic()
            # Shared read-only batch. Synchronize both streams before releasing its storage.
            for key in keys:
                m, opt, stream = models[key], opts[key], streams[key]
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    opt.zero_grad(set_to_none=True)
                    loss, ce, split = forward(m)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), t.grad_clip, error_if_nonfinite=True)
                    opt.step()
                    counts = ((split[...,None] == cuts) & keep.all(2, keepdim=True)).sum((0,1))
                    windows[key].append(torch.cat([ce.sum((0,1)), keep.sum((0,1)).float(),
                                                   counts.float(), gn.detach().view(1)]))
                    del loss, ce, split
            torch.cuda.synchronize()
            if i == start:
                changes = {k:{a:float((p.detach()-before[k][a]).abs().max()) for a,p in watch(m).items()}
                           for k,m in models.items()}
                save(out/"updates.json", changes)
                check(all(np.isfinite(v) and v>0 for branch in changes.values() for v in branch.values()),
                      "missing parameter update "+str(changes))
                print("live updates", changes, flush=True)
                del before
            time.sleep(cfg.rest_seconds)
            step = i+1
            snap = step == cfg.design.check_step or step%t.save_every == 0
            if snap or step%t.log_every == 0 or step == t.steps:
                count = len(windows[keys[0]])
                dt = time.monotonic()-clock
                elapsed += dt
                row = dict(step=step, elapsed=elapsed, pair_tps=2*count*ids.numel()/dt, lr=vals["lr"],
                           peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                for key in keys:
                    v = torch.stack(windows[key]).sum(0)
                    windows[key].clear()
                    row[key+"/ce"] = float(v[:8].sum()/v[8:16].sum())
                    row[key+"/late"] = float(v[4:8].sum()/v[12:16].sum())
                    row[key+"/gn"] = float(v[-1]/count)
                    row.update({key+"/split_"+str(q):int(z) for q,z in enumerate(v[16:23].tolist(),2)})
                history.append(row)
                log.write(json.dumps(row, allow_nan=False)+"\n")
                wb.log(row, step=step)
                print("step", step, {k:round(row[k+"/ce"],5) for k in keys},
                      "total tok/s", round(row["pair_tps"]), "peak", round(row["peak_GiB"],2), flush=True)
                if snap and step < t.steps:
                    archive(out/f"step{step}.pt", dict(signature=sig, step=step, elapsed=elapsed, curve=history,
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        models={k:m.state_dict() for k,m in models.items()},
                        opts={k:o.state_dict() for k,o in opts.items()}))
                    print("resume point", step, flush=True)
                clock = time.monotonic()
        check(history[-1]["step"] == t.steps, "incomplete training")
        save(out/"curve.json", history)
        digest = archive(out/"final.pt", dict(signature=sig, step=t.steps, models={k:m.state_dict()
                                                                                 for k,m in models.items()}))
        save(out/"summary.json", dict(complete=True, trained_steps=t.steps, scored_per_arm=cfg.scored,
             data_sha=cfg.stream_sha, wandb=wb.id, sha=digest, seconds=elapsed, keys=keys,
             peak_GiB=max(row["peak_GiB"] for row in history), pair_tps=2*x.size/elapsed))


@hydra.main(config_path=".", config_name="wave", version_base=None)
def main(cfg):
    train(cfg)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
