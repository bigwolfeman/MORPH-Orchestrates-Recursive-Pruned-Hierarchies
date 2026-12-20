"""One isolated 512-step capacity fork. Exit 75 requires the cold replay process."""
import fcntl
import json
import math
from pathlib import Path
import random
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from experiments.runtime import apply_schedule, schedule
from lab.tul_stages import restart, train as parent
from lxtul.build import make_optimizer
from lxtul.pcalm.compile_check import grad_check
from lxtul.pcalm.train_lm import groups_manifest
from unpack import check, read, sha
from . import data, fork, score, step
from .meter import Regions, ReserveMiss


class Paused(InterruptedError):
    """A training checkpoint, if available, can be used for a later window."""


def stopping(cfg):
    root = Path(cfg.out).parent
    if (root/"STOP").exists():
        raise InterruptedError("STOP requested")
    return time.time() >= cfg.stop_at or (root/"PAUSE").exists()


def setup(cfg):
    check(Path(cfg.out).is_absolute() and Path(cfg.data).is_absolute()
          and cfg.key in fork.KEYS and cfg.length in fork.WIDTHS
          and (cfg.start,cfg.end,cfg.witness_step)==(fork.START,fork.END,fork.START+4)
          and cfg.positions == cfg.eval_positions == 8192 and cfg.schedule_rows == 8
          and cfg.precision == "bf16" and cfg.reserve_gib == 3
          and cfg.minimum_ratio == 0.70 and cfg.minimum_steady_steps == 256
          and cfg.warmup_excluded == 32, "wrong capacity recipe")
    path, digest, info = fork.parent(cfg.key)
    base_recipe = OmegaConf.create(info["settings"])
    _, _, _, keys, sig, _ = parent.initialize(base_recipe)
    check(sig["sources"] == info["source"] and cfg.key in keys, "changed parent source")
    recipe = fork.recipe_for(info, cfg.length, "cuda")
    stream, manifest = data.training(cfg.data)
    options = OmegaConf.to_container(cfg, resolve=True)
    sig["capacity"] = {k:v for k,v in options.items() if k not in ("out","resume","stop_at")}
    sig.update(parent_sha=digest, capacity_data_sha=manifest["data_sha"])
    for filename in ("train.py","train.yaml","data.py","data.yaml","fork.py","parents.yaml",
                     "step.py","meter.py","score.py"):
        sig["sources"]["capacity/"+filename] = sha(fork.HERE/filename)
    free, total = torch.cuda.mem_get_info()
    cap = free - cfg.reserve_gib * (1 << 30)
    if cap <= 0:
        raise ReserveMiss(f"only {free} free bytes before model allocation")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    meta = dict(settings=options, signature=sig, parent=info, gpu=torch.cuda.get_device_name(),
                derived_recipe=OmegaConf.to_container(recipe,resolve=True),
                input_config=read(Path(cfg.data)/"config.json"), exposure=manifest["exposure"],
                initial_free=free, cap=cap)
    return path, recipe, sig, stream, meta


def construct(cfg, parent_path, recipe, sig, stream, started):
    key = cfg.key
    m = fork.build(key, recipe).train()
    opt = make_optimizer(m, recipe)
    check(groups_manifest(opt) == read(parent_path.parent/"config.json")["optimizer_groups"][key],
          "optimizer layout changed")
    models, opts = {key:m}, {key:opt}
    if cfg.resume:
        fork.extend(m, key, cfg.length)
        state = restart.restore(Path(cfg.resume), sig, models, opts)
        cursor, _, history, checked = state
        check(cfg.start < cursor <= cfg.end and (checked or cursor <= cfg.witness_step),
              "cannot use an unchecked restart")
        if checked:
            check(sha(checked["path"]) == checked["sha"], "cold replay evidence changed")
        check(history["prefix"]["gradient_sha"], "missing gradient check")
        return models, opts, state
    old = fork.snapshot(parent_path, sig["parent_sha"])
    check(old["step"] == cfg.start and old["signature"]["settings"] == sig["settings"]
          and old["signature"]["stream"] == sig["stream"], "wrong 12k branch")
    m.load_state_dict(old["models"][key], strict=True)
    opt.load_state_dict(old["opts"][key])
    random.setstate(old["python"])
    np.random.set_state(old["numpy"])
    torch.set_rng_state(old["cpu"])
    torch.cuda.set_rng_state(old["cuda"])
    del old
    if key != "flat14":
        m.backbone.set_step(recipe.base_updates + cfg.start)
    short = fork.recipe_for(read(parent_path.parent/"config.json"), 1024, "cuda")
    report = step.extension_gate(m, key, cfg.length, step.batch(short, stream, 0))
    print("Shared-prefix gate", report, flush=True)
    history = dict(started=started, prefix=report, attempts=[], memory=[])
    return models, opts, (cfg.start, [], history, None)


def compile_gate(cfg, m, recipe, stream, index):
    if cfg.key == "flat14":
        for block in m.transformer.h:
            block.compile(backend="inductor", dynamic=False)
    else:
        m.backbone.set_step(recipe.base_updates + index)
        m.backbone.compile_blocks()
    sample = step.batch(recipe, stream, index-cfg.start)
    def scalar():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return step.forward(cfg.key, m, sample)[0]
    gate = grad_check(m, scalar, recipe.training.compile_check_tol)
    check(math.isfinite(gate["loss_eager"]) and math.isfinite(gate["loss_compiled"])
          and abs(gate["loss_eager"]-gate["loss_compiled"]) < 0.001,
          "compiled and eager losses differ")
    print("Full training gradient check", gate, flush=True)
    return gate


def update(cfg, recipe, models, opts, sig, stream, i, meter):
    key = cfg.key
    m, opt = models[key], opts[key]
    rates = schedule(sig["settings"], cfg.schedule_rows, i)
    apply_schedule(opt, rates)
    if key != "flat14":
        m.backbone.set_step(recipe.base_updates+i)
    opt.zero_grad(set_to_none=True)
    witness = i == cfg.witness_step
    seen = {"before":restart.state_digest(models,opts)} if witness else {}
    tick = time.monotonic()
    meter.mark("inputs")
    batch = step.batch(recipe, stream, i-cfg.start)
    watch = parent.watch(key,m)
    previous = {k:p.detach().clone() for k,p in watch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, costs, trace = step.forward(key, m, batch, meter)
    meter.mark("backward")
    loss.backward()
    meter.mark("clip_optimizer")
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), recipe.training.grad_clip, error_if_nonfinite=True)
    opt.step()
    meter.mark("update_checks")
    check(all(p.grad is not None for p in watch.values()), "missing watched gradient")
    change = torch.stack([(p.detach()-previous[k]).abs().amax() for k,p in watch.items()])
    outputs = dict(loss=loss.detach(), norm=norm, nll=costs.sum(),
                   web_nll=(costs * batch.web[:, None]).sum(), targets=batch.score.sum(),
                   web_targets=(batch.score & batch.web[:,None]).sum(),
                   context=batch.valid.sum()+8*len(batch.ids),
                   omitted=costs.masked_fill(batch.score,0).abs().sum(),
                   min_update=change.amin(), max_update=change.amax())
    if trace is not None:
        outputs.update(trace.stats)
    values = torch.stack([v.detach().float() for v in outputs.values()])
    timings = meter.finish()
    elapsed = time.monotonic()-tick
    row = dict(zip(outputs, values.tolist(), strict=True))
    check(all(math.isfinite(v) for v in row.values()) and row["omitted"] == 0
          and row["min_update"] > 0, "bad loss, padding or missing update")
    n = stream[1][i-cfg.start].astype("i8")
    expected = n-8
    check(row["targets"] == expected.sum() and row["context"] == n.sum()
          and row["web_targets"] == expected[stream[2][i-cfg.start] == -1].sum(),
          "training exposure changed")
    if trace is not None:
        check(row["n_scored"] == row["targets"] and row["n_tokens"] == row["context"]
              and row["n_full"] == int(trace.full.sum()), "wrong masked TUL counts")
    if witness:
        seen["batch"] = restart.batch_hash(*batch)
        if trace is not None:
            seen["actions"] = restart.batch_hash(trace.local,trace.full)
    row.update(ce=row["nll"]/row["targets"], web_ce=row["web_nll"]/row["web_targets"])
    record = {key+"/"+k:v for k,v in row.items()}
    record.update(step=i+1, seconds=elapsed, region_ms=timings, lr=rates["lr"],
                  warmup=i-cfg.start < cfg.warmup_excluded,
                  targets=int(row["targets"]), web_targets=int(row["web_targets"]))
    opt.zero_grad(set_to_none=True)
    return record, seen, rates


def summarize(cfg, curve, history):
    retained = [r for r in curve if not r["warmup"] and not r["paused"]]
    seconds = sum(r["seconds"] for r in retained)
    timings = {}
    for row in retained:
        for name, value in row["region_ms"].items():
            timings[name] = timings.get(name, 0.) + value/len(retained)
    reports = history["memory"]
    return dict(steps=len(curve), positions=len(curve)*cfg.positions,
                targets=sum(r["targets"] for r in curve),
                web_targets=sum(r["web_targets"] for r in curve),
                retained=len(retained), excluded=len(curve)-len(retained),
                warmup_excluded=sum(r["warmup"] for r in curve),
                pause_excluded=sum(not r["warmup"] and r["paused"] for r in curve),
                steady_seconds=seconds, steady_tps=len(retained)*cfg.positions/seconds if seconds else None,
                mean_region_ms=timings, min_free=min(r["min_free"] for r in reports),
                peak_allocated=max(r["peak_allocated"] for r in reports),
                peak_reserved=max(r["peak_reserved"] for r in reports))


def run(cfg, wb, meter, started, parent_path, recipe, sig, stream, meta):
    out = Path(cfg.out)
    meter.mark("initialization")
    models, opts, state = construct(cfg, parent_path, recipe, sig, stream, started)
    cursor, curve, history, checked = state
    m = models[cfg.key]
    last_state = Path(cfg.resume) if cfg.resume else None
    history["attempts"].append(dict(out=str(out), wandb=wb.id, resumed_at=cursor))
    history["memory"].append(meter.report())
    if cursor < cfg.end and not stopping(cfg):
        meter.mark("compile_gradient_gate")
        gate = compile_gate(cfg, m, recipe, stream, cursor)
        history["attempts"][-1]["compile"] = gate
    meter.finish()
    torch.cuda.empty_cache()
    if cursor == cfg.witness_step and not last_state.with_name("witness.digest.json").exists():
        last_state = restart.snapshot(out,sig,cursor,models,opts,curve,history,checked)
    with (out/"metrics.jsonl").open("x", buffering=1) as log:
        for i in range(cursor, cfg.end):
            if stopping(cfg):
                break
            row, seen, rates = update(cfg, recipe, models, opts, sig, stream, i, meter)
            row["paused"] = stopping(cfg)
            cursor = i+1
            if i == cfg.witness_step:
                if not restart.witness(out, last_state, recipe, models, opts, seen, row, rates):
                    print("Reference saved. Restart from", last_state, flush=True)
                    return 75
                checked = dict(path=str(out/"replay.json"),sha=sha(out/"replay.json"))
            curve.append(row)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            snap = ((cursor-cfg.start) % cfg.save_every == 0 or cursor in (cfg.witness_step,cfg.end)
                    or row["paused"])
            if snap or (cursor-cfg.start) % cfg.log_every == 0:
                wb.log(row, step=cursor)
                print("step", cursor, "train web", round(row[cfg.key+"/web_ce"],5),
                      "positions/s", round(cfg.positions/row["seconds"]), flush=True)
            if snap:
                if cursor == cfg.end:
                    history["training_finished"] = time.time()
                history["memory"][-1] = meter.report()
                last_state = restart.snapshot(out,sig,cursor,models,opts,curve,history,checked)
            if row["paused"]:
                break
    if cursor > cfg.start and (last_state is None or last_state.stem != f"step{cursor}"):
        history["memory"][-1] = meter.report()
        last_state = restart.snapshot(out,sig,cursor,models,opts,curve,history,checked)
    if cursor == cfg.end:
        check(checked and sha(checked["path"]) == checked["sha"] and len(curve) == 512,
              "no cold replay or incomplete exposure")
    history["memory"][-1] = meter.report()
    training = summarize(cfg, curve, history)
    if cursor == cfg.end:
        expected = meta["exposure"]
        check(training["targets"] == expected["scored"] and training["web_targets"] == expected["web_scored"]
              and training["positions"] == expected["positions"], "trial exposure mismatch")
        history.setdefault("training_finished", time.time())
    stop = history.get("training_finished",time.time())
    training.update(wall_seconds=stop-history["started"], first_start=history["started"], finished=stop)
    result = dict(complete=False, step=cursor, key=cfg.key, length=cfg.length, training=training,
                  wandb=wb.id, history=history, replay=checked, data_sha=sig["capacity_data_sha"],
                  checkpoint=str(last_state) if last_state else None)
    restart.seal(out/"curve.json", curve)
    if cursor == cfg.end and not stopping(cfg):
        def guard():
            if stopping(cfg):
                raise Paused("interrupted validation")
        # No optimizer, gradient buffers or compiled graph needed for scoring.
        opts.clear()
        torch.cuda.empty_cache()
        meter.mark("validation")
        try:
            result["evaluation"] = score.evaluate(cfg, recipe, m, guard)
            result["complete"] = True
            wb.log(result["evaluation"]["quality"], step=cursor+1)
        except Paused as error:
            result["interrupted"] = str(error)
        meter.finish()
        result["validation_memory"] = meter.report()
    restart.seal(out/"summary.json",result)
    print("capacity trial", cfg.key, cfg.length, cursor, "complete", result["complete"], flush=True)
    return 0


@hydra.main(config_path=".", config_name="train", version_base=None)
def main(cfg):
    # Lock across setup, model allocation, updates, evaluation and W&B close.
    # No external flock is needed for the Python command.
    with (Path.home()/"morph-scratch/gpu.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker(cfg)


def worker(cfg):
    started = time.time()
    if stopping(cfg):
        raise Paused("deadline or operator pause before setup")
    out = Path(cfg.out)
    meter = Regions(cfg.reserve_gib)
    try:
        args = setup(cfg)
        meta = args[-1]
        restart.seal(out/"config.json", meta)
        with wandb.init(project=args[1].project, mode="offline", name=out.name, dir=str(out), config=meta) as wb:
            code = run(cfg,wb,meter,started,*args)
    except (torch.cuda.OutOfMemoryError, ReserveMiss) as error:
        restart.seal(out/"memory_failure.json",dict(reason=str(error),region=meter.active,
                     observed=meter.report(), allocated=torch.cuda.max_memory_allocated(),
                     reserved=torch.cuda.max_memory_reserved(), free=torch.cuda.mem_get_info()[0]))
        raise
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
