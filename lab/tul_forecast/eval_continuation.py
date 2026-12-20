"""Shared panel, provenance, causality and paired statistics for the 12k continuations."""
from itertools import combinations
import os
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from lab.tul_stages import model as stages, quality
from lab.tul_stages.restart import seal
from unpack import check, read, sha
from . import eval_credit, eval_gate

HERE = Path(__file__).resolve().parent
PARENT = eval_gate.PARENT


def weight_audit(parent, models, trainable):
    """Check every frozen tensor exactly. A trainable group must have changed."""
    groups = ("embed", "lower", "upper")
    keys = {g:[k for k in parent if k.startswith(g + ".")] for g in groups}
    check("embed.weight" in keys["embed"] and all(g + ".boundary.weight" in keys[g]
          for g in ("lower", "upper")), "incomplete parent")
    check(models.keys() == trainable.keys(), "missing weight policy")
    report = {}
    for name, weights in models.items():
        report[name] = {}
        for g in groups:
            changed = {}
            for key in keys[g]:
                a, b = parent[key], weights[key]
                check(a.shape == b.shape and a.dtype == b.dtype, f"parameter mismatch: {name}/{key}")
                if not torch.equal(a, b):
                    check(g in trainable[name], f"changed frozen parameter: {name}/{key}")
                    # The embedding table is much larger than the other tensors.
                    delta = max(float((x-y).abs().max()) for x,y in
                                zip(a.reshape(-1).split(1<<20), b.reshape(-1).split(1<<20), strict=True))
                    check(0 < delta < float("inf") and torch.isfinite(b).all(), f"invalid update: {key}")
                    changed[key] = delta
            check(bool(changed) == (g in trainable[name]), f"unexpected training state: {name}/{g}")
            report[name][g] = dict(trainable=g in trainable[name], checked=keys[g], changed_max_abs=changed)
    return report


def checkpoint(cfg, info, base_sha, trainable):
    path = Path(cfg.checkpoint)
    digest = read(path.with_suffix(".digest.json"))
    check(digest["bytes"] == path.stat().st_size and digest["sha"] == sha(path),
          "corrupt or incomplete checkpoint")
    snap = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    step, rows, sig = snap["step"], snap["curve"], snap["signature"]
    check(cfg.start == 12000 < step <= cfg.until == 15000 and step == digest["step"] == rows[-1]["step"],
          "wrong checkpoint step")
    check(set(cfg.arms) == set(trainable) == set(snap["models"]) == set(snap["opts"])
          and cfg.comparison in sig, "unexpected comparison")
    spec = sig[cfg.comparison]
    check(spec["checkpoint_sha"] == base_sha and spec["parent"] == PARENT
          and spec["start"] == cfg.start and spec["end"] == cfg.until and set(spec["arms"]) == set(cfg.arms)
          and spec["route_precision"] == cfg.route_precision == "fp32"
          and spec["forward_precision"] == cfg.forward_precision == "bf16",
          "wrong parent, precision or arms")
    expected = {k:v for k,v in info["settings"].items() if k not in ("out", "until", "resume")}
    check(sig["settings"] == expected and sig["stream"] == info["stream"]["files"]
          and all(sig["sources"][k] == v for k,v in info["source"].items()), "parent recipe changed")
    parity = snap["history"]["parity"]
    check(sha(parity["path"]) == parity["sha"], "changed parity evidence")
    if step > spec["witness_step"]:
        replay = snap["checked"]
        check(replay and sha(replay["path"]) == replay["sha"], "missing cold replay evidence")
    check(sum(row["web_targets"] for row in rows) == (step-cfg.start)*6*(expected["training"]["length"]-8)
          and all(row[k+"/n_scored"] == row["targets"] for row in rows for k in cfg.arms),
          "mismatched training exposure")
    original = Path(spec["checkpoint"])
    check(sha(original) == base_sha, "wrong 12k checkpoint")
    warm = torch.load(original, map_location="cpu", weights_only=False, mmap=True)
    return snap, digest, weight_audit(warm["models"][PARENT], snap["models"], trainable)


def suffix_check(recipe, model, hidden, x, u, keep, q, h, trace):
    """No action before the mutated suffix may change. Its first target is still unknown."""
    t = torch.arange(x.size(1), device=x.device)[None]
    cut = (q if q is not None else recipe.validation.prefix + torch.arange(len(x), device=x.device))[:,None]
    future = torch.where(t >= cut, (x + 87) % recipe.flat.vocab_size, x)
    visible = t[:,8:] <= cut
    alternate, other = hidden(model, future, u, keep)
    check(torch.equal(trace.local[t < cut], other.local[t < cut])
          and torch.equal(trace.full[t < cut], other.full[t < cut]), "noncausal actions")
    audit = {"bf16":quality._projection_drift(model, h[visible], alternate[visible])}
    if audit["bf16"]["changed_states"]:
        with torch.autocast(x.device.type, enabled=False):
            a, first = hidden(model, x, u, keep)
            b, last = hidden(model, future, u, keep)
            for left, right in ((first, trace), (last, other)):
                check(torch.equal(left.full, right.full) and torch.equal(left.local, right.local),
                      "different fp32 and bf16 actions")
            drift = audit["fp32"] = quality._projection_drift(model, a[visible], b[visible])
            check(drift["max_error"] < recipe.tol and drift["greedy_changes"] == 0,
                  f"noncausal predictions {audit}")
    return audit, other.full.cpu().numpy()


def domain(recipe, model, name, arrays, family, ids, hidden, q=None):
    """One panel. Each arm independently reconstructs its own route on archived draws."""
    v = recipe.validation
    key = f"{family}_{name}"
    draws = torch.as_tensor(arrays[family+"_draws"], device=ids.device)
    if q is not None:
        draws = draws.repeat_interleave(4, dim=0)
    check(draws.shape == (*ids.shape, 2) and draws.dtype == torch.float32, "invalid route tape")
    t = torch.arange(ids.size(1), device=ids.device)[None]
    lengths = q+1 if q is not None else ids.new_full((len(ids),), ids.size(1))
    low, high, losses, hits, work = [], [], [], [], {}
    for start in range(0, len(ids), v.eval_batch):
        part = slice(start, start + v.eval_batch)
        x, u = ids[part], draws[part]
        keep = t[:,8:] < lengths[part,None]
        h, trace = hidden(model, x, u, keep)
        check(h.ndim == 3 and h.shape[:2] == keep.shape, "misaligned predictions")
        if start == 0:
            audit, arrays[key+"_suffix_full"] = suffix_check(
                recipe, model, hidden, x, u, keep, None if q is None else q[part], h, trace)
        low.append(trace.local)
        high.append(trace.full)
        for field, value in trace.stats.items():
            if field.startswith(("padded_", "open_", "n_", "teacher_")):
                work[field] = value + work.get(field, 0)
        if q is None:
            states, gold = h[:,v.prefix-8:], x[:,v.prefix:]
        else:
            row, pos = torch.arange(len(x), device=x.device), q[part]
            states, gold = h[row,pos-8], x[row,pos]
        loss, greedy = quality.ref.scores(model, states, gold)
        losses.append(loss)
        hits.append(greedy == gold)
    low, high = torch.cat(low), torch.cat(high)
    check(torch.equal(low, (t%2 == 1) & (t < lengths[:,None]))
          and torch.equal(high[:,:8], (t[:,:8]%4 == 3).expand(len(ids), -1))
          and not (high & ~low).any(), "invalid local closes, seed or padding")
    count = int(lengths.sum())
    shape = (recipe.windows, v.targets//8, 8) if q is None else (recipe.documents, 2, 2)
    arrays[key] = torch.cat(losses).cpu().numpy().reshape(shape)
    arrays[key+"_ok"] = torch.cat(hits).cpu().numpy().reshape(shape)
    check(np.isfinite(arrays[key]).all(), "nonfinite scores")
    costs = {k:int(x) for k,x in work.items()}
    check(costs["n_tokens"] == count and costs["n_scored"] == count-8*len(ids), "wrong token count")
    stats = dict(tokens=count, decisions_after_seed=count-8*len(ids), work=costs, suffix_check=audit)
    for kind, mask in (("local", low), ("full", high)):
        arrays[key+"_"+kind] = mask.cpu().numpy()
        total = int(mask.sum())
        check(costs["n_"+kind] == total, "route counts differ")
        stats[kind] = dict(count=total, rate=total/count,
                           rate_after_seed=int(mask[:,8:].sum())/(count-8*len(ids)),
                           open_rows=int((~mask.gather(1, lengths[:,None]-1)).sum()))
    print("Scored", key, count, "tokens", stats["full"]["rate"], "revisions/token", flush=True)
    return stats


def compare(recipe, arrays, routes, left, right):
    result = quality.compare(recipe, arrays, left, right)
    result["work"] = {}
    for family in ("web", *recipe.families):
        ratio = routes[left][family]["full"]["rate"] / routes[right][family]["full"]["rate"]
        result["work"][family] = dict(full_work_ratio=ratio, within_five_percent=0.95 <= ratio <= 1.05)
    return result


def contrasts(recipe, arrays, routes, names):
    return {f"{a}_vs_{'12k' if b == PARENT else b}":compare(recipe, arrays, routes, a, b)
            for a,b in combinations((*names, PARENT), 2)}


@torch.no_grad()
def score(recipe, cfg, snap, panel_record, parent_scores, backend, analyze, wb, out):
    web, panels, shared, hashes = quality._panels(recipe)
    check(hashes == panel_record["hashes"], "panel differs from 12k")
    arrays, _ = eval_credit.archive(parent_scores, shared)
    with np.load(parent_scores, allow_pickle=False) as prior:
        arrays.update({k:prior[k] for k in prior.files if PARENT in k})
    arms = {PARENT:quality._stats(recipe, arrays, PARENT)}
    check(arms[PARENT] == panel_record["arms"][PARENT], "archived parent scores changed")
    routes = {PARENT:panel_record["routes"][PARENT]}
    spec = OmegaConf.create(snap["signature"][cfg.comparison])
    for name in cfg.arms:
        model = stages.build(recipe, PARENT)
        backend.attach(model, name, spec.adapter)
        model.load_state_dict(snap["models"][name], strict=True)
        model.backbone.set_step(recipe.base_updates + snap["step"])
        model.eval()
        check(model.embed.weight is model.mouth.embed.weight, "untied input/decoder embeddings")
        with torch.autocast(web.device.type, dtype=torch.bfloat16):
            routes[name] = {"web":domain(recipe, model, name, arrays, "web", web, backend.hidden)}
            for family, data in panels.items():
                ids, positions, _ = quality.ref.depth.cases(data)
                routes[name][family] = domain(recipe, model, name, arrays, family,
                                              torch.as_tensor(ids, device=web.device), backend.hidden,
                                              torch.as_tensor(positions, device=web.device, dtype=torch.long))
        arms[name] = quality._stats(recipe, arrays, name)
        print(name, "web CE", arms[name]["web"], "edited", arms[name]["edited_accuracy"], flush=True)
        del model
    extra = analyze(recipe, cfg, snap["step"], arrays, routes, arms)
    comparisons = contrasts(recipe, arrays, routes, cfg.arms)
    path = out / "scores.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    wb.log(dict(quality_step=snap["step"], arms=arms, routes=routes, contrasts=comparisons, **extra))
    return dict(arms=arms, routes=routes, contrasts=comparisons, hashes=hashes, sha=sha(path), **extra,
                eval_draw_seed=recipe.policy.eval_draw_seed, bootstrap_seed=recipe.validation.bootstrap_seed,
                draws=recipe.validation.draws, stream_sha=recipe.stream_sha,
                stream_summary_sha=sha(Path(recipe.stream) / "summary.json"),
                archived_parent=dict(name=PARENT, step=panel_record["quality_step"],
                                     score_sha=panel_record["sha"], route_precision="bf16_autocast"))


def evaluate(cfg, backend, trainable, analyze, entry):
    start = time.monotonic()
    out = Path(cfg.out)
    check(not (out / "scores.npz").exists() and not (out / "summary.json").exists(),
          "refusing to overwrite evaluation")
    recipe, info, panel_record, parent_scores, base_sha = eval_credit.reference(OmegaConf.load(eval_gate.REFERENCE))
    torch.set_num_threads(recipe.threads)
    torch.set_num_interop_threads(1)
    check(recipe.device == "cuda" and recipe.threads == 1 and torch.cuda.is_bf16_supported()
          and cfg.forward_precision == recipe.precision == "bf16" and recipe.replay.deterministic
          and os.getenv("CUBLAS_WORKSPACE_CONFIG") == recipe.replay.cublas_workspace,
          "wrong CUDA, precision or thread configuration")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(recipe.seed)
    free, total = torch.cuda.mem_get_info()
    cap = min(cfg.max_gib * 2**30, free-cfg.reserve_gib * 2**30)
    check(cap > 0, "insufficient memory for evaluation")
    torch.cuda.set_per_process_memory_fraction(cap / total, device=0)
    snap, digest, weights = checkpoint(cfg, info, base_sha, trainable)
    step = snap["step"]
    partial = step != cfg.until
    paths = [Path(__file__), Path(entry), Path(entry).with_suffix(".yaml"), eval_gate.REFERENCE,
             Path(eval_credit.__file__), eval_credit.INTERIM, Path(eval_gate.__file__), Path(backend.__file__)]
    paths += [HERE/k for k in snap["signature"]["sources"] if Path(k).name == k and (HERE/k).is_file()]
    sources = {p.name:sha(p) for p in paths}
    meta = dict(settings=OmegaConf.to_container(cfg, resolve=True), parent_config=info,
                training_signature=snap["signature"], checkpoint=digest, parent_sha=base_sha,
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                partial=partial, cap_bytes=cap, sources=sources)
    seal(out / "config.json", meta)
    print("Starting", step, "partial" if partial else "final", "evaluation", flush=True)
    with wandb.init(project=cfg.project, mode="offline", name=out.name, dir=str(out), config=meta) as wb:
        with torch.compiler.set_stance("force_eager"):
            report = score(recipe, cfg, snap, panel_record, parent_scores, backend, analyze, wb, out)
        torch.cuda.synchronize()
        check(sha(out / "scores.npz") == report["sha"], "score archive drift")
        training = dict(web_distinct=sum(row["web_targets"] for row in snap["curve"]),
                        distinct=sum(row["targets"] for row in snap["curve"]),
                        elapsed=snap["curve"][-1]["elapsed"], replay_checked=bool(snap["checked"]))
        report.update(complete=True, partial=partial, quality_step=step, planned_step=cfg.until,
                      training=training, weight_audit=weights, route_precision=cfg.route_precision,
                      forward_precision=cfg.forward_precision, updates=step-cfg.start, checkpoint_sha=digest["sha"],
                      parent_sha=base_sha, peak_GiB=torch.cuda.max_memory_allocated()/2**30, elapsed=time.monotonic()-start,
                      wandb=wb.id, sources=sources)
    seal(out / "summary.json", report)
    print("__DONE__", flush=True)
