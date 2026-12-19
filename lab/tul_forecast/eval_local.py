"""Evaluate all three local corrections on the same frozen boundary masks."""
from itertools import combinations
import os
from pathlib import Path
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from lab.tul_stages import model as stages, quality
from lab.tul_stages.restart import seal
from unpack import check, read, sha
from . import eval_credit, eval_gate, forecast, local

PARENT = eval_gate.PARENT
HERE = Path(__file__).resolve().parent


def frozen_parameters(parent, models):
    """Reject changes in any frozen weight, even if the sampled actions still agree."""
    keys = [k for k in parent if k.startswith(("embed.", "lower.", "upper."))]
    check("embed.weight" in keys and all(k + ".boundary.weight" in keys for k in ("lower", "upper")),
          "missing frozen parent weights")
    for name in local.ARMS:
        for key in keys:
            a, b = parent[key], models[name][key]
            check(a.dtype == b.dtype and torch.equal(a, b), f"changed frozen weight: {name}/{key}")
    return keys


def checkpoint(cfg, info, base_sha):
    path = Path(cfg.checkpoint)
    digest = read(path.with_suffix(".digest.json"))
    check(digest["bytes"] == path.stat().st_size and digest["sha"] == sha(path),
          "missing or corrupt local checkpoint")
    snap = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    step, rows, sig = snap["step"], snap["curve"], snap["signature"]
    check(cfg.start == 12000 < step <= cfg.until == 15000 and step == digest["step"] == rows[-1]["step"],
          "wrong checkpoint step")
    check(tuple(cfg.arms) == local.ARMS and set(snap["models"]) == set(snap["opts"]) == set(cfg.arms)
          and "local" in sig, "expected all three local correction models")
    spec = sig["local"]
    check(spec["checkpoint_sha"] == base_sha and spec["parent"] == PARENT
          and spec["start"] == cfg.start and spec["end"] == cfg.until and tuple(spec["arms"]) == local.ARMS,
          "wrong warm start or correction arms")
    check(spec["route_precision"] == "fp32" and spec["forward_precision"] == cfg.forward_precision
          and spec["teacher"] == "detached_local_segment_scan"
          and list(spec["freeze"]) == ["embed", "lower", "upper"], "incorrect local replay settings")
    expected = {k:v for k,v in info["settings"].items() if k not in ("out", "until", "resume")}
    check(sig["settings"] == expected and sig["stream"] == info["stream"]["files"]
          and all(sig["sources"][k] == v for k,v in info["source"].items()), "recipe changed")
    parity = snap["history"]["parity"]
    check(sha(parity["path"]) == parity["sha"], "changed local parity evidence")
    if step > spec["witness_step"]:
        replay = snap["checked"]
        check(replay and sha(replay["path"]) == replay["sha"], "missing cold replay evidence")
    check(sum(row["web_targets"] for row in rows) == (step-cfg.start)*6*(expected["training"]["length"]-8)
          and all(row[k+"/n_scored"] == row["targets"] for row in rows for k in cfg.arms),
          "mismatched training exposure")
    original = Path(spec["checkpoint"])
    check(sha(original) == base_sha, "wrong 12k checkpoint")
    warm = torch.load(original, map_location="cpu", weights_only=False, mmap=True)
    frozen = frozen_parameters(warm["models"][PARENT], snap["models"])
    return snap, digest, frozen


def suffix_check(recipe, model, x, u, keep, q, h, trace, matched, changed):
    """Every arm sees the same changed words. Keep action checks separate for the changed input."""
    t = torch.arange(x.size(1), device=x.device)[None]
    cut = (q if q is not None else recipe.validation.prefix + torch.arange(len(x), device=x.device))[:, None]
    future = torch.where(t >= cut, (x + 87) % recipe.flat.vocab_size, x)
    visible = t[:, 8:] <= cut
    h2, other = local.hidden(model, future, u, keep, matched=changed)
    check(torch.equal(trace.local[t < cut], other.local[t < cut])
          and torch.equal(trace.full[t < cut], other.full[t < cut]), "noncausal local or full action")
    audit = {"bf16": quality._projection_drift(model, h[visible], h2[visible])}
    if audit["bf16"]["changed_states"]:
        # Match the stage protocol for different rounding across bucket shapes.
        with torch.autocast(x.device.type, enabled=False):
            a, _ = local.hidden(model, x, u, keep, matched=matched)
            b, _ = local.hidden(model, future, u, keep, matched=changed)
            drift = audit["fp32"] = quality._projection_drift(model, a[visible], b[visible])
            check(drift["max_error"] < recipe.tol and drift["greedy_changes"] == 0,
                  f"noncausal predictions {audit}")
    return audit


def domain(recipe, models, arrays, family, ids, q=None):
    """Resample no actions within a batch. Compare independently recomputed masks exactly."""
    v = recipe.validation
    draws = torch.as_tensor(arrays[family + "_draws"], device=ids.device)
    if q is not None:
        draws = draws.repeat_interleave(4, dim=0)
    check(draws.shape == (*ids.shape, 2) and draws.dtype == torch.float32, "invalid route tape")
    t = torch.arange(ids.size(1), device=ids.device)[None]
    lengths = q + 1 if q is not None else ids.new_full((len(ids),), ids.size(1))
    masks = {"local":[], "full":[]}
    losses, hits, audits, work = {}, {}, {}, {}
    for name in local.ARMS:
        losses[name], hits[name], work[name] = [], [], {}
    for start in range(0, len(ids), v.eval_batch):
        part = slice(start, start + v.eval_batch)
        x, u = ids[part], draws[part]
        keep = t[:, 8:] < lengths[part, None]
        matched, changed = {}, {}
        for name in local.ARMS:
            model = models[name]
            h, trace = local.hidden(model, x, u, keep, matched=matched)
            check(h.ndim == 3 and h.shape[:2] == keep.shape, "misaligned local predictions")
            if start == 0:
                audits[name] = suffix_check(recipe, model, x, u, keep, None if q is None else q[part],
                                            h, trace, matched, changed)
            if q is None:
                states, gold = h[:, v.prefix - 8:], x[:, v.prefix:]
            else:
                row, pos = torch.arange(len(x), device=x.device), q[part]
                states, gold = h[row, pos - 8], x[row, pos]
            loss, greedy = quality.ref.scores(model, states, gold)
            losses[name].append(loss)
            hits[name].append(greedy == gold)
            for k, value in trace.stats.items():
                if k.startswith(("padded_", "open_", "n_", "teacher_")):
                    work[name][k] = value + work[name].get(k, 0)
        for kind in masks:
            masks[kind].append(matched[kind])
    low, high = torch.cat(masks["local"]), torch.cat(masks["full"])
    check(torch.equal(low, (t % 2 == 1) & (t < lengths[:, None]))
          and torch.equal(high[:, :8], (t[:, :8] % 4 == 3).expand(len(ids), -1))
          and not (high & ~low).any(), "invalid local closes, seed or padding")
    eligible = int((low[:, 8:] & ~high[:, 8:]).sum())
    count = int(lengths.sum())
    shape = (recipe.windows, v.targets // 8, 8) if q is None else (recipe.documents, 2, 2)
    stats = {}
    for name in local.ARMS:
        key = f"{family}_{name}"
        arrays[key] = torch.cat(losses[name]).cpu().numpy().reshape(shape)
        arrays[key + "_ok"] = torch.cat(hits[name]).cpu().numpy().reshape(shape)
        check(np.isfinite(arrays[key]).all(), "nonfinite scores")
        costs = {k:int(x) for k,x in work[name].items()}
        check(costs["n_tokens"] == count and costs["teacher_pairs"] == (0 if name == local.ENCODER else eligible),
              "wrong token count or skipped correction")
        stats[name] = dict(tokens=count, decisions_after_seed=count-8*len(ids), work=costs,
                           suffix_check=audits[name], eligible_corrections=eligible, matched_masks=True)
        for kind, mask in (("local", low), ("full", high)):
            arrays[key + "_" + kind] = mask.cpu().numpy()
            total = int(mask.sum())
            check(costs["n_" + kind] == total, "route counts differ")
            stats[name][kind] = dict(count=total, rate=total/count,
                                     rate_after_seed=int(mask[:, 8:].sum())/(count - 8*len(ids)),
                                     open_rows=int((~mask.gather(1, lengths[:, None] - 1)).sum()))
    print("Scored", family, count, "tokens", eligible, "eligible corrections, matched masks", flush=True)
    return stats


def contrasts(recipe, arrays, routes):
    comparisons = {}
    for left, right in combinations((*local.ARMS, PARENT), 2):
        result = quality.compare(recipe, arrays, left, right)
        result["work"] = {}
        for family in ("web", *recipe.families):
            ratio = routes[left][family]["full"]["rate"] / routes[right][family]["full"]["rate"]
            if right != PARENT:
                check(ratio == 1, "unmatched revision work")
            result["work"][family] = dict(full_work_ratio=ratio, within_five_percent=0.95 <= ratio <= 1.05)
        comparisons[f"{left}_vs_{'12k' if right == PARENT else right}"] = result
    return comparisons


@torch.no_grad()
def score(recipe, snap, panel_record, parent_scores, wb, out):
    web, panels, shared, hashes = quality._panels(recipe)
    check(hashes == panel_record["hashes"], "panel differs from 12k")
    arrays, _ = eval_credit.archive(parent_scores, shared)
    with np.load(parent_scores, allow_pickle=False) as prior:
        arrays.update({k:prior[k] for k in prior.files if PARENT in k})
    arms = {PARENT:quality._stats(recipe, arrays, PARENT)}
    check(arms[PARENT] == panel_record["arms"][PARENT], "archived parent scores changed")
    routes = {PARENT:panel_record["routes"][PARENT]}
    spec = OmegaConf.create(snap["signature"]["local"])
    models = {}
    for name in local.ARMS:
        model = local.attach(stages.build(recipe, PARENT), name, spec.adapter)
        model.load_state_dict(snap["models"][name], strict=True)
        model.backbone.set_step(recipe.base_updates + snap["step"])
        models[name] = model.eval()
        routes[name] = {}
    with torch.autocast(web.device.type, dtype=torch.bfloat16):
        for name, stats in domain(recipe, models, arrays, "web", web).items():
            routes[name]["web"] = stats
        for family, data in panels.items():
            ids, positions, _ = quality.ref.depth.cases(data)
            evaluated = domain(recipe, models, arrays, family, torch.as_tensor(ids, device=web.device),
                               torch.as_tensor(positions, device=web.device, dtype=torch.long))
            for name, stats in evaluated.items():
                routes[name][family] = stats
    for name in local.ARMS:
        arms[name] = quality._stats(recipe, arrays, name)
        print(name, "web CE", arms[name]["web"], "edited", arms[name]["edited_accuracy"], flush=True)
    comparisons = contrasts(recipe, arrays, routes)
    path = out / "scores.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    wb.log(dict(quality_step=snap["step"], arms=arms, routes=routes, contrasts=comparisons))
    return dict(arms=arms, routes=routes, contrasts=comparisons, hashes=hashes, sha=sha(path),
                eval_draw_seed=recipe.policy.eval_draw_seed, bootstrap_seed=recipe.validation.bootstrap_seed,
                draws=recipe.validation.draws, stream_sha=recipe.stream_sha,
                stream_summary_sha=sha(Path(recipe.stream) / "summary.json"),
                archived_parent=dict(name=PARENT, step=panel_record["quality_step"],
                                     score_sha=panel_record["sha"], route_precision="bf16_autocast"))


@hydra.main(config_path=".", config_name="eval_local", version_base=None)
def main(cfg):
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
    snap, digest, frozen = checkpoint(cfg, info, base_sha)
    step = snap["step"]
    partial = step != cfg.until
    sources = {p.name:sha(p) for p in (Path(__file__), HERE / "eval_local.yaml", eval_gate.REFERENCE,
                                      Path(eval_credit.__file__), eval_credit.INTERIM, Path(eval_gate.__file__),
                                      Path(local.__file__), HERE / "local_inherit.py", Path(forecast.__file__))}
    meta = dict(settings=OmegaConf.to_container(cfg, resolve=True), parent_config=info,
                training_signature=snap["signature"], checkpoint=digest, parent_sha=base_sha,
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                partial=partial, cap_bytes=cap, sources=sources)
    seal(out / "config.json", meta)
    print("Starting", step, "partial" if partial else "final", "evaluation", flush=True)
    with wandb.init(project=cfg.project, mode="offline", name=out.name, dir=str(out), config=meta) as wb:
        with torch.compiler.set_stance("force_eager"):
            report = score(recipe, snap, panel_record, parent_scores, wb, out)
        torch.cuda.synchronize()
        check(sha(out / "scores.npz") == report["sha"], "score archive drift")
        training = dict(web_distinct=sum(row["web_targets"] for row in snap["curve"]),
                        distinct=sum(row["targets"] for row in snap["curve"]),
                        elapsed=snap["curve"][-1]["elapsed"], replay_checked=bool(snap["checked"]),
                        route_precision=snap["signature"]["local"]["route_precision"])
        report.update(complete=True, partial=partial, quality_step=step, planned_step=cfg.until,
                      training=training, frozen_parameters=frozen, route_precision="fp32",
                      forward_precision=cfg.forward_precision,
                      updates=step-cfg.start, checkpoint_sha=digest["sha"], parent_sha=base_sha,
                      peak_GiB=torch.cuda.max_memory_allocated()/2**30, elapsed=time.monotonic()-start,
                      wandb=wb.id, sources=sources)
    seal(out / "summary.json", report)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
