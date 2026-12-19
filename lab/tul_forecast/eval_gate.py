"""Score Forecast-Aware TUL and Encoder Gate on the original held-out panels.

Both checkpoints use the fp32 converged teacher and bf16 main forward.
The saved 12k Learned Revision scores use the original stage evaluator.
Only the difference between the two new arms isolates the gate inputs.
"""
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
from . import batched, eval_credit, forecast

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "eval_credit.yaml"
PARENT = "learned_revision"
CANDIDATE, CONTROL = forecast.GATES


def checkpoint(cfg, info, base_sha):
    """Accept the gate continuation only. Keep training and scoring precision separate."""
    path = Path(cfg.checkpoint)
    digest = read(path.with_suffix(".digest.json"))
    check(digest["bytes"] == path.stat().st_size and digest["sha"] == sha(path),
          "missing or corrupt gate checkpoint")
    snap = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    step, rows, sig = snap["step"], snap["curve"], snap["signature"]
    check(cfg.start == 12000 < step <= cfg.until == 15000 and step == digest["step"] == rows[-1]["step"],
          "wrong milestone or training cursor")
    check(tuple(cfg.arms) == forecast.GATES and set(snap["models"]) == set(snap["opts"]) == set(cfg.arms)
          and "gate" in sig, "expected a sealed gate pair")
    gate = sig["gate"]
    check(gate["checkpoint_sha"] == base_sha and gate["parent"] == PARENT
          and gate["start"] == cfg.start and gate["end"] == cfg.until
          and gate["route_precision"] in ("fp32", "bf16") and tuple(gate["arms"]) == forecast.GATES,
          "wrong parent, route precision or gate arms")
    expected = {k:v for k,v in info["settings"].items() if k not in ("out", "until", "resume")}
    check(sig["settings"] == expected and sig["stream"] == info["stream"]["files"]
          and all(sig["sources"][k] == v for k,v in info["source"].items()),
          "checkpoint and held-out recipes differ")
    parity = snap["history"]["parity"]
    check(sha(parity["path"]) == parity["sha"], "changed gate parity evidence")
    if step > gate["witness_step"]:
        replay = snap["checked"]
        check(replay and sha(replay["path"]) == replay["sha"], "missing cold replay evidence")
    web = sum(row["web_targets"] for row in rows)
    check(web == (step - cfg.start) * 6 * (expected["training"]["length"] - 8)
          and all(row[k + "/n_scored"] == row["targets"] for row in rows for k in cfg.arms),
          "mismatched exposure")
    return snap, digest


def suffix_check(recipe, model, x, u, keep, q, h, trace):
    """Use the stage panel's suffix intervention and fp32 drift limits."""
    t = torch.arange(x.size(1), device=x.device)[None]
    cut = (q if q is not None else recipe.validation.prefix + torch.arange(len(x), device=x.device))[:, None]
    changed = torch.where(t >= cut, (x + 87) % recipe.flat.vocab_size, x)
    visible = t[:, 8:] <= cut

    def unchanged(a, b):
        check(torch.equal(a.local[t < cut], b.local[t < cut])
              and torch.equal(a.full[t < cut], b.full[t < cut]), "noncausal gate action")

    h2, other = batched.hidden(model, changed, u, keep)
    unchanged(trace, other)
    audit = {"bf16": quality._projection_drift(model, h[visible], h2[visible])}
    if audit["bf16"]["changed_states"]:
        with torch.autocast(x.device.type, enabled=False):
            a, before = batched.hidden(model, x, u, keep)
            b, after = batched.hidden(model, changed, u, keep)
            unchanged(before, after)
            drift = audit["fp32"] = quality._projection_drift(model, a[visible], b[visible])
            check(drift["max_error"] < recipe.tol and drift["greedy_changes"] == 0,
                  f"noncausal predictions {audit}")
    return audit


def domain(recipe, model, name, arrays, family, ids, q=None):
    """Evaluate one route per window, sharing taped draws across all four question renderings."""
    v = recipe.validation
    key = f"{family}_{name}"
    draws = torch.as_tensor(arrays[family + "_draws"], device=ids.device)
    if q is not None:
        draws = draws.repeat_interleave(4, dim=0)
    check(draws.shape == (*ids.shape, 2) and draws.dtype == torch.float32, "invalid route tape")
    t = torch.arange(ids.size(1), device=ids.device)[None]
    lengths = q + 1 if q is not None else ids.new_full((len(ids),), ids.size(1))
    local, full, losses, hits, passes = [], [], [], [], []
    work = {}
    for start in range(0, len(ids), v.eval_batch):
        part = slice(start, start + v.eval_batch)
        x, u = ids[part], draws[part]
        keep = t[:, 8:] < lengths[part, None]
        # batched.hidden uses fp32 for both the teacher and the policy replay.
        # Only its main core and decoder follow the enclosing bf16 autocast.
        h, trace = batched.hidden(model, x, u, keep)
        check(h.ndim == 3 and h.shape[:2] == keep.shape, "misaligned predictions")
        local.append(trace.local)
        full.append(trace.full)
        passes.append(trace.stats["teacher_passes"])
        for k, value in trace.stats.items():
            if k.startswith(("padded_", "open_", "n_")):
                work[k] = work.get(k, 0) + value
        if start == 0:
            audit = suffix_check(recipe, model, x, u, keep, None if q is None else q[part], h, trace)
        if q is None:
            states, gold = h[:, v.prefix - 8:], x[:, v.prefix:]
        else:
            row, pos = torch.arange(len(x), device=x.device), q[part]
            states, gold = h[row, pos - 8], x[row, pos]
        loss, greedy = quality.ref.scores(model, states, gold)
        losses.append(loss)
        hits.append(greedy == gold)
    shape = (recipe.windows, v.targets // 8, 8) if q is None else (recipe.documents, 2, 2)
    arrays[key] = torch.cat(losses).cpu().numpy().reshape(shape)
    arrays[key + "_ok"] = torch.cat(hits).cpu().numpy().reshape(shape)
    check(np.isfinite(arrays[key]).all(), "nonfinite scores")
    local, full = torch.cat(local), torch.cat(full)
    check(torch.equal(local, (t % 2 == 1) & (t < lengths[:, None]))
          and torch.equal(full[:, :8], (t[:, :8] % 4 == 3).expand(len(ids), -1))
          and not (full & ~local).any(), "invalid local closes, seed or padding")
    rounds = torch.stack(passes)
    check(bool((rounds > 0).all()) if name == CANDIDATE else not rounds.any(), "wrong teacher")
    count = int(lengths.sum())
    stats = dict(tokens=count, decisions_after_seed=count - 8 * len(ids),
                 work={k:int(v) for k,v in work.items()}, suffix_check=audit,
                 teacher_passes=dict(total=int(rounds.sum()), batches=len(rounds), max=int(rounds.max())))
    check(stats["work"]["n_tokens"] == count, "token counts differ")
    for kind, mask in (("local", local), ("full", full)):
        arrays[key + "_" + kind] = mask.cpu().numpy()
        total = int(mask.sum())
        check(stats["work"]["n_" + kind] == total, "route counts differ")
        stats[kind] = dict(count=total, rate=total / count,
                           rate_after_seed=int(mask[:, 8:].sum()) / stats["decisions_after_seed"],
                           open_rows=int((~mask.gather(1, lengths[:, None] - 1)).sum()))
    print("Scored", key, "revisions/token", stats["full"]["rate"],
          "teacher", stats["teacher_passes"], flush=True)
    return stats


def contrasts(recipe, arrays, routes):
    comparisons = {}
    for left, right in ((CANDIDATE, CONTROL), (CANDIDATE, PARENT), (CONTROL, PARENT)):
        result = quality.compare(recipe, arrays, left, right)
        result["work"] = {}
        for domain_name in ("web", *recipe.families):
            ratio = routes[left][domain_name]["full"]["rate"] / routes[right][domain_name]["full"]["rate"]
            result["work"][domain_name] = dict(full_work_ratio=ratio, within_five_percent=0.95 <= ratio <= 1.05)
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
    model = stages.build(recipe, PARENT)
    gate = OmegaConf.create(snap["signature"]["gate"])
    for name in forecast.GATES:
        print("Scoring", snap["step"], name, flush=True)
        forecast.attach(model, name, gate.adapter)
        model.load_state_dict(snap["models"][name], strict=True)
        model.backbone.set_step(recipe.base_updates + snap["step"])
        model.eval()
        with torch.autocast(web.device.type, dtype=torch.bfloat16):
            routes[name] = {"web":domain(recipe, model, name, arrays, "web", web)}
            for family, data in panels.items():
                ids, positions, _ = quality.ref.depth.cases(data)
                routes[name][family] = domain(
                    recipe, model, name, arrays, family, torch.as_tensor(ids, device=web.device),
                    torch.as_tensor(positions, device=web.device, dtype=torch.long))
        arms[name] = quality._stats(recipe, arrays, name)
        print(name, "web CE", arms[name]["web"], "edited", arms[name]["edited_accuracy"], flush=True)
        del model.forecast
    comparisons = contrasts(recipe, arrays, routes)
    path = out / "scores.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    direct = comparisons[f"{CANDIDATE}_vs_{CONTROL}"]
    wb.log(dict(quality_step=snap["step"], arms=arms, routes=routes,
                web_loss_saved=direct["web_loss_saved"][0],
                edited_accuracy_gain=direct["edited_accuracy_gain"][0], contrasts=comparisons))
    return dict(arms=arms, routes=routes, contrasts=comparisons, hashes=hashes, sha=sha(path),
                eval_draw_seed=recipe.policy.eval_draw_seed, bootstrap_seed=recipe.validation.bootstrap_seed,
                draws=recipe.validation.draws, stream_sha=recipe.stream_sha,
                stream_summary_sha=sha(Path(recipe.stream) / "summary.json"),
                archived_parent=dict(name=PARENT, step=panel_record["quality_step"],
                                     score_sha=panel_record["sha"], route_precision="bf16_autocast"))


@hydra.main(config_path=".", config_name="eval_gate", version_base=None)
def main(cfg):
    start = time.monotonic()
    out = Path(cfg.out)
    check(not (out / "scores.npz").exists() and not (out / "summary.json").exists(),
          "refusing to overwrite evaluation")
    # Both comparisons share this pinned parent, panel manifest and archived draws.
    recipe, info, panel_record, parent_scores, base_sha = eval_credit.reference(OmegaConf.load(REFERENCE))
    torch.set_num_threads(recipe.threads)
    torch.set_num_interop_threads(1)
    check(recipe.device == "cuda" and recipe.threads == 1 and torch.cuda.is_bf16_supported()
          and cfg.route_precision == "fp32" and cfg.forward_precision == recipe.precision == "bf16"
          and recipe.replay.deterministic and os.getenv("CUBLAS_WORKSPACE_CONFIG") == recipe.replay.cublas_workspace,
          "wrong CUDA, precision or thread configuration")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(recipe.seed)
    free, total = torch.cuda.mem_get_info()
    cap = min(cfg.max_gib * 2**30, free - cfg.reserve_gib * 2**30)
    check(cap > 0, "insufficient memory for evaluation")
    torch.cuda.set_per_process_memory_fraction(cap / total, device=0)
    snap, digest = checkpoint(cfg, info, base_sha)
    step = snap["step"]
    partial = step != cfg.until
    sources = {p.name:sha(p) for p in (Path(__file__), HERE / "eval_gate.yaml", REFERENCE,
                                      Path(eval_credit.__file__), eval_credit.INTERIM,
                                      Path(batched.__file__), Path(forecast.__file__))}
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
                        route_precision=snap["signature"]["gate"]["route_precision"])
        report.update(complete=True, partial=partial, quality_step=step, planned_step=cfg.until,
                      training=training, route_precision=cfg.route_precision, forward_precision=cfg.forward_precision,
                      updates=step-cfg.start, checkpoint_sha=digest["sha"], parent_sha=base_sha,
                      peak_GiB=torch.cuda.max_memory_allocated()/2**30, elapsed=time.monotonic()-start,
                      wandb=wb.id, sources=sources)
    seal(out / "summary.json", report)
    print("Forecast vs control", report["contrasts"][f"{CANDIDATE}_vs_{CONTROL}"], flush=True)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
