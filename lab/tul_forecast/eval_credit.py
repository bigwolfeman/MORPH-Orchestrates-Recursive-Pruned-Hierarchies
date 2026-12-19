"""Score a sealed Paired Trajectory vs Other Document checkpoint.

A partial checkpoint scores the entire held-out panel. Only the length of
training changes. Keep this separate from the batch-one timing comparison.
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


HERE = Path(__file__).resolve().parent
INTERIM = HERE.parents[1] / "docs/experiments/results/2026-12-18-tul-two-learned-stages/interim-12000.json"
CANDIDATE = "paired_trajectory"
CONTROL = "other_document"
PARENT = "twice_learned"


def reference(cfg):
    """Use the 12k training recipe and independently recorded score digests."""
    root = Path(cfg.parent)
    check(sha(root / "config.json") == cfg.parent_config_sha, "wrong parent config")
    info = read(root / "config.json")
    recipe = OmegaConf.create(info["settings"])
    interim = read(INTERIM)
    check(cfg.start == interim["step"] == 12000 and cfg.until == 15000
          and set(cfg.arms) == {CANDIDATE, CONTROL}, "unexpected comparison")
    check(recipe.stream_sha == interim["stream_sha256"], "wrong source stream")
    base_sha = read(root / f"step{cfg.start}.digest.json")["sha"]
    check(base_sha == interim["training"]["primary"]["checkpoint_sha256"], "wrong warm start")
    source = interim["panels"][str(cfg.start)]["source"]["primary"]
    stage = root / f"at{cfg.start}"
    check(sha(stage / "summary.json") == source["summary_sha256"]
          and sha(stage / "scores.npz") == source["score_archive_sha256"], "12k scores changed")
    report = read(stage / "summary.json")
    check(report["complete"] and report["hashes"] == interim["panel_hashes"]
          and report["eval_draw_seed"] == recipe.policy.eval_draw_seed
          and report["bootstrap_seed"] == recipe.validation.bootstrap_seed
          and report["draws"] == recipe.validation.draws, "12k panel recipe changed")
    for name, expected in info["source"].items():
        check(sha(Path(stages.__file__).parent / name) == expected, f"source drift: {name}")
    return recipe, info, report, stage / "scores.npz", base_sha


def checkpoint(cfg, info, base_sha):
    path = Path(cfg.checkpoint)
    digest = read(path.with_suffix(".digest.json"))
    check(digest["bytes"] == path.stat().st_size and digest["sha"] == sha(path),
          "corrupt or incomplete continuation")
    snap = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    step = snap["step"]
    check(cfg.start < step <= cfg.until and step == digest["step"] == snap["curve"][-1]["step"],
          "checkpoint cursor mismatch")
    check(set(snap["models"]) == set(snap["opts"]) == set(cfg.arms), "wrong arms")
    sig = snap["signature"]
    credit = sig["credit"]
    check(credit["checkpoint_sha"] == base_sha and credit["parent"] == PARENT
          and credit["start"] == cfg.start and credit["end"] == cfg.until
          and credit["replicas"] == 2 and credit["arms"][CANDIDATE]["sibling"]
          and not credit["arms"][CONTROL]["sibling"], "wrong parent or baseline")
    settings = {k:v for k,v in info["settings"].items() if k not in ("out", "until", "resume")}
    check(sig["settings"] == settings and sig["stream"] == info["stream"]["files"]
          and all(sig["sources"][k] == v for k,v in info["source"].items()),
          "training and evaluation recipes differ")
    if step > credit["witness_step"]:
        replay = snap["checked"]
        check(replay and sha(replay["path"]) == replay["sha"], "missing cold replay record")
    rows = snap["curve"]
    web = sum(row["web_targets"] for row in rows)
    check(web == (step - cfg.start) * 6 * (settings["training"]["length"] - 8)
          and all(row["evaluated_per_arm"] == credit["replicas"] * row["targets"] for row in rows),
          "mismatched exposure")
    return snap, digest


def archive(path, panels):
    """Match the original evaluation draws, offsets, donor pairs and target buckets."""
    arrays = dict(panels)
    with np.load(path, allow_pickle=False) as source:
        for key, value in panels.items():
            np.testing.assert_array_equal(value, source[key])
        for key in ("web_draws", "chain_draws", "alias_draws"):
            arrays[key] = source[key]
        # Parent scores permit a paired change from initialization on the same windows.
        baseline = {k: source[k] for k in source.files if PARENT in k}
    return arrays, baseline


def append_arm(arrays, raw, name):
    """Keep the original exchange path, which keys on the architecture name."""
    for key, value in raw.items():
        if PARENT in key:
            target = key.replace(PARENT, name)
            check(target not in arrays, f"duplicate scores for {target}")
            arrays[target] = value
        else:
            check(key in arrays, f"unexpected shared array {key}")
            np.testing.assert_array_equal(value, arrays[key])
    local = arrays[f"web_{name}_local"]
    swapped = arrays[f"web_{name}_exchange_local"]
    pairs = arrays["pairs"]
    np.testing.assert_array_equal(swapped[pairs], local[pairs[:, ::-1]])


def contrasts(recipe, arrays, baseline, routes):
    """Resample unchanged web windows, donor pairs and independent question documents."""
    compared = quality.compare(recipe, arrays, CANDIDATE, CONTROL)
    compared["work"] = {}
    for domain in ("web", *recipe.families):
        ratio = routes[CANDIDATE][domain]["full"]["rate"] / routes[CONTROL][domain]["full"]["rate"]
        compared["work"][domain] = dict(full_work_ratio=ratio, within_five_percent=0.95 <= ratio <= 1.05)
    source = {**arrays, **baseline}
    result = {f"{CANDIDATE}_vs_{CONTROL}": compared}
    for name in (CANDIDATE, CONTROL):
        result[f"{name}_vs_12k"] = quality.compare(recipe, source, name, PARENT)
    return result


@torch.no_grad()
def score(recipe, cfg, snap, panel_record, parent_scores, wb):
    web, panels, shared, hashes = quality._panels(recipe)
    check(hashes == panel_record["hashes"], "panel differs from 12k")
    shared, baseline = archive(parent_scores, shared)
    arrays, arms, routes = dict(shared), {}, {}
    model = stages.build(recipe, PARENT).eval()
    model.backbone.set_step(recipe.base_updates + snap["step"])
    for name in (CANDIDATE, CONTROL):
        print("Scoring", snap["step"], cfg.arms[name], flush=True)
        model.load_state_dict(snap["models"][name], strict=True)
        raw = dict(shared)
        # The original stage implementation computes the donor exchange for
        # twice_learned only. Both checkpoints have that architecture.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            routes[name] = quality._stage(recipe, PARENT, model, web, panels, raw)
        append_arm(arrays, raw, name)
        arms[name] = quality._stats(recipe, arrays, name)
        print("Scored", name, arms[name]["web"], arms[name]["edited_accuracy"],
              routes[name]["exchange"]["web_loss_added"], flush=True)
    comparisons = contrasts(recipe, arrays, baseline, routes)
    path = Path(cfg.out) / "scores.npz"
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
                stream_summary_sha=sha(Path(recipe.stream) / "summary.json"))


@hydra.main(config_path=".", config_name="eval_credit", version_base=None)
def main(cfg):
    start = time.monotonic()
    out = Path(cfg.out)
    check(not (out / "scores.npz").exists() and not (out / "summary.json").exists(),
          "refusing to overwrite evaluation")
    recipe, info, panel_record, parent_scores, base_sha = reference(cfg)
    torch.set_num_threads(recipe.threads)
    torch.set_num_interop_threads(1)
    check(recipe.device == "cuda" and recipe.threads == 1 and torch.cuda.is_bf16_supported()
          and recipe.precision == "bf16" and recipe.replay.deterministic
          and os.getenv("CUBLAS_WORKSPACE_CONFIG") == recipe.replay.cublas_workspace,
          "wrong CUDA or thread configuration")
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
    sources = {p.name: sha(p) for p in (Path(__file__), HERE / "eval_credit.yaml", INTERIM)}
    meta = dict(settings=OmegaConf.to_container(cfg, resolve=True), parent_config=info,
                training_signature=snap["signature"], checkpoint=digest, parent_sha=base_sha,
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                partial=partial, cap_bytes=cap, sources=sources)
    seal(out / "config.json", meta)
    print("Starting", step, "partial" if partial else "final", "evaluation", flush=True)
    with wandb.init(project=cfg.project, mode="offline", name=out.name, dir=str(out), config=meta) as wb:
        with torch.compiler.set_stance("force_eager"):
            report = score(recipe, cfg, snap, panel_record, parent_scores, wb)
        torch.cuda.synchronize()
        check(sha(out / "scores.npz") == report["sha"], "score archive drift")
        training = dict(web_distinct=sum(row["web_targets"] for row in snap["curve"]),
                        distinct=sum(row["targets"] for row in snap["curve"]),
                        evaluated_per_arm=sum(row["evaluated_per_arm"] for row in snap["curve"]),
                        elapsed=snap["curve"][-1]["elapsed"], replay_checked=bool(snap["checked"]))
        report.update(complete=True, partial=partial, quality_step=step, planned_step=cfg.until,
                      training=training,
                      updates=step-cfg.start, checkpoint_sha=digest["sha"], parent_sha=base_sha,
                      peak_GiB=torch.cuda.max_memory_allocated()/2**30, elapsed=time.monotonic()-start,
                      wandb=wb.id, sources=sources)
    seal(out / "summary.json", report)
    print("Paired vs control", report["contrasts"][f"{CANDIDATE}_vs_{CONTROL}"], flush=True)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
