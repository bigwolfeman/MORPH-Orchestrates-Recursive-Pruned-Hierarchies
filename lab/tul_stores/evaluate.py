"""Replay matched full-exposure continuations on the reference panel and real cache."""
from pathlib import Path

import hydra
import torch
import wandb

from lab.tul_stores.train import build, runtime, signature, load, metadata
from unpack import parent, read, save, check, sha
from lab.tul_stores.quality import evaluate
from lab.tul_stores.benchmark import benchmark


@hydra.main(config_path=".", config_name="wave", version_base=None)
@torch.no_grad()
def main(cfg):
    keys = runtime(cfg)
    check(cfg.action in ("quality", "timing") and cfg.resume is None, "invalid evaluation")
    root, out = Path(cfg.trained), Path(cfg.out)
    record = read(root/"summary.json")
    check(record["complete"] and record["data_sha"] == cfg.stream_sha and record["keys"] == keys and
          record["trained_steps"] == cfg.training.steps and record["scored_per_arm"] == cfg.scored and
          record["sha"] == read(root/"final.digest.json")["sha"], "not matched training")
    snap = load(root/"final.pt", signature(cfg))
    check(snap["step"] == cfg.training.steps, "partial snapshot")
    models = {}
    if cfg.action == "timing" or cfg.pair == "contextual":
        source = Path(cfg.control)/"final.pt"
        check(sha(source) == cfg.control_sha, "wrong reference")
        m, _ = parent(cfg, "cpu")
        m.load_state_dict(torch.load(source, map_location="cpu", weights_only=False)["model"], strict=True)
        models["all_active"] = m.eval().to(cfg.device)
    for key in keys:
        m = build(cfg, key)
        m.load_state_dict(snap["models"][key], strict=True)
        models[key] = m.eval()
    del snap
    config = metadata(cfg, keys)
    config["measurement"] = {name:sha(Path(__file__).with_name(name)) for name in
                             ("evaluate.py","cache.py","benchmark.py","quality.py")}
    config["trained_run"] = record
    save(out/"config.json",config)
    with wandb.init(project=cfg.project, name=out.name, mode="offline", dir=str(out), config=config) as wb:
        if cfg.action == "quality":
            summary = evaluate(cfg, models, out, wb)
        else:
            summary = dict(unfiltered=benchmark(cfg, models, out, wb), sha=sha(out/"timings.json"))
        summary.update(complete=True, trained_steps=record["trained_steps"], data_sha=cfg.stream_sha,
                       wandb=wb.id, peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        save(out/"summary.json", summary)
    print("__DONE__", flush=True)


if __name__=="__main__":
    main()
