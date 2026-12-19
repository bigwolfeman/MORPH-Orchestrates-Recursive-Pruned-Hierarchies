"""One disposable update per arm. Never restore or save optimizer state."""
import gc
import math
from pathlib import Path
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
from tokenizers import Tokenizer
import torch
import wandb

from experiments.runtime import schedule, apply_schedule
from lxtul.build import make_optimizer
from lxtul.pcalm.train_lm import groups_manifest
from lab.tul_stages import model as stages
from unpack import check, read, sha, save
from . import checks, forecast as fc, paired


def inputs(cfg, recipe):
    t = cfg.test
    root = Path(recipe.stream)
    meta = read(root/"summary.json")
    check(meta["complete"] and cfg.data_sha == recipe.stream_sha == meta["data_sha"],
          "wrong stream")
    def array(name):
        path = root/name
        check(sha(path) == meta["files"][name], f"changed {name}")
        return np.load(path, mmap_mode="r")
    rows = np.flatnonzero(array("web_mask.npy")[t.first_batch])[:t.batch_rows]
    check(len(rows) == t.batch_rows == 2 and 0 < t.pad_last < t.length-8, "bad smoke batch")
    def tokens(x):
        return torch.tensor(x.astype(np.int64), device=cfg.device)
    ids = tokens(array("tokens.npy")[t.first_batch, rows, :t.length])
    keep = torch.ones_like(ids[:,8:], dtype=torch.bool)
    keep[-1,-t.pad_last:] = False
    ids[:,8:].masked_fill_(~keep, 0)
    panel = tokens(array("web.npy")[t.heldout_row:t.heldout_row+1,:t.prefix+t.targets])
    check(panel.shape == (1,t.prefix+t.targets), "wrong web panel")
    generator = torch.Generator(device=cfg.device).manual_seed(t.draw_seed)
    def draws(*shape):
        return torch.rand(*shape, 2, device=cfg.device, generator=generator)
    return ids, keep, draws(t.batch_rows,t.policy_replicas,t.length), panel, draws(*panel.shape)


def update(m, opt, ids, keep, draws, variant, recipe):
    watch = stages.watch(m)
    if hasattr(m, "forecast"):
        watch.update({f"adapter_{k}": p for k,p in m.forecast.named_parameters()})
    before = {k:p.detach().clone() for k,p in watch.items()}
    m.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if hasattr(m, "forecast"):
            loss, ce, stats = fc.objective(m, ids, draws[:,0], keep)
            mask = keep
        else:
            check(variant.baseline in ("sibling", "other_document"), "unknown baseline")
            loss, ce, stats = paired.objective(m, ids, draws, keep, sibling=variant.baseline=="sibling")
            mask = keep[:,None].expand_as(ce)
    loss.backward()
    grads = {k:p.grad.detach().clone() for k,p in watch.items() if k.endswith("_policy")}
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), recipe.training.grad_clip, error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-tick
    check(torch.isfinite(ce).all() and (ce[~mask]==0).all() and torch.isfinite(loss),
          "invalid token costs or padding")
    effects = {}
    for k,p in watch.items():
        check(p.grad is not None, f"no gradient for {k}")
        g = float(p.grad.abs().max())
        change = float((p.detach()-before[k]).abs().max())
        check(0 < g < math.inf and 0 < change < math.inf, f"dead update for {k}: {g}, {change}")
        effects[k] = dict(grad_max=g, update_max=change)
    check(all(bool(p.detach().isfinite().all()) for p in m.parameters()), "nonfinite parameter")
    places = int(mask.sum())
    check(int(stats["n_scored"]) == places, "padding counted as targets")
    metrics = dict(ce=float(ce.sum()/places), loss=float(loss.detach()), norm=float(norm),
                   update_seconds=elapsed, scored_per_second=places/elapsed,
                   **{k:float(v) for k,v in stats.items()})
    return metrics, effects, (ce.cpu(), {k:v.cpu() for k,v in grads.items()})


def run(cfg, wb, recipe, info, snapshot, batch):
    t, out = cfg.test, Path(cfg.out)
    ids, keep, draws, panel, u = batch
    tokenizer = Tokenizer.from_file(cfg.tokenizer)
    model = stages.build(recipe, "learned_revision")
    rates = schedule(info["settings"], recipe.training.batch_rows, t.schedule_step)
    check(t.schedule_step >= recipe.training.warmup_steps, "warmup unsupported")
    results, samples = {}, {}
    paired_reference = None
    for arm, v in cfg.variants.items():
        print(f"Starting {v.name}", flush=True)
        if hasattr(model,"forecast"):
            del model.forecast
        model.variant = recipe.variants[v.parent]
        model.load_state_dict(snapshot["models"][v.parent], strict=True)
        model.backbone.set_step(recipe.base_updates+t.schedule_step)
        torch.manual_seed(t.adapter_seed)
        if arm in fc.ARMS:
            fc.attach(model,arm,cfg.adapter)
        torch.cuda.reset_peak_memory_stats()
        opt = make_optimizer(model,recipe)
        apply_schedule(opt,rates)
        wb.config.update({arm:dict(optimizer_groups=groups_manifest(opt), schedule=rates,
                                   parameters=sum(p.numel() for p in model.parameters()))})
        report = checks.parity(model.eval(),panel,u,cfg)
        print("Causal checks",report,flush=True)
        metrics, effects, pair = update(model,opt,ids,keep,draws,v,recipe)
        if arm == "paired_trajectory":
            paired_reference = pair
        if arm == "other_document":
            costs, grads = paired_reference
            check(torch.equal(costs,pair[0]) and set(grads)=={"local_policy","upper_policy"},
                  "paired controls must see identical predictions")
            for key,grad in grads.items():
                delta = float((grad-pair[1][key]).abs().max())
                check(delta>0, f"baseline has no effect on {key}")
                report[key+"_gradient_delta"] = delta
            report["matched_ce"] = True
        model.zero_grad(set_to_none=True)
        del opt
        sample = checks.sample(model.eval(),panel,u,cfg)
        sample["text"] = tokenizer.decode(sample["words"])
        samples[arm] = sample
        report.update(replayed_tokens=len(sample["words"]),
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        results[arm] = dict(name=v.name, checks=report, step=metrics, changes=effects)
        save(out/f"{arm}.json", results[arm])
        wb.log({arm: results[arm]})
        print("Step",metrics, "peak MiB",report["peak_allocated_mib"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    check(set(results)==set(fc.ARMS)|{"paired_trajectory","other_document"}, "missing comparison")
    save(out/"samples.json", dict(prompt=tokenizer.decode(panel[0,:t.prefix].tolist()), samples=samples))
    return results


@hydra.main(config_path=".", config_name="smoke", version_base=None)
def main(cfg):
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg.seed)
    t = cfg.test
    check(cfg.device=="cuda" and torch.cuda.is_bf16_supported() and cfg.threads==1
          and t.training_precision=="bf16" and not t.compile and t.sampling_temperature==1
          and t.first_batch==t.schedule_step==cfg.checkpoint_step, "wrong smoke recipe")
    free,total = torch.cuda.mem_get_info()
    cap = min(cfg.max_gib*2**30,free-cfg.reserve_gib*2**30)
    check(cap>0, "insufficient free memory")
    torch.cuda.set_per_process_memory_fraction(cap/total, device=0)
    path, out = Path(cfg.checkpoint), Path(cfg.out)
    print(f"Free {free/2**20:.0f} MiB, PyTorch cap {cap/2**20:.0f} MiB. Checking inputs.",flush=True)
    check(sha(path)==cfg.checkpoint_sha, "wrong 12k checkpoint")
    info = read(path.parent/"config.json")
    recipe = OmegaConf.create(info["settings"])
    snapshot = torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    check(snapshot["step"]==cfg.checkpoint_step, "wrong warm start step")
    batch = inputs(cfg,recipe)
    here = Path(__file__).resolve().parent
    files = [*here.glob("*.py"),here/"smoke.yaml",here/"smoke.sh",
             *(here.parent/"tul_stages"/f for f in ("cache.py","model.py","ragged.py"))]
    sources = {str(p.relative_to(here.parent)):sha(p) for p in files}
    meta = dict(settings=OmegaConf.to_container(cfg,resolve=True), parent_config=info,
                gpu=torch.cuda.get_device_name(), cap_bytes=cap, initial_free_bytes=free,
                torch=str(torch.__version__), cuda=torch.version.cuda, sources=sources,
                tokenizer_sha=sha(cfg.tokenizer))
    save(out/"config.json",meta)
    with wandb.init(project=cfg.project,mode="offline",dir=str(out),name=out.name,config=meta) as wb:
        with torch.compiler.set_stance("force_eager"):
            results = run(cfg,wb,recipe,info,snapshot,batch)
        summary = dict(wandb=wb.id, attempt=out.name, gpu=meta["gpu"], cap_bytes=cap,
                       checkpoint_sha=cfg.checkpoint_sha, data_sha=cfg.data_sha,
                       revision=recipe.revision, sources=sources, results=results)
    save(out/"summary.json", summary)
    print("Completed seven disposable updates and seeded replays.",flush=True)


if __name__ == "__main__":
    main()
