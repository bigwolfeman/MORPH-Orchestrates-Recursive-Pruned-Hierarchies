"""Join sealed Flat14, primary and control score archives on the original 12k panel.

Run as python -m lab.tul_stages.compare_window. The only model artifact
opened for a partial run is its sealed restart, mapped on CPU to recover
the carried evaluation hashes. No model is instantiated.
"""
import argparse
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from omegaconf import OmegaConf
import torch

from lab.tul_stores.quality import _arm, _paired, _require as check


STEPS = (0, 3000, 6000, 12000)
TUL = ("twice_learned", "learned_revision", "learned_group", "fixed_pair")
NAMES = (*TUL, "flat14", "all_active")
GROUPS = dict(flat=("flat14",), primary=TUL[:2], controls=TUL[2:])
BUCKETS = ("repeated_pair", "other_seen", "first")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified(path, digest):
    check(sha(path) == digest, f"checksum mismatch: {path.name}")


def settings(info):
    return {k:v for k,v in info["settings"].items() if k not in ("pair", "resume", "out", "until")}


def stream(info):
    cfg = OmegaConf.create(info["settings"])
    root = Path(cfg.stream)
    data = read(root/"summary.json")
    check(data["complete"] and data == info["stream"] and cfg.stream_sha == data["data_sha"],
          "wrong mixed stream")
    check((cfg.windows, cfg.validation.prefix, cfg.validation.targets, cfg.documents,
           cfg.validation.draws, cfg.training.steps, cfg.training.batch_rows, cfg.training.length,
           cfg.initial_prefix, list(cfg.families)) == (512,768,128,256,10000,48000,8,1024,8,["chain","alias"]),
          "unexpected panel or exposure")
    for name, stamp in data["files"].items():
        verified(root/name, stamp)
    lengths = np.load(root/"lengths.npy", mmap_mode="r")
    tokens = np.load(root/"tokens.npy", mmap_mode="r")
    digest = hashlib.sha256(lengths)
    digest.update(tokens)
    check(digest.hexdigest() == cfg.stream_sha, "wrong token or mask bytes")
    web = np.load(root/"web_mask.npy", mmap_mode="r")
    check(lengths.shape == web.shape == (48000,8) and web.dtype == np.bool_
          and (web.sum(1) == 6).all() and (lengths[web] == 1024).all(), "wrong web exposure")
    exposure = {s:dict(scored=int(lengths[:s].astype(np.int64).sum()-s*8*8),
                       web_scored=s*6*1016) for s in STEPS}
    hashes = {k:data["files"][k] for k in ("web.npy", "pairs.npy", "eval.json",
                                         "chain_head_first_16.npz", "alias_head_first_16.npz")}
    common = {"pairs":np.load(root/"pairs.npy")}
    np.testing.assert_array_equal(np.sort(common["pairs"].ravel()), np.arange(cfg.windows))
    check(common["pairs"].shape == (256,2), "wrong exchange units")
    for family in cfg.families:
        with np.load(root/f"{family}_head_first_16.npz") as doc:
            common[family+"_q"] = 4*doc["position"] + 6
    return cfg, exposure, hashes, common, sha(root/"summary.json")


def run_root(source, through):
    folder = source.parent if source.name == "summary.json" else source
    return folder.parent if folder.name == f"at{through}" else folder


def index(source, group, through, reference, exposure):
    """A completed window owns history. A partial step owns only its earlier history."""
    folder = run_root(source, through)
    info = read(folder/"config.json")
    expected = settings(reference)
    if group == "flat":
        # Flat14 has no TUL routing design. Require those fields to
        # agree between the two TUL pairs and every shared setting across all.
        del expected["design"], expected["variants"]
    check(info["settings"]["pair"] == group and set(info["params"]) == set(GROUPS[group])
          and settings(info) == expected and info["stream"] == reference["stream"]
          and all(info[k] == reference[k] for k in ("torch","gpu","cuda")),
          f"{group}: changed recipe, stream or runtime")
    check(info["source"]["quality.py"] == sha(Path(__file__).with_name("quality.py")),
          "quality evaluator drift")
    run_path = folder/"summary.json"
    completed = run_path.is_file()
    if completed:
        run = read(run_path)
        step = run["step"]
        check(run["complete"] and step in STEPS and step >= through and set(run["keys"]) == set(GROUPS[group])
              and run["data_sha"] == reference["settings"]["stream_sha"]
              and all(run[k] == v for k,v in exposure[step].items()), "invalid completed run")
        checkpoint = Path(run["checkpoint"])
    else:
        check(through in (3000,6000), "12k requires a finalized training summary")
        step = through
        checkpoint = folder/f"step{step}.pt"
    stamp = read(checkpoint.with_suffix(".digest.json"))
    check(stamp["step"] == step and checkpoint.stat().st_size == stamp["bytes"], "unsealed checkpoint")
    verified(checkpoint, stamp["sha"])
    if not completed:
        # The trainer saves before evaluating the current step. The final
        # atN panel therefore has no parent digest until the following save.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        check(state["step"] == step == state["curve"][-1]["step"]
              and set(state["models"]) == set(GROUPS[group])
              and state["signature"]["settings"]["stream_sha"] == info["settings"]["stream_sha"]
              and state["signature"]["sources"] == info["source"], "partial checkpoint mismatch")
        for name in GROUPS[group]:
            for field, key in (("targets","scored"), ("web_targets","web_scored")):
                check(sum(row[f"{name}/{field}"] for row in state["curve"]) == exposure[step][key],
                      "partial exposure mismatch")
        current = folder/f"at{step}"
        run = dict(history=dict(state["history"]), replay=state["checked"])
        run["history"][str(step)] = dict(folder=str(current), sha=sha(current/"summary.json"))
        del state
    replay = run["replay"]
    check(replay, "missing cold replay")
    verified(Path(replay["path"]), replay["sha"])
    witness = read(replay["path"])
    check(witness["step"] == info["settings"]["replay"]["step"]+1, "wrong restart witness")
    meta = dict(complete=completed, step=step, params=info["params"], checkpoint_sha256=stamp["sha"],
                replay_sha256=replay["sha"], replay_batch=witness["exact"]["batch"],
                config_sha256=sha(folder/"config.json"), **exposure[step])
    if completed:
        meta.update(summary_sha256=sha(run_path), wandb=run["wandb"], peak_GiB=run["peak_GiB"],
                    pair_tps=run["pair_tps"])
    return run["history"], meta


def scores(cfg, arrays, name):
    result = _arm(cfg, arrays, name)
    losses = arrays["web_"+name].astype(float).reshape(cfg.windows,cfg.validation.targets)
    result["buckets"] = {}
    for idx, label in enumerate(BUCKETS):
        selected = losses[arrays["web_bucket"] == idx]
        check(selected.size > 0, "empty web category")
        result["buckets"][label] = dict(targets=int(selected.size), frequency=selected.size/losses.size,
                                        loss=float(selected.mean()), contribution=float(selected.sum()/losses.size))
    return result


def route(cfg, arrays, key, recorded, family):
    prefix = f"{family}_{key}"
    low, high = arrays[prefix+"_local"], arrays[prefix+"_full"]
    lengths = (np.full(cfg.windows, cfg.validation.prefix+cfg.validation.targets)
               if family == "web" else np.repeat(arrays[family+"_q"]+1,4))
    valid = np.arange(low.shape[1])[None,:] < lengths[:,None]
    check(low.shape == high.shape == valid.shape and low.dtype == high.dtype == np.bool_
          and not (high & ~low).any() and not (low & ~valid).any()
          and (low[:,:8] == (np.arange(8)%2 == 1)).all()
          and (high[:,:8] == (np.arange(8)%4 == 3)).all(), "invalid actions")
    if key in ("fixed_pair", "learned_revision"):
        np.testing.assert_array_equal(low, valid & (np.arange(low.shape[1])%2 == 1))
    if key in ("fixed_pair", "learned_group"):
        np.testing.assert_array_equal(high, low & (low.cumsum(1)%2 == 0))
    tokens = int(lengths.sum())
    report = dict(tokens=tokens, decisions_after_seed=tokens-8*len(lengths))
    for level, mask in (("local",low),("full",high)):
        count = int(mask.sum())
        report[level] = dict(count=count, rate=count/tokens,
                             rate_after_seed=int(mask[:,8:].sum())/report["decisions_after_seed"],
                             open_rows=int((~mask[np.arange(len(mask)),lengths-1]).sum()))
    check(all(recorded[k] == val for k,val in report.items()), "route summary drift")
    work = recorded["work"]
    check(work["n_tokens"] == tokens and work["n_correction"] == int((low & ~high).sum()),
          "work counts differ")
    report["work"] = {k:int(v) for k,v in work.items()}
    return report


def load_stage(cfg, histories, step, shared, hashes, stream_sha):
    arrays, arms, routes, source, checks = {}, {}, {}, {}, {}
    for group, members in GROUPS.items():
        entry = histories[group][str(step)]
        root = Path(entry["folder"])
        verified(root/"summary.json", entry["sha"])
        status = read(root/"summary.json")
        names = set(members) | ({"all_active"} if group == "flat" and step == 0 else set())
        check(status["complete"] and status["quality_step"] == step and set(status["arms"]) == names
              and status["hashes"] == hashes and status["stream_sha"] == cfg.stream_sha
              and status["stream_summary_sha"] == stream_sha and status["draws"] == cfg.validation.draws
              and status["bootstrap_seed"] == cfg.validation.bootstrap_seed
              and status["eval_draw_seed"] == cfg.policy.eval_draw_seed, "different scored panel or seed")
        if "all_active" in names:
            check(status["control_sha"] == cfg.control_sha, "wrong All-active anchor")
        verified(root/"scores.npz", status["sha"])
        source[group] = dict(score_archive_sha256=status["sha"], summary_sha256=entry["sha"],
                             wandb=status["wandb"])
        with np.load(root/"scores.npz", allow_pickle=False) as archive:
            for key in ("pairs","chain_q","alias_q","web_bucket",
                        *(("web_draws","chain_draws","alias_draws") if group != "flat" else ())):
                current = archive[key]
                if key in shared:
                    np.testing.assert_array_equal(current, shared[key])
                else:
                    shared[key] = current
            for key in archive.files:
                if key not in shared:
                    check(key not in arrays, "duplicate score array")
                    arrays[key] = archive[key]
        arrays.update(shared)
        for name in names:
            arms[name] = scores(cfg, arrays, name)
            check(arms[name] == status["arms"][name], f"{name}: published score drift")
        for name, record in status["routes"].items():
            routes[name] = {family:route(cfg, arrays, name, record[family], family)
                            for family in ("web", *cfg.families)}
            if name == "twice_learned":
                routes[name]["exchange"] = exchange(cfg, arrays, record)
        checks.update(status["contrasts"])
    return arrays, arms, routes, source, checks


def exchange(cfg, arrays, recorded):
    name = "twice_learned"
    report = route(cfg,arrays,name+"_exchange",recorded["exchange"],"web")
    pairs = arrays["pairs"]
    key = "web_"+name
    np.testing.assert_array_equal(arrays[key+"_exchange_local"][pairs], arrays[key+"_local"][pairs[:,::-1]])
    delta = (arrays[key+"_exchange"].astype(float)-arrays[key]).mean((1,2))
    effect = _paired(cfg.validation, [delta[pairs].mean(1)])
    ratio = report["full"]["count"]/recorded["web"]["full"]["count"]
    np.testing.assert_allclose(effect, recorded["exchange"]["web_loss_added"], atol=1e-12, rtol=0)
    check(ratio == recorded["exchange"]["full_work_ratio"], "exchange revision count drift")
    report.update(web_loss_added=effect, full_work_ratio=ratio, within_five_percent=0.95<=ratio<=1.05)
    return report


@lru_cache(maxsize=6)
def bootstrap_weights(seed, draws, sizes):
    """Reuse the original stratified draw indices across models and times.

    Rows of each matrix count the resampled units. Equal stratum weights
    preserve the original separate chain and alias resampling.
    """
    rng = np.random.default_rng(seed)
    result = []
    for n in sizes:
        weights = np.empty((draws,n), dtype=np.float64)
        for start in range(0, draws, 512):
            block = weights[start:start+512]
            ix = rng.integers(n, size=block.shape)
            ix += n*np.arange(len(block))[:,None]
            block[:] = np.bincount(ix.ravel(), minlength=ix.size).reshape(block.shape)
        weights /= n*len(sizes)
        result.append(weights)
    return result


def estimates(cfg, arrays):
    """Keep the point estimate and every joint draw. Subtract before taking quantiles."""
    def paired(parts):
        weights = bootstrap_weights(cfg.validation.bootstrap_seed, cfg.validation.draws,
                                    tuple(len(p) for p in parts))
        center = np.mean([p.mean(0) for p in parts], axis=0)
        samples = sum(w @ p for w,p in zip(weights,parts,strict=True))
        return np.vstack((center,samples))

    web = np.stack([arrays["web_"+name].astype(float) for name in NAMES],axis=-1)
    bucket = arrays["web_bucket"].reshape(web.shape[:-1])
    stats = {"web_loss_saved":paired([-web.mean((1,2))])}
    for j,label in enumerate(BUCKETS):
        stats["bucket:"+label] = paired([-(web*(bucket==j)[...,None]).mean((1,2))])
    for world, kind in enumerate(("clean","edited")):
        for suffix, metric, sign in (("", "loss_saved", -1), ("_ok","accuracy_gain",1)):
            docs = []
            for family in cfg.families:
                values = np.stack([arrays[family+"_"+name+suffix][:,world] for name in NAMES],axis=-1)
                docs.append(sign*values.mean(1,dtype=np.float64))
            stem = f"{kind}_{metric}"
            stats[stem] = paired(docs)
            for offset in (2,6):
                stats[f"{stem}_{offset}"] = paired([d[arrays[fam+"_q"]%8 == offset]
                                                   for fam,d in zip(cfg.families,docs,strict=True)])
    return stats


def effect(stats, coefficients):
    """Positive values mean lower loss or higher accuracy on the candidate."""
    result = {"bucket_web_loss_saved":{}}
    for key, estimates in stats.items():
        values = sum(weight * estimates[:,NAMES.index(name)] for name,weight in coefficients.items())
        interval = [float(values[0]), *np.quantile(values[1:], [.025,.975]).tolist()]
        if key.startswith("bucket:"):
            result["bucket_web_loss_saved"][key[7:]] = interval
        else:
            result[key] = interval
    np.testing.assert_allclose(sum(b[0] for b in result["bucket_web_loss_saved"].values()),
                               result["web_loss_saved"][0], atol=1e-12, rtol=0)
    return result


def assert_intervals(observed, expected):
    if isinstance(expected, dict):
        check(set(observed) == set(expected), "published contrast fields differ")
        for key, value in expected.items():
            assert_intervals(observed[key], value)
    else:
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)


def compare(cfg, stats, routes, checks):
    contrasts = {}
    for left,right in combinations(NAMES,2):
        key = f"{left}_vs_{right}"
        result = effect(stats, {left:1,right:-1})
        if left in routes and right in routes:
            result["work"] = {}
            for family in ("web", *cfg.families):
                ratio = routes[left][family]["full"]["rate"] / routes[right][family]["full"]["rate"]
                result["work"][family] = dict(full_work_ratio=ratio, within_five_percent=0.95<=ratio<=1.05)
        contrasts[key] = result
    for key, archived in checks.items():
        assert_intervals(contrasts[key], archived)
    return contrasts


def aggregate(sources, through):
    ref = read(run_root(sources["primary"], through)/"config.json")
    cfg, exposure, hashes, common, stamp = stream(ref)
    histories, runs = {}, {}
    for group, path in sources.items():
        histories[group], runs[group] = index(path, group, through, ref, exposure)
    check(len({r["replay_batch"] for r in runs.values()}) == 1, "replayed different training rows")
    panels = {}
    for step in STEPS:
        if step > through:
            break
        data, arms, routes, source, checks = load_stage(cfg, histories, step, common, hashes, stamp)
        if not step:
            anchor = {k:v for k,v in data.items() if k.endswith(("_all_active","_all_active_ok"))}
            anchor_stats = arms["all_active"]
        else:
            data.update(anchor)
            arms["all_active"] = anchor_stats
        stats = estimates(cfg, data)
        if not step:
            initial = stats
        changes = {k:v-initial[k] for k,v in stats.items()}
        contrasts = compare(cfg, stats, routes, checks)
        interaction = effect(stats,dict(twice_learned=1,learned_revision=-1,learned_group=-1,fixed_pair=1))
        panels[str(step)] = dict(scores=arms, source=source, exposure=exposure[step],
                                 routes=routes, contrasts=contrasts, lower_interaction=interaction,
                                 changes_from_initial={k:effect(changes,{k:1}) for k in NAMES[:-1]})
        print("Matched milestone",step,"web",{k:round(arms[k]["web"],6) for k in NAMES},flush=True)
    return dict(status="intermediate", through=through, window_complete=through==12000,
                schedule_steps=cfg.training.steps, seed=cfg.seed, families=list(cfg.families),
                draws=cfg.validation.draws, bootstrap_seed=cfg.validation.bootstrap_seed,
                eval_draw_seed=cfg.policy.eval_draw_seed, stream_sha256=cfg.stream_sha,
                stream_summary_sha256=stamp, panel_hashes=hashes, training=runs, panels=panels,
                definitions=dict(interval="estimate, lower and upper paired 95% bounds conditional on one seed",
                                 sign="positive favors the left arm or improvement since initialization",
                                 fixed_anchor="All-active is the archived step-zero reference at all milestones",
                                 lower_with_learned_upper="twice_learned_vs_learned_revision",
                                 lower_with_fixed_upper="learned_group_vs_fixed_pair",
                                 lower_interaction="lower effect under learned upper minus lower effect under fixed upper",
                                 web_exchange="routes.twice_learned.exchange measures added loss per web target",
                                 work="relative full revisions per token in each domain, including seed",
                                 scope="held-out quality and revision counts only"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for group in GROUPS:
        parser.add_argument("--"+group, type=Path, required=True,
                            help="completed run summary.json or its run directory")
    parser.add_argument("--through", type=int, choices=STEPS[1:], default=12000,
                        help="allow 3000/6000 interim evaluation from atN/summary.json and its checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists(), "refusing to overwrite an earlier comparison")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sources = {}
    for group in GROUPS:
        source = getattr(args,group)
        if source.is_dir():
            source = source/"summary.json"
        check(source.name == "summary.json", "expected a run or a milestone summary")
        sources[group] = source
    report = aggregate(sources,args.through)
    payload = json.dumps(report,allow_nan=False,indent=2)
    check("/home/" not in payload and "/mnt/" not in payload and "/tmp/" not in payload,
          "remove local paths from aggregate")
    with args.out.open("x") as out:
        out.write(payload+"\n")
    print("Wrote comparison through",args.through,flush=True)


if __name__ == "__main__":
    main()
