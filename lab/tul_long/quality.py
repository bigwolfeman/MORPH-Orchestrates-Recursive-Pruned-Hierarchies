"""Paired continuation learning curves and causal split frequencies.

The reference scorer supplies the original fixtures, random draws, controls
and language losses. A separate encoder pass replays the grouping decisions
on exactly those draws. The old checkpoint needs only its encoder and token
embedding for this replay. No scores are estimated from training telemetry.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import torch

from lab.tul_stores import quality as storage


ARMS = ("contextual", "token_hnet")


def _digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _protocol(settings):
    """Only the optimizer stream, training horizon and training draws can change."""
    fixed = ("parent", "parent_sha", "revision", "seed", "precision", "validation", "design",
             "fixture_root", "families", "orders", "lengths", "documents", "phases",
             "manifest", "fresh", "windows", "reference", "score_sha", "control_sha")
    return dict(**{k: settings[k] for k in fixed},
                variants={k: settings["variants"][k] for k in ARMS},
                policy={k: v for k, v in settings["policy"].items() if k != "seed"})


def _baseline(cfg, out, ref):
    root = Path(cfg.history.root)
    index = ref.read(root / "aggregate.json")
    jobs = index["jobs"]["contextual"]
    directory = root / jobs["quality"]
    scores, config = directory / "scores.npz", directory / "config.json"
    status, info = ref.read(directory / "summary.json"), ref.read(config)
    old = info["settings"]
    current = OmegaConf.to_container(cfg, resolve=True)
    protocol = _protocol(old)
    ref.check(protocol == _protocol(current), "changed routing, panel or evaluation protocol")
    ref.check(old["stream"] == cfg.previous_stream and old["stream_sha"] == cfg.previous_sha
              == status["data_sha"] and old["scored"] == cfg.previous_scored
              and old["training"]["steps"] == cfg.previous_steps == status["trained_steps"] == 3000,
              "wrong original mixed continuation")
    ref.check(jobs["train"] == cfg.history.training and info["trained_run"]["keys"] == list(ARMS)
              and info["trained_run"]["sha"] == cfg.history.previous_sha and status["complete"]
              and status["control_replayed"] and status["reference_sha"] == cfg.score_sha,
              "missing sealed 3000-step alignment")
    ref.check(ref.sha(scores) == status["sha"] == index["sources"][str(directory)],
              "changed 3000-step scores")
    code = Path(storage.__file__).parent
    source = {"quality.py": info["measurement"]["quality.py"],
              **{k: info["source"][k] for k in ("model.py", "encoder.py")}}
    for name, digest in source.items():
        ref.check(ref.sha(code / name) == digest, f"original evaluator changed: {name}")
    copied = out / "baseline_3000.npz"
    with scores.open("rb") as src, copied.open("xb") as dest:
        shutil.copyfileobj(src, dest)
    ref.check(ref.sha(copied) == status["sha"], "baseline archive copy mismatch")
    proof = dict(protocol_sha=_digest(protocol), source=source, baseline_config_sha=ref.sha(config),
                 baseline_checkpoint_sha=cfg.history.previous_sha, baseline_scores_sha=status["sha"],
                 baseline_stream_sha=cfg.previous_sha, continuation_stream_sha=cfg.stream_sha,
                 continuation_settings_sha=_digest(current), eval_draw_seed=old["policy"]["eval_draw_seed"],
                 bootstrap_seed=old["validation"]["bootstrap_seed"], draws=old["validation"]["draws"])
    # The original evaluator checks its original stream SHA and scored-token
    # count against the All-active archive. Do not rewrite the new run config.
    return OmegaConf.create(old), status, proof


def _original_routers(cfg, models, ref):
    path = Path(cfg.history.root) / cfg.history.training / "final.pt"
    ref.check(ref.sha(path) == cfg.history.previous_sha == ref.read(path.with_suffix(".digest.json"))["sha"],
              "3000-step weights changed")
    snap = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    ref.check(snap["step"] == cfg.previous_steps and set(snap["models"]) == set(ARMS),
              "wrong checkpoint step or arms")
    routers = {}
    for key, model in models.items():
        weights = snap["models"][key]
        torch.testing.assert_close(model.base_logit.cpu(), weights["base_logit"], atol=0, rtol=0)
        layers = {}
        for name in ("embed", "encoder"):
            module = deepcopy(getattr(model, name))
            prefix = name + "."
            module.load_state_dict({k[len(prefix):]: v for k, v in weights.items()
                                    if k.startswith(prefix)}, strict=True)
            layers[name] = module.eval()
        routers[key] = SimpleNamespace(**layers, base_logit=model.base_logit,
                                       variant=model.variant, design=model.design)
    return routers


def _interaction(cfg, old, new):
    """Bootstrap paired changes within each window or document before pooling."""
    v = cfg.validation

    def web_gap(a):
        return (a["web_token_hnet"].astype(float) - a["web_contextual"]).mean((1, 2))

    result = dict(web_loss_saved=storage._paired(v, [web_gap(old) - web_gap(new)]))
    for world, index in (("clean", 0), ("edited", 1)):
        for suffix, key, sign in (("_ok", "accuracy_gain", 1), ("", "loss_saved", -1)):
            changes = {}
            for fam in cfg.families:
                def gap(a):
                    left, right = (a[f"{fam}_{arm}{suffix}"][:, index].astype(float) for arm in ARMS)
                    return sign * (right - left).mean(1)
                changes[fam] = gap(new) - gap(old)
            metric = world + "_" + key
            result[metric] = storage._paired(v, list(changes.values()))
            for offset in (2, 6):
                part = [d[new[fam + "_q"] % 8 == offset] for fam, d in changes.items()]
                result[f"{metric}_{offset}"] = storage._paired(v, part)
    result["edited_margin_10_points"] = [v - cfg.history.primary_margin
                                          for v in result["edited_accuracy_gain"]]
    return result


def _counts(values):
    selections = np.asarray(values).ravel()
    storage._require(len(selections) > 0 and np.all((2 <= selections) & (selections <= 6)),
                     "invalid split observation")
    bins = np.bincount(selections, minlength=7)[2:7]
    return dict(counts={str(i): int(z) for i, z in enumerate(bins, 2)}, n=int(len(selections)),
                four_rate=float(bins[2] / len(selections)),
                away_rate=float((len(selections) - bins[2]) / len(selections)))


def _route(cfg, model, ids, draws, cut):
    from lab.tul_stores.model import split_points

    def choices(x, u):
        logits = model.encoder(model.embed(x))[1]
        return split_points(model, logits, u)[0]

    rows = []
    for i in range(0, len(ids), cfg.validation.eval_batch):
        part = slice(i, i + cfg.validation.eval_batch)
        x, u = ids[part], draws[part]
        selected = choices(x, u)
        if i == 0:
            # A decision after j committed tokens may affect prediction j.
            # Hide not-yet-observable boundaries before comparing either trace.
            limit = cut[part, None]
            tokens = torch.arange(x.size(1), device=x.device)
            other = torch.where(tokens >= limit, (x + 87) % model.embed.num_embeddings, x)
            changed = choices(other, u)
            starts = torch.arange(0, x.size(1), 8, device=x.device)
            visible = lambda s: torch.where(starts + s <= limit, s, 0)
            storage._require(torch.equal(visible(selected), visible(changed)), "noncausal split")
        rows.append(selected)
    result = torch.cat(rows).cpu().numpy().astype(np.int8)
    storage._require((result[:, 0] == 4).all() and
                     (model.variant.routing != "fixed" or (result == 4).all()), "fixed schedule changed")
    return result


def _capture(cfg, ref, panels, web, draws, models, stage, raw):
    v = cfg.validation
    web_u = torch.as_tensor(draws["web_draws"], device=web.device)
    doc_u = torch.as_tensor(draws["document_draws"], device=web.device).repeat_interleave(4, dim=0)
    web_cut = v.prefix + torch.arange(len(web), device=web.device) % 8
    result = {}
    for key, model in models.items():
        prefix = f"{stage}_{key}_"
        split = _route(cfg, model, web, web_u, web_cut)[:, v.prefix // 8:]
        raw[prefix + "web"] = split
        web_stats = _counts(split)
        web_stats["four_interval"] = storage._paired(v, [(split == 4).mean(1)])
        web_stats["at_least_threshold"] = web_stats["four_rate"] >= cfg.history.split_threshold
        arm = result[key] = {"web": web_stats}
        domains = {"clean": [], "edited": []}
        for fam in cfg.families:
            ids, q, target = ref.depth.cases(panels[fam + "_head_first_16"])
            np.testing.assert_array_equal(q, np.repeat(draws[fam + "_q"], 4))
            x, cut = (torch.as_tensor(a, device=web.device, dtype=torch.long) for a in (ids, q))
            selected = _route(cfg, model, x, doc_u, cut)
            spans = 8 * np.arange(selected.shape[1])
            # Count only fully decidable spans. Conditioning inclusion on an
            # early close would inflate the frequency of two-token splits.
            complete = (spans > 0) & (spans + 6 <= q[:, None])
            closed = np.where(complete, selected, 0).reshape(*target.shape, -1)
            raw[prefix + fam] = closed
            # Also report whether the current close precedes the answer.
            # At offset two the rest of this span is still unobserved.
            current = selected[np.arange(len(q)), q // 8]
            used = (current <= q % 8).reshape(target.shape)
            raw[prefix + fam + "_available"] = used
            idx = (q - 6) // 8
            storage._require(np.all(idx > 0), "missing completed decision")
            last = selected[np.arange(len(q)), idx].reshape(target.shape)
            for j, world in enumerate(domains):
                domains[world].append((closed[:, j], last[:, j], used[:, j], draws[fam + "_q"] % 8))
        for world, observations in domains.items():
            valid, last, used, phase = (np.concatenate(arrays) for arrays in zip(*observations))
            stats = arm[world] = _counts(valid[valid > 0])
            for offset in (2, 6):
                select = phase == offset
                stats[f"last_complete_{offset}"] = _counts(last[select])
                stats[f"answer_span_closed_{offset}"] = float(used[select].mean())
    return result


@torch.no_grad()
def evaluate(cfg, models, out, wb):
    """Evaluate a matched pair. The caller identifies the cumulative checkpoint."""
    import score_active as ref

    out = Path(out)
    ref.check(set(models) == set(ARMS) and all(not m.training for m in models.values()),
              "need both grouping arms in eval mode")
    old_cfg, status, proof = _baseline(cfg, out, ref)
    for key, model in models.items():
        ref.check(model.variant == old_cfg.variants[key] and model.design == old_cfg.design,
                  f"configuration drift for {key}")
    report = storage.evaluate(old_cfg, models, out, wb)
    ref.check(report["hashes"] == status["hashes"] and
              ref.sha(out / "scores.npz") == report["sha"], "score or fixture drift")
    with np.load(out / "baseline_3000.npz", allow_pickle=False) as prior, \
            np.load(out / "scores.npz", allow_pickle=False) as fresh:
        old, new = dict(prior), dict(fresh)
    ref.check(set(old) == set(new), "changed evaluation arrays")
    aligned = {k for k in old if k.endswith(("_q", "_draws")) or "all_active" in k}
    for key in aligned:
        np.testing.assert_array_equal(old[key], new[key], err_msg=f"misaligned {key}")
    proof["alignment"] = {k: hashlib.sha256(new[k].tobytes()).hexdigest() for k in sorted(aligned)}
    baseline_arms = {key: storage._arm(cfg, old, key) for key in (*ARMS, "all_active")}
    ref.check(baseline_arms == status["arms"], "baseline aggregate mismatch")
    report["contrasts"]["token_hnet_vs_contextual"] = storage.contrast(cfg, new, "token_hnet", "contextual")
    report["interaction"] = _interaction(cfg, old, new)
    panels, hashes = ref.depth.fixtures(cfg)
    ref.check(hashes == status["hashes"], "changed split fixtures")
    web = ref.depth.panel(cfg)
    raw = {}
    prior_models = _original_routers(cfg, models, ref)
    with torch.autocast(web.device.type, dtype=torch.bfloat16):
        original = _capture(cfg, ref, panels, web, old, prior_models, "baseline", raw)
        current = _capture(cfg, ref, panels, web, new, models, "current", raw)
    path = out / "splits.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **raw)
    report.update(proof=proof, splits=current, splits_sha=ref.sha(path),
                  baseline=dict(sha=status["sha"], arms=baseline_arms, splits=original,
                                contrast=storage.contrast(cfg, old, "token_hnet", "contextual")))
    change = (raw["current_token_hnet_web"] == 4).mean(1) - (raw["baseline_token_hnet_web"] == 4).mean(1)
    report["interaction"]["web_four_rate_change"] = storage._paired(cfg.validation, [change])
    wb.log({"grouping/" + key: value[0] for key, value in report["interaction"].items()} |
           {"grouping/" + world + "_four_rate": current["token_hnet"][world]["four_rate"]
            for world in ("web", "clean", "edited")})
    return report
