"""Causal full-vocabulary evaluation for the two-stage TUL study.

The caller owns training, W&B and summary.json. Each milestone owns one
scores.npz. All arms use the same targets, query order and controller draws.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

import score_active as ref
from lab.tul_deferred import flat
from lab.tul_stores import quality as prior

BUCKETS = ("repeated_pair", "other_seen", "first")
ORDER = ("twice_learned", "learned_revision", "learned_group", "fixed_pair", "flat14", "all_active")


def buckets(web, prefix):
    """Classify targets against the growing prefix, including overlapping pairs."""
    marks = np.empty((len(web), web.shape[1] - prefix), dtype=np.uint8)
    for row, sequence in enumerate(web.tolist()):
        tokens = set(sequence[:prefix])
        pairs = set(zip(sequence[:prefix - 1], sequence[1:prefix]))
        for j in range(prefix, len(sequence)):
            word = sequence[j]
            pair = (sequence[j - 1], word)
            marks[row, j - prefix] = 0 if pair in pairs else 1 if word in tokens else 2
            tokens.add(word)
            pairs.add(pair)
    return marks


def _panels(cfg):
    v = cfg.validation
    ref.check((cfg.windows, v.prefix, v.targets, cfg.documents, v.draws) ==
              (512, 768, 128, 256, 10000) and list(cfg.families) == ["chain", "alias"],
              "unexpected stage quality protocol")
    root = Path(cfg.stream)
    record = ref.read(root / "summary.json")
    ref.check(record["complete"] and record["data_sha"] == cfg.stream_sha, "mixed data mismatch")
    files = ["web.npy", "pairs.npy", "eval.json"] + [f"{f}_head_first_16.npz" for f in cfg.families]
    hashes = {name: ref.sha(root / name) for name in files}
    for name, digest in hashes.items():
        ref.check(record["files"][name] == digest, f"held-out panel changed: {name}")
    web = np.load(root / "web.npy", allow_pickle=False)
    pairs = np.load(root / "pairs.npy", allow_pickle=False)
    ref.check(web.shape == (cfg.windows, v.prefix + v.targets) and web.dtype == np.uint16
              and web.max() < cfg.flat.vocab_size, "invalid web panel")
    ref.check(pairs.shape == (cfg.windows // 2, 2) and pairs.dtype == np.int64
              and np.array_equal(np.sort(pairs.ravel()), np.arange(cfg.windows)),
              "donors must partition windows into pairs")
    arrays = {"pairs": pairs, "web_bucket": buckets(web, v.prefix)}
    panels = {}
    for fam in cfg.families:
        with np.load(root / f"{fam}_head_first_16.npz", allow_pickle=False) as source:
            panels[fam] = dict(source)
        ids, positions, gold = ref.depth.cases(panels[fam])
        q = arrays[fam + "_q"] = positions[::4]
        np.testing.assert_array_equal(np.repeat(q, 4), positions)
        np.testing.assert_array_equal(ids[np.arange(len(ids)), positions], gold.ravel())
        ref.check(np.count_nonzero(q % 8 == 2) == cfg.documents // 2 and
                  ids.min() >= 0 and ids.max() < cfg.flat.vocab_size and
                  gold.shape == (cfg.documents, 2, 2), f"invalid {fam} question panel")
    return torch.as_tensor(web, device=cfg.device, dtype=torch.long), panels, arrays, hashes


def _anchor(cfg):
    root = Path(cfg.control)
    path = root / "final.pt"
    status = ref.read(root / "summary.json")
    ref.check(ref.sha(path) == cfg.control_sha == status["sha"] and
              status["steps"] == 3000 and status["mode"] == "refresh",
              "invalid All-active reference")
    snap = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    ref.check(snap["step"] == status["steps"] and snap["data_sha"] == status["data_sha"]
              and snap["files"]["train_active.py"] == ref.sha(ref.HERE / "train_active.py")
              and snap["settings"]["parent_sha"] == cfg.parent_sha, "All-active provenance mismatch")
    with torch.random.fork_rng(devices=[]):
        anchor, _ = ref.parent(cfg, "cpu")
        anchor.load_state_dict(snap["model"], strict=True)
    return anchor.eval().to(cfg.device)


def _reference(cfg, name, model, web, panels, arrays):
    if name == "flat14":
        ref.check(model.config.vocab_size == cfg.flat.vocab_size and model.config.n_layer == 14,
                  "wrong Flat14 head")
        arrays["web_flat14"] = flat._web(cfg, model, web)
        for fam, data in panels.items():
            arrays[fam + "_flat14"], arrays[fam + "_flat14_ok"] = flat._questions(cfg, model, data)
    else:
        ref.check(name == "all_active" and model.cfg.vocab_size == cfg.flat.vocab_size,
                  "wrong All-active head")
        arrays["web_all_active"] = prior._web(cfg, ref, ref.refreshed, name, model, web,
                                             web.new_empty(len(web), 0))
        for fam, data in panels.items():
            answers = ref.bindings(model, data, cfg)
            arrays[fam + "_all_active"] = answers["refresh"]
            arrays[fam + "_all_active_ok"] = answers["refresh_ok"]


def _stats(cfg, arrays, name):
    arm = prior._arm(cfg, arrays, name)
    loss = arrays["web_" + name].astype(float).reshape(arrays["web_bucket"].shape)
    parts = arm["buckets"] = {}
    for i, label in enumerate(BUCKETS):
        part = loss[arrays["web_bucket"] == i]
        ref.check(part.size > 0, f"missing {label} targets")
        parts[label] = dict(targets=int(part.size), frequency=part.size / loss.size,
                            loss=float(part.mean()), contribution=float(part.sum() / loss.size))
    np.testing.assert_allclose(sum(b["contribution"] for b in parts.values()), arm["web"], atol=1e-12)
    return arm


def compare(cfg, arrays, candidate, baseline):
    """Positive for improved accuracy or saved loss. Resample documents, never heads."""
    result = prior.contrast(cfg, arrays, candidate, baseline)
    for suffix, metric, sign in (("_ok", "accuracy_gain", 1), ("", "loss_saved", -1)):
        changes = {}
        for fam in cfg.families:
            a, b = (arrays[f"{fam}_{arm}{suffix}"][:, 0].astype(float) for arm in (candidate, baseline))
            changes[fam] = sign * (a - b).mean(1)
        result["clean_" + metric] = prior._paired(cfg.validation, list(changes.values()))
        for offset in (2, 6):
            part = [d[arrays[fam + "_q"] % 8 == offset] for fam, d in changes.items()]
            result[f"clean_{metric}_{offset}"] = prior._paired(cfg.validation, part)
    diff = arrays["web_" + baseline].astype(float) - arrays["web_" + candidate]
    groups = arrays["web_bucket"].reshape(diff.shape)
    contributions = {label: prior._paired(cfg.validation, [(diff * (groups == i)).mean((1, 2))])
                     for i, label in enumerate(BUCKETS)}
    np.testing.assert_allclose(sum(v[0] for v in contributions.values()), result["web_loss_saved"][0],
                               atol=1e-12)
    result["bucket_web_loss_saved"] = contributions
    return result


@torch.no_grad()
def evaluate(cfg, models, out, wb, *, step):
    """Pass the cumulative step. The initial Flat14 measurement includes All-active."""
    ref.check(bool(models) and set(models) <= set(ORDER[:-1]) and
              all(not m.training for m in models.values()), "invalid quality models or mode")
    ref.check(step in cfg.eval_steps, "unknown quality milestone")
    path = Path(out) / "scores.npz"
    ref.check(not path.exists(), "refusing to overwrite prior scores")
    web, panels, arrays, hashes = _panels(cfg)
    arms, checks, routes = {}, {}, {}
    names = [k for k in ORDER if k in models]
    if "flat14" in models and step == 0:
        names.append("all_active")
        checks["flat14"] = flat.parity(cfg, models["flat14"], web)
    for name in names:
        print("Scoring", step, name, flush=True)
        model = _anchor(cfg) if name == "all_active" else models[name]
        with torch.autocast(web.device.type, dtype=torch.bfloat16):
            if name in ("flat14", "all_active"):
                _reference(cfg, name, model, web, panels, arrays)
            else:
                routes[name] = _stage(cfg, name, model, web, panels, arrays)
        arms[name] = _stats(cfg, arrays, name)
        print("Scored", name, arms[name]["web"], arms[name]["edited_accuracy"], flush=True)
    contrasts = {f"{a}_vs_{b}": compare(cfg, arrays, a, b) for a, b in combinations(names, 2)}
    for a, b in combinations(routes, 2):
        rates = {}
        for domain in ("web", *cfg.families):
            left, right = (routes[k][domain] for k in (a, b))
            ratio = left["full"]["rate"] / right["full"]["rate"]
            rates[domain] = dict(full_work_ratio=ratio, within_five_percent=0.95 <= ratio <= 1.05)
        contrasts[f"{a}_vs_{b}"]["work"] = rates
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    wb.log({"quality/step": step} | {
        f"quality/{key}/{metric}": arm[metric] for key, arm in arms.items()
        for metric in ("web", "clean_accuracy", "edited_accuracy", "edited_loss")
    })
    return dict(arms=arms, contrasts=contrasts, hashes=hashes, sha=ref.sha(path), routes=routes,
                parity=checks, control_sha=cfg.control_sha if "all_active" in arms else None,
                eval_draw_seed=cfg.policy.eval_draw_seed, bootstrap_seed=cfg.validation.bootstrap_seed,
                draws=cfg.validation.draws, quality_step=step, stream_sha=cfg.stream_sha,
                stream_summary_sha=ref.sha(Path(cfg.stream) / "summary.json"))


def _projection_drift(model, a, b):
    changed = (a != b).any(-1)
    result = dict(changed_states=int(changed.sum()), greedy_changes=0, max_error=0.0)
    weight = model.embed.weight[:model.cfg.vocab_size]
    for left, right in zip(a[changed].split(256), b[changed].split(256), strict=True):
        if not len(left):
            continue
        x, y = (left @ weight.T).float(), (right @ weight.T).float()
        delta = float((x - y).abs().max())
        ref.check(np.isfinite(delta), "nonfinite causal audit")
        result["max_error"] = max(result["max_error"], delta)
        result["greedy_changes"] += int((x.argmax(-1) != y.argmax(-1)).sum())
    return result


def _run(cfg, name, model, ids, draws, arrays, family, q=None, override=None):
    """Score one domain. A question includes its answer, then no observations."""
    from lab.tul_stages.model import hidden

    key = f"{family}_{name}"
    v = cfg.validation
    device = ids.device
    t = torch.arange(ids.size(1), device=device)[None]
    lengths = q + 1 if q is not None else ids.new_full((len(ids),), ids.size(1))
    local, full, losses, hits = [], [], [], []
    work = {}
    audit = {}
    for i in range(0, len(ids), v.eval_batch):
        part = slice(i, i + v.eval_batch)
        x, u = ids[part], draws[part]
        keep = t[:, 8:] < lengths[part, None]
        forced = override[part] if override is not None else None

        def run(tokens):
            h, plan = hidden(model, tokens, u, keep=keep, local_override=forced, return_plan=True)
            if h.ndim == 4:
                h = h.flatten(1, 2)
            ref.check(h.ndim == 3 and h.shape[:2] == keep.shape, "wrong TUL alignment")
            return h, plan

        h, plan = run(x)
        local.append(plan.local)
        full.append(plan.full)
        for k, value in plan.stats.items():
            if k.startswith(("padded_", "open_")) or k in ("n_tokens", "n_full", "n_local", "n_correction"):
                work[k] = value + work.get(k, 0)
        if i == 0 and forced is None:
            cut = q[part, None] if q is not None else v.prefix + torch.arange(len(x), device=device)[:, None]
            future = torch.where(t >= cut, (x + 87) % cfg.flat.vocab_size, x)
            alternate, other = run(future)
            visible = t[:, 8:] <= cut
            for a, b in ((plan.local, other.local), (plan.full, other.full)):
                ref.check(torch.equal(a[t < cut], b[t < cut]), f"{key}: noncausal closes")
            audit["bf16"] = _projection_drift(model, h[visible], alternate[visible])
            if audit["bf16"]["changed_states"]:
                # A different last span may change the padded matrix shape.
                # Reject any action drift. Check residual rounding in fp32.
                with torch.autocast(device.type, enabled=False):
                    a, before = run(x)
                    b, after = run(future)
                    for first, last in ((before.local, after.local), (before.full, after.full)):
                        ref.check(torch.equal(first[t < cut], last[t < cut]), f"{key}: noncausal fp32 closes")
                    drift = audit["fp32"] = _projection_drift(model, a[visible], b[visible])
                    ref.check(drift["max_error"] < cfg.tol and drift["greedy_changes"] == 0,
                              f"{key}: noncausal predictions {audit}")
        if q is None:
            states, gold = h[:, v.prefix - 8:], x[:, v.prefix:]
        else:
            row, pos = torch.arange(len(x), device=device), q[part]
            states, gold = h[row, pos - 8], x[row, pos]
        loss, greedy = ref.scores(model, states, gold)
        losses.append(loss)
        hits.append(greedy == gold)

    shape = (cfg.windows, v.targets // 8, 8) if q is None else (cfg.documents, 2, 2)
    arrays[key] = torch.cat(losses).cpu().numpy().reshape(shape)
    arrays[key + "_ok"] = torch.cat(hits).cpu().numpy().reshape(shape)
    ref.check(np.isfinite(arrays[key]).all(), f"{key}: invalid loss")
    local, full = torch.cat(local), torch.cat(full)
    ref.check(local.dtype == full.dtype == torch.bool and local.shape == full.shape == ids.shape
              and not ((full & ~local) | (local & (t >= lengths[:, None]))).any().item(),
              f"{key}: invalid close or padding")
    ref.check(torch.equal(local[:, :8], (t[:, :8] % 2 == 1).expand(len(ids), -1)) and
              torch.equal(full[:, :8], (t[:, :8] % 4 == 3).expand(len(ids), -1)),
              f"{key}: bootstrap changed")
    if override is not None:
        ref.check(torch.equal(local, override), f"{key}: exchange ignored")
    count = int(lengths.sum())
    stats = dict(tokens=count, decisions_after_seed=count - 8 * len(ids),
                 work={k: int(z) for k, z in work.items()})
    if audit:
        stats["suffix_check"] = audit
    ref.check(stats["work"]["n_tokens"] == count, f"{key}: mask length drift")
    for kind, mask in (("local", local), ("full", full)):
        arrays[key + "_" + kind] = mask.cpu().numpy()
        total = int(mask.sum())
        ref.check(stats["work"]["n_" + kind] == total, f"{key}: count drift")
        stats[kind] = dict(count=total, rate=total / count,
                           rate_after_seed=int(mask[:, 8:].sum()) / stats["decisions_after_seed"],
                           open_rows=int((~mask.gather(1, lengths[:, None] - 1)).sum()))
    return stats


def _stage(cfg, name, model, web, panels, arrays):
    ref.check(model.cfg.vocab_size == cfg.flat.vocab_size, "TUL vocabulary mismatch")
    rng = torch.Generator(device=web.device).manual_seed(cfg.policy.eval_draw_seed)

    def uniforms(key, rows, length):
        u = torch.rand((rows, length, 2), device=web.device, generator=rng)
        if key in arrays:
            np.testing.assert_array_equal(arrays[key], u.cpu().numpy())
        else:
            arrays[key] = u.cpu().numpy()
        return u

    u = uniforms("web_draws", *web.shape)
    stats = {"web": _run(cfg, name, model, web, u, arrays, "web")}
    if name == "twice_learned":
        pairs = arrays["pairs"]
        donor = np.empty(len(web), dtype=np.int64)
        donor[pairs] = pairs[:, ::-1]
        swapped = torch.as_tensor(arrays["web_" + name + "_local"][donor], device=web.device)
        stats["exchange"] = _run(cfg, name + "_exchange", model, web, u, arrays, "web", override=swapped)
        key = "web_" + name
        delta = (arrays[key + "_exchange"].astype(float) - arrays[key]).mean((1, 2))
        effect = prior._paired(cfg.validation, [delta[pairs].mean(1)])
        ratio = stats["exchange"]["full"]["count"] / stats["web"]["full"]["count"]
        stats["exchange"].update(web_loss_added=effect, full_work_ratio=ratio,
                                 within_five_percent=0.95 <= ratio <= 1.05)
    for fam, panel in panels.items():
        ids, q, _ = ref.depth.cases(panel)
        draws = uniforms(fam + "_draws", cfg.documents, ids.shape[1]).repeat_interleave(4, dim=0)
        stats[fam] = _run(cfg, name, model, torch.as_tensor(ids, device=web.device), draws, arrays,
                          fam, q=torch.as_tensor(q, device=web.device, dtype=torch.long))
    return stats
