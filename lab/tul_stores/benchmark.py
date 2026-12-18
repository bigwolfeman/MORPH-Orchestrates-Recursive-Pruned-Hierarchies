"""Compare packed logits and time the actual conditional generators.

The training entry point installs the pinned Parcae result directories
on sys.path before importing this module. Run one complete timing panel
per output directory. Call summarize(cfg, rows, host_log) again once the
supervisor's log covers the last request and its pause margin.
"""
from pathlib import Path
import time

import numpy as np
import torch

CONTROL = "all_active"


def _decoder(name, model, v):
    import score_active as reference
    from lab.tul_stores.cache import StoreGenerator

    if name == CONTROL:
        return reference.Generator(model, 1, v.prefix, v.targets, "refresh")
    return StoreGenerator(model, 1, v.prefix, v.targets)


def _draws(cfg, x, index):
    rng = torch.Generator(device=x.device).manual_seed(cfg.policy.eval_draw_seed + index)
    return torch.rand(1, x.shape[1] // 8, 5, generator=rng, device=x.device)


def _packed(name, model, ids, draws, prefix):
    import score_active as reference
    from lab.tul_stores.model import hidden, record_ends, split_points

    if name == CONTROL:
        h = reference.refreshed(model, ids, prefix // 8 - 1)
        return h.flatten(1, 2), list(range(4, ids.size(1), 4))
    logits = model.encoder(model.embed(ids))[1]
    splits = split_points(model, logits, draws)[0]
    ends = record_ends(model, splits)[0].tolist()
    h = hidden(model, ids, draws)
    return h[:, prefix // 8 - 1:].flatten(1, 2), ends


def _events(name, dec, total):
    import score_active as reference

    if name == CONTROL:
        reference.check(dec.bb.length == total // 4 - 1, "all-active length mismatch")
        return list(range(4, total, 4))
    ends = list(dec.ends)
    reference.check(len(ends) == dec.bb.length == total // dec.stride - 1 and
                    0 < ends[0] and ends[-1] < total and
                    all(a < b for a, b in zip(ends, ends[1:])), "invalid record order " + name)
    return ends


def _parity(cfg, name, model, ids):
    import score_active as reference

    v = cfg.validation
    p = v.prefix
    draws = _draws(cfg, ids, 0)
    report = {}
    for precision in ("fp32", "bf16"):
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            dec = _decoder(name, model, v)
            h, ends = _packed(name, model, ids, draws, p)
            logits = (h @ model.embed.weight[:model.cfg.vocab_size].T).float()
            kwargs = {} if name == CONTROL else {"draws": draws}
            tokens, cached, _ = dec.generate(ids[:, :p], forced=ids[:, p:], record=True, **kwargs)
            actual = _events(name, dec, ids.size(1))
            reference.check(torch.equal(tokens, ids[:, p:]) and logits.shape == cached.shape and
                            torch.isfinite(logits).all() and torch.isfinite(cached).all(),
                            "invalid forced path " + name)
            result = report[precision] = {
                "max_error": float((cached.float() - logits).abs().max()),
                "greedy_changes": int((cached.argmax(-1) != logits.argmax(-1)).sum()),
                "differing_actions": len(set(ends).symmetric_difference(actual)),
                "tokens": v.targets,
                "records": len(actual),
            }
            if precision == "fp32":
                reference.check(result["max_error"] < min(0.001, cfg.tol) and
                                result["greedy_changes"] == 0 and actual == ends,
                                f"packed/cache mismatch {name} {result}")
                cuts = sorted({0, 4, 27, v.targets // 2, v.targets - 7})
                for offset in cuts:
                    t = p + offset
                    altered = ids.clone()
                    altered[:, t:] = (altered[:, t:] + 87) % model.cfg.vocab_size
                    other, other_ends = _packed(name, model, altered, draws, p)
                    reference.check(torch.equal(h[:, :offset + 1], other[:, :offset + 1]) and
                                    [i for i in ends if i <= t] == [i for i in other_ends if i <= t],
                                    f"future affected {name} at {offset}")
                result["future_suffix_checks"] = cuts
    return report


def _requests(cfg, models, x):
    import score_active as reference

    v = cfg.validation
    decoders = {k: _decoder(k, m, v) for k, m in models.items()}
    keys = list(decoders)
    rows, traces = [], {}
    for rep in range(-1, cfg.repeats):
        for i in range(1 if rep < 0 else v.samples):
            prefix = x[i:i + 1, :v.prefix]
            for j in range(len(keys)):
                name = keys[(rep + i + j) % len(keys)]
                dec = decoders[name]
                sampler = torch.Generator(device=x.device).manual_seed(v.sample_seed + i)
                stamps = {}

                def mark(tag):
                    torch.cuda.synchronize(x.device)
                    stamps[tag] = time.perf_counter()

                mark("start")
                wall = time.time()
                # Include policy draws, routing and full-vocabulary sampling.
                kwargs = {} if name == CONTROL else {"draws": _draws(cfg, x, i)}
                sampled = dec.generate(prefix, rng=sampler, mark=mark, **kwargs)
                mark("end")
                ends = _events(name, dec, x.size(1))
                tokens = sampled[0].tolist()
                reference.check(len(tokens) == v.targets and
                                stamps["start"] < stamps["prefill"] < stamps["first"] < stamps["end"],
                                "invalid timed request " + name)
                trace = traces.setdefault((name, i), (tokens, ends))
                reference.check(trace == (tokens, ends), "repeat changed sampled path " + name)
                if rep >= 0:
                    rows.append(dict(
                        name=name, rep=rep, row=i, stamp=wall, tokens=tokens, ends=ends,
                        records=len(ends), incremental_records=sum(z > v.prefix for z in ends),
                        cyclic_updates=len(ends) * cfg.policy.cyclic_passes, cache=int(dec.cache_bytes()),
                        first=1000 * (stamps["first"] - stamps["start"]),
                        ms=1000 * (stamps["end"] - stamps["start"]),
                        decode=1000 * (stamps["end"] - stamps["prefill"]),
                    ))
        print("timed", rep, flush=True)
    return rows


def summarize(cfg, rows, host_log=None):
    """Prompt medians and paired intervals. A pause excludes the entire matched set."""
    v = cfg.validation
    keys = sorted({r["name"] for r in rows})
    table = {(r["row"], r["rep"], r["name"]): r for r in rows}
    sets = [(i, j) for i in range(v.samples) for j in range(cfg.repeats)]
    expected = {(i, j, k) for i, j in sets for k in keys}
    if CONTROL not in keys or len(table) != len(rows) or table.keys() != expected:
        raise ValueError("incomplete timing panel")
    report = dict(requests=len(rows), total_sets=len(sets), filtered=host_log is not None)
    if host_log is not None:
        log = [line.split() for line in Path(host_log).read_text().splitlines()]
        pauses = [float(parts[0]) for parts in log if parts[3] != "active"]
        if (not log or float(log[0][0]) > min(t["stamp"] for t in rows) or
                float(log[-1][0]) + 1 < max(t["stamp"] + t["ms"] / 1000 for t in rows)):
            raise ValueError("host timeline does not cover requests")

        def clean(row):
            return not any(row["stamp"] - 1 < pause < row["stamp"] + row["ms"] / 1000 + 1
                           for pause in pauses)

        sets = [(i, j) for i, j in sets if all(clean(table[i, j, k]) for k in keys)]
    prompts = sorted({i for i, _ in sets})
    report.update(kept_sets=len(sets), prompts=prompts)
    if not prompts:
        report["status"] = "no complete clean timing sets"
        return report
    draws = np.random.default_rng(v.bootstrap_seed).integers(
        len(prompts), size=(v.draws, len(prompts)))
    for metric in ("ms", "first", "decode", "cache", "records", "incremental_records", "cyclic_updates"):
        medians = {k: np.array([np.median([table[i, j, k][metric] for row, j in sets if row == i])
                               for i in prompts]) for k in keys}
        result = report[metric] = dict(
            mean={k: float(m.mean()) for k, m in medians.items()},
            median={k: float(np.median(m)) for k, m in medians.items()})
        for key in keys:
            if key == CONTROL:
                continue
            diff = medians[CONTROL] - medians[key]
            result[CONTROL + "-" + key] = [
                float(diff.mean()), *np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist()]
    report["post_prefill_tokens_per_s"] = {
        k: 1000 * v.targets / val for k, val in report["decode"]["median"].items()}
    return report


@torch.no_grad()
def benchmark(cfg, models, out, wb):
    """Write forced parity and raw timing results. No filtered inference here."""
    import score_active as reference

    out = Path(out)
    reference.check(CONTROL in models and len(models) >= 2 and
                    all(not model.training for model in models.values()), "missing eval models")
    x = reference.depth.panel(cfg)
    reference.check(x.is_cuda and len(x) >= cfg.validation.samples, "expected CUDA web panel")
    checks = {name: _parity(cfg, name, model, x[:1]) for name, model in models.items()}
    reference.save(out / "checks.json", checks)
    print("cache checks", checks, flush=True)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        rows = _requests(cfg, models, x)
    reference.save(out / "timings.json", rows)
    raw = summarize(cfg, rows)
    wb.log({f"unfiltered_decode_ms/{k}": v for k, v in raw["decode"]["mean"].items()})
    return raw
