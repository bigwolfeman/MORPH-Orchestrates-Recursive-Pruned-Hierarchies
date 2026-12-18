"""Equal-work cached generation for delayed and conditional midpoint publication.

Run benchmark(cfg, models, out, wb) on the same three trained models as
the quality panel. After the guard exits, call summarize(cfg, rows, host_log)
on timings.json to remove complete five-path sets near host pauses.
"""
from pathlib import Path
import time

import numpy as np
import torch


CONTROL = "all_active"
POLICIES = ("delayed", "triggered")
PAIRS = tuple((key + "_serial", key + "_paired") for key in POLICIES)
PATHS = (CONTROL, *[name for pair in PAIRS for name in pair])


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _decoders(models, v):
    import score_active as ref
    from lab.tul_deferred.model import DeferredGenerator

    decoders = {CONTROL: ref.Generator(models[CONTROL], 1, v.prefix, v.targets, "refresh")}
    for key, pair in zip(POLICIES, PAIRS):
        for name, paired in zip(pair, (False, True)):
            decoders[name] = DeferredGenerator(models[key], 1, v.prefix, v.targets, wavefront=paired)
    return decoders


def _work(name, dec, v):
    """Count the trailing midpoint too. It cannot be left as unpaid work."""
    spans = v.targets // 8
    records = (v.prefix + v.targets) // 4 - 1
    incremental = 2 * spans - 1
    bb = dec.bb
    _require(bb.length == bb.capacity == records and bb.passes == 6 and
             bb.detail.length == 4 * records and bb._kv.size(1) == bb.passes + 1,
             "missing or extra public writes in " + name)
    if name == CONTROL:
        # The original reference always calls its six-pass loop once per record.
        mask = [True] * spans
        pairs, calls = 0, incremental * bb.passes
    else:
        mask = [bool(flag) for flag in dec.decisions]
        pairs, calls = int(dec.pairs), int(dec.calls)
        _require(len(mask) == spans, "missing midpoint decisions in " + name)
        _require(not name.startswith("delayed_") or not any(mask), "delayed decoder refreshed")
    # A held midpoint with a following record uses seven calls for twelve
    # position updates. The last midpoint always settles in six calls.
    expected_pairs = mask[:-1].count(False) if name.endswith("_paired") else 0
    solo = incremental - 2 * expected_pairs
    expected_calls = solo * bb.passes + expected_pairs * (bb.passes + 1)
    _require(pairs == expected_pairs and calls == expected_calls,
             f"{name} observed {(pairs, calls)} pairs/calls, expected {(expected_pairs, expected_calls)}")
    return dict(mask=mask, selected=sum(mask), pairs=pairs, calls=calls, solo=solo,
                records=records, incremental_records=incremental,
                cyclic_updates=records * bb.passes, incremental_updates=incremental * bb.passes,
                cache=int(dec.cache_bytes()))


def _packed(key, model, ids, v):
    import score_active as ref
    from lab.tul_deferred.model import packed

    skip = v.prefix // 8 - 1
    if key == CONTROL:
        h = ref.refreshed(model, ids, skip)
        mask = torch.ones(h.shape[:2], dtype=torch.bool, device=ids.device)
    else:
        hidden, decisions = packed(model, ids)
        h, mask = hidden[:, skip:], decisions[:, skip:]
    _require(h.shape[:3] == (1, v.targets // 8, 8) and mask.shape == h.shape[:2]
             and mask.dtype == torch.bool, "bad packed outputs for " + key)
    return h.flatten(1, 2), mask


def _drift(got, expected):
    _require(got.shape == expected.shape, "mismatched tensors")
    error = float((got.float() - expected.float()).abs().max())
    _require(np.isfinite(error), "nonfinite parity error")
    return error


def _differences(logits, mask, ref_logits, ref_mask):
    _require(len(mask) == len(ref_mask), "incomplete action trace")
    return dict(max_error=_drift(logits, ref_logits),
                greedy_changes=int((logits.argmax(-1) != ref_logits.argmax(-1)).sum()),
                differing_actions=sum(x != y for x, y in zip(mask, ref_mask)))


def _cache_error(first, second):
    left, right = first.bb, second.bb
    n = left.detail.length
    return dict(cyclic=_drift(left._kv, right._kv),
                detail=_drift(left.detail.storage[:, :, :n], right.detail.storage[:, :, :n]),
                tail=_drift(left.detail.tail, right.detail.tail))


def _forced(path, dec, ids, v):
    """Trace real loop dispatch widths, independently of the decoder counters."""
    widths = []
    step = dec.bb._step
    prefilled = False

    def trace(x, *args, **kwargs):
        if prefilled:
            widths.append(x.size(0))
        return step(x, *args, **kwargs)

    def mark(tag):
        nonlocal prefilled
        if tag == "prefill":
            prefilled = True

    dec.bb._step = trace
    try:
        words, logits, _ = dec.generate(
            ids[:, :v.prefix], forced=ids[:, v.prefix:], record=True, mark=mark)
    finally:
        del dec.bb._step
    _require(torch.equal(words, ids[:, v.prefix:]), "changed forced tokens in " + path)
    work = _work(path, dec, v)
    expected = []
    for refresh in work["mask"][:-1]:
        if path.endswith("_paired") and not refresh:
            expected.extend((1, 2, 2, 2, 2, 2, 1))
        else:
            expected.extend([1] * 12)
    expected.extend([1] * 6)
    _require(widths == expected and len(widths) == work["calls"] and
             sum(widths) == work["incremental_updates"], "wrong physical dispatch trace " + path)
    work["dispatch_widths"] = widths
    return logits, work


@torch.no_grad()
def parity(cfg, models, ids):
    """Compare both cached schedules against packed and against each other."""
    v, p = cfg.validation, cfg.validation.prefix
    _require(ids.shape == (1, p + v.targets), "expected a single packed request")
    tol = min(0.001, cfg.tol)
    report = {}
    for precision in ("fp32", "bf16"):
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            decoders = _decoders(models, v)
            result = report[precision] = {}
            for key, paths in zip((CONTROL, *POLICIES), ((CONTROL,), *PAIRS)):
                model = models[key]
                h, mask = _packed(key, model, ids, v)
                gold = (h @ model.embed.weight[:model.cfg.vocab_size].T).float()
                decisions = mask[0].tolist()
                if precision == "fp32":
                    cuts = sorted(i for i in {0, 4, 8, v.targets // 2, v.targets - 4}
                                  if 0 <= i < v.targets)
                    for i in cuts:
                        alt = ids.clone()
                        alt[:, p+i:] = (alt[:, p+i:] + 87) % model.cfg.vocab_size
                        alternate, actions = _packed(key, model, alt, v)
                        visible = (i + 4) // 8
                        _require(torch.equal(alternate[:, :i+1], h[:, :i+1]) and
                                 torch.equal(actions[:, :visible], mask[:, :visible]),
                                 f"future exposed by {key} at {i}")
                    result[key + "_causal_offsets"] = cuts
                traces = {}
                for path in paths:
                    dec = decoders[path]
                    logits, work = _forced(path, dec, ids, v)
                    diff = _differences(logits, work["mask"], gold, decisions)
                    traces[path] = logits, work["mask"]
                    result[path] = dict(**diff, **work)
                    if precision == "fp32":
                        _require(diff["max_error"] < tol and not diff["greedy_changes"]
                                 and not diff["differing_actions"], f"{path} vs packed {diff}")
                if key != CONTROL:
                    a, b = paths
                    diff = _differences(*traces[a], *traces[b])
                    caches = _cache_error(decoders[a], decoders[b])
                    result[key + "_serial_vs_paired"] = dict(**diff, cache_errors=caches)
                    if precision == "fp32":
                        _require(max(diff["max_error"], *caches.values()) < tol and
                                 not diff["greedy_changes"] and not diff["differing_actions"],
                                 f"{key} serial vs paired {diff} cache {caches}")
            del decoders
    return report


def _requests(cfg, models, panel):
    v = cfg.validation
    decoders = _decoders(models, v)
    rows, repeats = [], {}
    for rep in range(-1, cfg.repeats):
        for i in range(1 if rep < 0 else v.samples):
            prompt = panel[i:i+1, :v.prefix]
            for j in range(len(PATHS)):
                path = PATHS[(i + rep + j) % len(PATHS)]
                dec = decoders[path]
                rng = torch.Generator(device=panel.device).manual_seed(v.sample_seed + i)
                stamps = {}

                def mark(tag):
                    torch.cuda.synchronize(panel.device)
                    stamps[tag] = time.perf_counter()

                mark("start")
                wall = time.time()
                ids = dec.generate(prompt, rng=rng, mark=mark)
                mark("end")
                work = _work(path, dec, v)
                tokens = ids[0].tolist()
                _require(len(tokens) == v.targets and
                         stamps["start"] < stamps["prefill"] < stamps["first"] < stamps["end"],
                         "incomplete timing marks " + path)
                trace = tokens, work["mask"]
                _require(repeats.setdefault((i, path), trace) == trace,
                         "repeat changed sample or decision in " + path)
                if rep >= 0:
                    rows.append(dict(
                        row=i, rep=rep, name=path, tokens=tokens, stamp=wall, **work,
                        ms=1000 * (stamps["end"] - stamps["start"]),
                        first=1000 * (stamps["first"] - stamps["start"]),
                        decode=1000 * (stamps["end"] - stamps["prefill"]),
                    ))
        print("timed", rep, flush=True)
    return rows


def _branch_report(table, count):
    """Free bf16 sampling can diverge after a small change in logits."""
    report = {}
    for key, (serial, paired) in zip(POLICIES, PAIRS):
        prompts = report[key] = []
        for i in range(count):
            a, b = table[i, 0, serial], table[i, 0, paired]
            words = [j + 1 for j, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y]
            actions = [8 * j + 4 for j, (x, y) in enumerate(zip(a["mask"], b["mask"])) if x != y]
            prompts.append(dict(row=i, token_changes=len(words), action_changes=len(actions),
                                first_token=words[0] if words else None,
                                first_decision_after=actions[0] if actions else None))
    return report


def summarize(cfg, rows, host_log=None):
    """Paired differences in mean prompt medians. Positive time favors the second path."""
    v = cfg.validation
    table = {(r["row"], r["rep"], r["name"]): r for r in rows}
    sets = [(i, j) for i in range(v.samples) for j in range(cfg.repeats)]
    _require(len(table) == len(rows) and table.keys() == {(i, j, k) for i, j in sets for k in PATHS},
             "incomplete five-way timing panel")
    report = dict(requests=len(rows), total_sets=len(sets), filtered=host_log is not None,
                  sampling=_branch_report(table, v.samples))
    if host_log is not None:
        lines = [line.split() for line in Path(host_log).read_text().splitlines()]
        _require(lines and float(lines[0][0]) <= min(r["stamp"] for r in rows) and
                 float(lines[-1][0]) + 1 >= max(r["stamp"] + r["ms"] / 1000 for r in rows),
                 "supervisor timeline does not cover timing panel")
        pauses = [float(z[0]) for z in lines if z[3] != "active"]

        def clean(r):
            return not any(r["stamp"] - 1 < t < r["stamp"] + r["ms"] / 1000 + 1 for t in pauses)

        sets = [(i, j) for i, j in sets if all(clean(table[i, j, k]) for k in PATHS)]
    prompts = sorted({i for i, _ in sets})
    report.update(kept_sets=len(sets), prompts=prompts)
    if not prompts:
        report["status"] = "no complete clean timing sets"
        return report
    draws = np.random.default_rng(v.bootstrap_seed).integers(
        len(prompts), size=(v.draws, len(prompts)))
    comparisons = [(CONTROL, k) for k in PATHS[1:]] + list(PAIRS)
    for metric in ("ms", "first", "decode", "cache", "records", "incremental_records",
                   "cyclic_updates", "incremental_updates", "selected", "calls", "pairs", "solo"):
        med = {k: np.array([np.median([table[i, j, k][metric] for row, j in sets if row == i])
                           for i in prompts]) for k in PATHS}
        result = report[metric] = dict(mean={k: float(m.mean()) for k, m in med.items()},
                                       median={k: float(np.median(m)) for k, m in med.items()})
        if metric == "decode":
            # Signed millisecond margins from the preregistration. Bootstrap
            # the margin itself, rather than subtracting separate estimates.
            for key, anchor, proposed, scale in (
                    ("delayed_10_percent", "delayed_serial", "delayed_paired", 0.90),
                    ("triggered_5_percent", CONTROL, "triggered_paired", 0.95)):
                margin = scale * med[anchor] - med[proposed]
                result[key] = [float(margin.mean()),
                               *np.percentile(margin[draws].mean(1), [2.5, 97.5]).tolist()]
        for first, second in comparisons:
            diff = med[first] - med[second]
            key = first + "-" + second
            deltas = diff[draws].mean(1)
            result[key] = [float(diff.mean()), *np.percentile(deltas, [2.5, 97.5]).tolist()]
            if metric in ("ms", "decode"):
                fraction = deltas / med[first][draws].mean(1)
                result[key + "_fraction"] = [
                    float(diff.mean() / med[first].mean()), *np.percentile(fraction, [2.5, 97.5]).tolist()]
    report["post_prefill_tokens_per_s"] = {
        k: 1000 * v.targets / val for k, val in report["decode"]["median"].items()}
    return report


@torch.no_grad()
def benchmark(cfg, models, out, wb):
    """Time real generation including all terminal publication and policy decisions."""
    import score_active as ref

    _require(set(models) == {CONTROL, *POLICIES} and all(not m.training for m in models.values()),
             "missing trained evaluation models")
    out = Path(out)
    panel = ref.depth.panel(cfg)
    _require(panel.is_cuda and len(panel) >= cfg.validation.samples, "expected CUDA web panel")
    checks = parity(cfg, models, panel[:1])
    ref.save(out / "checks.json", checks)
    print("cache errors", {dt: {name: metrics[name]["max_error"] for name in PATHS}
                           for dt, metrics in checks.items()}, flush=True)
    with torch.autocast(panel.device.type, dtype=torch.bfloat16):
        rows = _requests(cfg, models, panel)
    ref.save(out / "timings.json", rows)
    raw = summarize(cfg, rows)
    wb.log({f"unfiltered_decode_ms/{k}": t for k, t in raw["decode"]["mean"].items()})
    return raw
