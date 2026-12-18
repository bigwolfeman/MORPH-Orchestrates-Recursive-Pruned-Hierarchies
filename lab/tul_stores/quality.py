"""Paired quality panel for TUL compression and storage.

Use the original Parcae score_active fixture builders and full vocabulary
scoring. The caller provides trained evaluation-mode models, Hydra config,
and the running W&B object. Cached sampling costs are measured separately.
"""
from pathlib import Path

import numpy as np
import torch


CONTROL = "all_active"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _arm(cfg, arrays, name):
    web = arrays["web_" + name]
    _require(web.shape == (cfg.windows, cfg.validation.targets // 8, 8)
             and np.isfinite(web).all(), f"{name}: incomplete or nonfinite web losses")
    result = dict(web=float(web.mean(dtype=np.float64)))
    for family in cfg.families:
        phase = arrays[family + "_q"] % 8
        _require(set(phase.tolist()) == {2, 6}, f"{family}: missing query phase")
        key = family + "_" + name
        loss, hits = arrays[key], arrays[key + "_ok"]
        _require(loss.shape == hits.shape == (cfg.documents, 2, 2) and hits.dtype == np.bool_
                 and np.isfinite(loss).all(), f"{key}: invalid answer panel")
        block = result[family] = {}
        for j, world in enumerate(("clean", "edited")):
            for pos in (2, 6):
                part = phase == pos
                x, ok = loss[part, j], hits[part, j]
                block[world + str(pos)] = dict(
                    accuracy=float(ok.mean()), loss=float(x.mean(dtype=np.float64)),
                    correct=int(ok.sum()), targets=ok.size,
                )
    for world in ("clean", "edited"):
        for measure in ("accuracy", "loss"):
            result[world + "_" + measure] = float(np.mean([
                result[family][world + str(pos)][measure]
                for family in cfg.families for pos in (2, 6)
            ]))
    return result


def _paired(v, differences):
    """Resample aligned units. Each family is a separate stratum of equal weight."""
    rng = np.random.default_rng(v.bootstrap_seed)
    draws = np.zeros(v.draws)
    total = 0.
    for series in differences:
        total += series.mean()
        for start in range(0, v.draws, 512):
            part = draws[start:start + 512]
            idx = rng.integers(len(series), size=(len(part), len(series)))
            part += series[idx].mean(1)
    ci = np.quantile(draws / len(differences), [.025, .975]).tolist()
    return [float(total / len(differences)), *ci]


def contrast(cfg, arrays, candidate, baseline=CONTROL):
    """Positive numbers favor the candidate. Resample both heads together by document."""
    v = cfg.validation
    web = arrays["web_" + baseline].astype(np.float64) - arrays["web_" + candidate]
    report = {"web_loss_saved": _paired(v, [web.mean((1, 2))])}
    for suffix, metric in (("", "edited_loss_saved"), ("_ok", "edited_accuracy_gain")):
        changes = {}
        for fam in cfg.families:
            a = arrays[fam + "_" + candidate + suffix][:, 1].astype(np.float64)
            b = arrays[fam + "_" + baseline + suffix][:, 1].astype(np.float64)
            changes[fam] = ((a - b) if suffix else (b - a)).mean(1)
        report[metric] = _paired(v, list(changes.values()))
        for offset in (2, 6):
            part = [d[arrays[fam + "_q"] % 8 == offset] for fam, d in changes.items()]
            report[f"{metric}_{offset}"] = _paired(v, part)
    return report


def _control(cfg, ref, panels, hashes):
    directory = Path(cfg.reference)
    previous = ref.read(directory / "config.json")
    summary = ref.read(directory / "summary.json")
    _require(hashes == previous["hashes"], "binding fixtures differ from all-active")
    _require(summary["complete"] and summary["sha"] == cfg.score_sha == ref.sha(directory / "scores.npz"),
             "archived all-active scores changed")
    for key in ("fresh", "manifest", "stream_sha", "parent_sha", "scored", "revision", "windows"):
        _require(previous["settings"][key] == cfg[key], f"control mismatch in {key}")
    for key in ("prefix", "targets", "eval_batch"):
        _require(previous["settings"]["validation"][key] == cfg.validation[key],
                 f"control validation mismatch in {key}")
    with np.load(directory / "scores.npz", allow_pickle=False) as prior:
        result = {"web_" + CONTROL: prior["web_refresh"]}
        for fam in cfg.families:
            q = (panels[fam + "_head_first_16"]["position"] + 1) * 4 + 2
            np.testing.assert_array_equal(q, prior[fam + "_q"])
            result[fam + "_q"] = q
            for suffix in ("", "_ok"):
                result[fam + "_" + CONTROL + suffix] = prior[fam + "_refresh" + suffix]
    return result


def _bindings(cfg, ref, hidden, model, data, draws):
    ids, positions, labels = ref.depth.cases(data)
    np.testing.assert_array_equal(ids[np.arange(len(ids)), positions], labels.ravel())
    size = cfg.validation.eval_batch
    nll, hits = [], []
    for start in range(0, len(ids), size):
        ix = slice(start, start + size)
        x = torch.as_tensor(ids[ix], device=cfg.device)
        u = draws[ix]
        q = torch.as_tensor(positions[ix], device=x.device, dtype=torch.long)
        row = torch.arange(len(x), device=x.device)
        selection = row, q // 8 - 1, q % 8
        h = hidden(model, x, u)[selection]
        if start == 0:
            _require(set((q % 8).tolist()) == {2, 6}, "missing alignment in causal test")
            future = torch.arange(x.size(1), device=x.device)[None] >= q[:, None]
            alt = torch.where(future, (x + 87) % model.cfg.vocab_size, x)
            other = hidden(model, alt, u)[selection]
            _require(torch.equal(h, other), "future suffix changed an answer prediction")
        target = x[row, q]
        losses, words = ref.scores(model, h, target)
        nll.append(losses)
        hits.append(words == target)
    return tuple(torch.cat(parts).cpu().numpy().reshape(labels.shape) for parts in (nll, hits))


def _web(cfg, ref, hidden, name, model, x, draws):
    v = cfg.validation
    skip = v.prefix // 8 - 1
    rows = []
    for index, (ids, u) in enumerate(zip(x.split(v.eval_batch), draws.split(v.eval_batch), strict=True)):
        # Preserve the exact archived matrix shapes for the matched control.
        if name == CONTROL:
            h = ref.refreshed(model, ids, skip)
        else:
            h = hidden(model, ids, u)[:, skip:]
        targets = ids[:, v.prefix:].reshape(len(ids), -1, 8)
        _require(h.shape[:-1] == targets.shape, f"{name}: target alignment changed")
        if index == 0:
            # Perturb each row at a different point within the eight-token span.
            t = torch.arange(ids.size(1), device=x.device)[None]
            offset = torch.arange(len(ids), device=x.device) % 8
            cut = v.prefix + offset[:, None]
            alt = torch.where(t >= cut, (ids + 87) % model.cfg.vocab_size, ids)
            other = (ref.refreshed(model, alt, skip) if name == CONTROL
                     else hidden(model, alt, u)[:, skip:])
            visible = t[:, v.prefix:] <= cut
            _require(torch.equal(h.flatten(1, 2)[visible], other.flatten(1, 2)[visible]),
                     f"{name}: suffix changed a web prediction")
        rows.append(ref.scores(model, h, targets)[0])
    return torch.cat(rows).cpu().numpy()


@torch.no_grad()
def evaluate(cfg, models, out, wb):
    """Write one paired archive. Reference inputs and implementation are on PYTHONPATH."""
    import score_active as reference
    from lab.tul_stores.model import hidden

    _require(bool(models), "no arms to evaluate")
    _require(all(not m.training for m in models.values()), "expected trained models in eval mode")
    panels, hashes = reference.depth.fixtures(cfg)
    arrays = _control(cfg, reference, panels, hashes)
    x = reference.depth.panel(cfg)
    rng = torch.Generator(device=x.device).manual_seed(cfg.policy.eval_draw_seed)
    web_draws = torch.rand(len(x), x.size(1) // 8, 5, device=x.device, generator=rng)
    # Use one draw sequence per document for both clean/edited worlds and both
    # queried heads. Use the same sequences across families and models.
    first = panels[cfg.families[0] + "_head_first_16"]
    records = (first["prefix"].shape[2] * 4 + 8) // 8
    draws = torch.rand(cfg.documents, records, 5, device=x.device, generator=rng)
    binding_draws = draws.repeat_interleave(4, dim=0)
    arrays.update(web_draws=web_draws.cpu().numpy(), document_draws=draws.cpu().numpy())
    arms = {CONTROL: _arm(cfg, arrays, CONTROL)}
    contrasts = {}
    for name, model in models.items():
        print("Scoring", name, flush=True)
        scored = {}
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            for fam in cfg.families:
                key = fam + "_" + name
                scored[key], scored[key + "_ok"] = _bindings(
                    cfg, reference, hidden, model, panels[fam + "_head_first_16"], binding_draws
                )
            scored["web_" + name] = _web(cfg, reference, hidden, name, model, x, web_draws)
        if name == CONTROL:
            for key, value in scored.items():
                np.testing.assert_array_equal(value, arrays[key], err_msg=f"{key}: control drift")
        else:
            arrays.update(scored)
            arms[name] = _arm(cfg, arrays, name)
            contrasts[name] = contrast(cfg, arrays, name)
        wb.log({f"quality/{name}/{metric}": arms[name][metric]
                for metric in ("web", "clean_accuracy", "edited_accuracy", "edited_loss")})
        print("Scored", name, arms[name]["web"], arms[name]["edited_accuracy"], flush=True)
    path = Path(out) / "scores.npz"
    with path.open("xb") as file:
        np.savez_compressed(file, **arrays)
    return dict(arms=arms, contrasts=contrasts, sha=reference.sha(path),
                control_replayed=CONTROL in models, reference_sha=cfg.score_sha,
                hashes=hashes, causal_checks=list(models))


def _summarize_across(cfg, arrays, names):
    """Build preregistered comparisons. No imputing missing arms or partial exposure."""
    result = {key: _arm(cfg, arrays, key) for key in sorted(names)}
    matched = {}
    for candidate, baseline in (
        ("integrated", "token_hnet"),
        ("contextual", CONTROL),
        ("token_hnet", "random_boundary"),
        ("token_hnet", "contextual"),
        ("broad", "raven"),
        ("usage_pruned", "broad"),
        ("duplex_axial", "duplex_shared"),
        ("integrated", "broad"),
        ("economical", CONTROL),
        ("continuous", "contextual"),
        ("integrated_duplex", "duplex_axial"),
        ("integrated", CONTROL),
    ):
        if candidate in names and baseline in names:
            key = candidate + "_vs_" + baseline
            matched[key] = contrast(cfg, arrays, candidate, baseline)
    report = dict(
        arms=result, contrasts=matched, missing=sorted(set(cfg.variants).difference(names)),
        labels={k: "All-active TUL" if k == CONTROL else cfg.variants[k].name for k in result},
        primary={"verdict": "incomplete"},
    )
    if {"integrated", "token_hnet", CONTROL} <= names:
        web = matched["integrated_vs_token_hnet"]["web_loss_saved"]
        accuracy = matched["integrated_vs_all_active"]["edited_accuracy_gain"]
        if web[1] > 0 and accuracy[1] > -0.05:
            verdict = "supported"
        elif web[2] <= 0 or accuracy[2] <= -0.05:
            verdict = "not supported"
        else:
            verdict = "unresolved"
        report["primary"] = dict(
            verdict=verdict, web_loss_saved_vs_token_hnet=web, edited_accuracy_gain_vs_all_active=accuracy
        )
    if {"contextual", "token_hnet", "broad", "integrated"} <= names:
        # Positive means the cost of changing grouping is smaller with broad storage.
        penalties = (
            (arrays["web_token_hnet"].astype(np.float64) - arrays["web_contextual"])
            - (arrays["web_integrated"].astype(np.float64) - arrays["web_broad"])
        )
        report["grouping_penalty_reduction"] = _paired(cfg.validation, [penalties.mean((1, 2))])
    return report


def aggregate(cfg, directories):
    """Read only completed and hash-checked quality jobs from this wave.

    All jobs must use the same policy draws, binding locations, data stream
    and reproduced all-active control. Multiple archives for a learned arm
    are rejected to prevent unintentional selection among runs.
    """
    import hashlib
    import json

    arrays, sources = {}, {}
    names = set()
    replayed = False
    for directory in map(Path, directories):
        status = json.loads((directory / "summary.json").read_text())
        _require(status["complete"] and status["trained_steps"] == cfg.training.steps
                 and status["data_sha"] == cfg.stream_sha and status["reference_sha"] == cfg.score_sha,
                 f"{directory}: mismatch in training exposure or reference")
        with (directory / "scores.npz").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        _require(digest == status["sha"], f"{directory}: wrong score file")
        replayed |= status["control_replayed"]
        arms = set(status["arms"])
        _require(CONTROL in arms and arms <= {CONTROL, *cfg.variants},
                 f"{directory}: unknown arm or missing control")
        _require((arms & names) <= {CONTROL}, f"{directory}: duplicate trial")
        names |= arms
        shared = {"document_draws", "web_draws"} | {fam + "_q" for fam in cfg.families}
        with np.load(directory / "scores.npz", allow_pickle=False) as records:
            expected = shared | {"web_" + arm for arm in arms} | {
                f"{fam}_{arm}{suffix}" for arm in arms for fam in cfg.families for suffix in ("", "_ok")
            }
            _require(expected <= set(records.files), f"{directory}: incomplete scores")
            for key in sorted(expected):
                if key in arrays:
                    np.testing.assert_array_equal(arrays[key], records[key], err_msg=f"unaligned {key}")
                else:
                    arrays[key] = records[key]
        sources[str(directory)] = digest
    _require(replayed, "all-active replay required before quality comparisons")
    return dict(sources=sources, **_summarize_across(cfg, arrays, names))
