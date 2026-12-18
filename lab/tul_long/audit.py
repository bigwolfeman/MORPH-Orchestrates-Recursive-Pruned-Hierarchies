"""Recompute paired learning curves from the archived scores, decisions and training records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lab.tul_stores.audit import digest, draw, near, read, require


FIXED, LEARNED = "contextual", "token_hnet"


def read_scores(path, expected):
    require(digest(path) == expected, f"changed archive {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def audit_scores(cfg, report, old, new, splits):
    families = cfg["families"]
    require(old.keys() == new.keys(), "changed score schema")
    for name in old:
        if name.endswith(("_draws", "_q")) or "all_active" in name:
            np.testing.assert_array_equal(old[name], new[name])

    def gap(data):
        return (data["web_" + LEARNED].astype(float) - data["web_" + FIXED]).mean((1, 2))

    interaction = report["interaction"]
    near(draw(cfg, [gap(old) - gap(new)]), interaction["web_loss_saved"])
    for source, table, phase in [(old, report["baseline"], "baseline"), (new, report, "current")]:
        contrast = table["contrast"] if phase == "baseline" else table["contrasts"]["token_hnet_vs_contextual"]
        near(draw(cfg, [-gap(source)]), contrast["web_loss_saved"])
        for arm in [FIXED, LEARNED]:
            row = table["arms"][arm]
            near(source["web_" + arm].astype(float).mean(), row["web"])
            prefix = f"{phase}_{arm}_"
            web = splits[prefix + "web"]
            near(draw(cfg, [(web == 4).mean(1)]), table["splits"][arm]["web"]["four_interval"])
            panels = {"web": web.ravel()}
            for i, world in enumerate(["clean", "edited"]):
                panel = np.concatenate([splits[prefix + f][:, i].ravel() for f in families])
                panels[world] = panel[panel != 0]
                hits = []
                for f in families:
                    key = f + "_" + arm
                    ok = source[key + "_ok"][:, i]
                    hits.append(ok.mean())
                    for offset in [2, 6]:
                        obs = row[f][world + str(offset)]
                        mask = source[f + "_q"] % 8 == offset
                        near(obs["accuracy"], ok[mask].mean())
                        near(obs["loss"], source[key][mask, i].astype(float).mean())
                near(np.mean(hits), row[world + "_accuracy"])
            for name, values in panels.items():
                result = table["splits"][arm][name]
                require(len(values) == result["n"] and ((2 <= values) & (values <= 6)).all(), "invalid close")
                require(arm != FIXED or (values == 4).all(), "fixed schedule drift")
                near((values == 4).mean(), result["four_rate"])
                for j in range(2, 7):
                    near((values == j).sum(), result["counts"][str(j)])
    delta = ((splits["current_token_hnet_web"] == 4).mean(1)
             - (splits["baseline_token_hnet_web"] == 4).mean(1))
    near(draw(cfg, [delta]), interaction["web_four_rate_change"])
    for i, world in enumerate(["clean", "edited"]):
        for suffix, metric, sign in [("_ok", "accuracy_gain", 1), ("", "loss_saved", -1)]:
            rows = []
            for family in families:
                def change(key):
                    name = family + "_" + key + suffix
                    return new[name][:, i].astype(float) - old[name][:, i].astype(float)
                rows.append(sign * (change(LEARNED) - change(FIXED)).mean(1))
            key = world + "_" + metric
            near(draw(cfg, rows), interaction[key])
            for offset in (2, 6):
                part = [x[new[f + "_q"] % 8 == offset] for x, f in zip(rows, families)]
                near(draw(cfg, part), interaction[key + "_" + str(offset)])
    near(np.array(interaction["edited_accuracy_gain"]) - .10, interaction["edited_margin_10_points"])


def audit(root, job, through):
    folder = root / job
    meta = read(folder / "config.json")
    cfg = meta["settings"]
    data = read(root / "mixed" / "summary.json")
    require(data == meta["preparation"] and data["complete"], "stream changed")
    lengths = np.load(root / "mixed" / "lengths.npy", mmap_mode="r")
    sha = hashlib.sha256(lengths)
    sha.update(np.load(root / "mixed" / "tokens.npy", mmap_mode="r"))
    require(sha.hexdigest() == cfg["stream_sha"] == data["data_sha"], "different training data")
    stages, runs = {}, {}
    path = folder
    while True:
        require(path not in runs and path.resolve().parent == root.resolve(), "invalid resume chain")
        source = read(path / "config.json")
        require(source["source"] == meta["source"], "training code changed")
        runs[path] = source
        for step in cfg["history"]["checkpoints"]:
            total = step + cfg["previous_steps"]
            record = path / f"at{total}"
            if total <= through and total not in stages and (record / "summary.json").exists():
                stages[total] = record
        resume = source["settings"]["resume"]
        if not resume:
            break
        path = Path(resume).parent
    require(sorted(stages) == list(range(6000, through + 1, 3000)), "missing evaluation")
    evidence = {}
    for path, source in runs.items():
        gates, updates = read(path / "gate.json"), read(path / "updates.json")
        for arm in (FIXED, LEARNED):
            require(gates[arm]["rel"] <= cfg["training"]["compile_check_tol"] and
                    min(updates[arm].values()) > 0, "invalid updates")
        evidence[path.name] = dict(gates=gates, updates=updates, start=source["first_step"])
    result = dict(stream=data, replay=read(root / "mixed" / "checks.json"), training=evidence,
                  through=through, checkpoints={})
    for total, record in sorted(stages.items()):
        report = read(record / "summary.json")
        n = total - cfg["previous_steps"]
        require(report["complete"] and report["total_steps"] == total and report["fresh_steps"] == n
                and report["stream_sha"] == data["data_sha"] and
                report["fresh_scored"] == int(lengths[:n].astype(np.int64).sum() - 8 * lengths[:n].size),
                "incorrect exposure")
        old = read_scores(record / "baseline_3000.npz", report["baseline"]["sha"])
        new = read_scores(record / "scores.npz", report["sha"])
        splits = read_scores(record / "splits.npz", report["splits_sha"])
        audit_scores(cfg, report, old, new, splits)
        if "baseline" in result:
            require(result["baseline"] == report["baseline"], "changed reference")
        result["baseline"] = report["baseline"]
        fields = ("arms", "splits", "interaction", "sha", "splits_sha", "wandb", "fresh_scored", "proof")
        item = {k: report[k] for k in fields}
        item["contrast"] = report["contrasts"]["token_hnet_vs_contextual"]
        result["checkpoints"][total] = item
    if through == 12000:
        status = read(root / "guard" / (job + ".status"))
        train = read(folder / "summary.json")
        require(status["completed"] and status["exit_code"] == 0 and train["complete"]
                and train["wandb"] == status["wandb"] == report["wandb"] and train["total_steps"] == through
                and train["scored"] == report["fresh_scored"], "incomplete final job")
        curve = read(folder / "curve.json")
        require(curve[-1]["total"] == through and all(a["step"] < b["step"] for a,b in zip(curve, curve[1:])),
                "invalid training curve")
        near(2 * data["positions"] / curve[-1]["elapsed"], train["pair_tps"])
        near(max(r["peak_GiB"] for r in curve), train["peak_GiB"])
        result["final"] = train
        _, lo, hi = report["interaction"]["edited_margin_10_points"]
        result["verdict"] = "supported" if lo > 0 else "not supported" if hi < 0 else "unresolved"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    parser.add_argument("--through", type=int, default=12000, choices=[6000, 9000, 12000])
    args = parser.parse_args()
    result = audit(args.root, args.job, args.through)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Checked", sorted(result["checkpoints"]), result.get("verdict", "intermediate only"))
