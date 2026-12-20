"""Read the four sealed 512-update records and emit a compact matched report."""
import argparse
from pathlib import Path

import numpy as np
from lab.tul_stages.restart import seal
from unpack import check, read, sha

from .fork import END, KEYS, START, WIDTHS


def throughput(short, long):
    """Drop a paused update on either side from both sides of the contrast."""
    steps = range(START+1, END+1)
    check([r["step"] for r in short] == [r["step"] for r in long] == list(steps),
          "missing or repeated training update")
    keep = []
    for i,(a,b) in enumerate(zip(short,long,strict=True)):
        check(a["targets"] == b["targets"] and a["web_targets"] == b["web_targets"]
              and a["warmup"] == b["warmup"] == (i < 32)
              and a["seconds"] > 0 and b["seconds"] > 0, "different exposure or clock")
        if i >= 32 and not a["paused"] and not b["paused"]:
            keep.append(i)
    trial = dict(included=len(keep), excluded=len(short)-len(keep),
                 excluded_pauses=len(short)-32-len(keep))
    if len(keep) < 256:
        return dict(**trial, ratio=None, meets_target=None)
    rates = [8192*len(keep)/sum(rows[i]["seconds"] for i in keep) for rows in (short,long)]
    ratio = rates[1]/rates[0]
    return dict(**trial, short_tps=rates[0], long_tps=rates[1], ratio=ratio, meets_target=ratio>=0.70)


def compare(paths):
    trials, curves, quality = {}, {}, {}
    anchor = panel = None
    for directory in map(Path, paths):
        result = read(directory/"summary.json")
        key, size = result["key"], result["length"]
        label = f"{key}_{size}"
        check(key in KEYS and size in WIDTHS and label not in trials and result["complete"]
              and result["step"] == END, f"invalid trial {directory}")
        train = result["training"]
        check(train["positions"] == 512*8192 and train["steps"] == 512
              and train["web_targets"] == 768*4*1016, "incomplete training")
        check(sha(result["replay"]["path"]) == result["replay"]["sha"], "replay artifact changed")
        check(result["history"]["prefix"]["greedy_changes"] == 0
              and result["history"]["prefix"]["max_error"] < .001, "failed prefix test")
        arrays = directory/"scores.npz"
        check(sha(arrays) == result["evaluation"]["sha"], "scores changed")
        common = result["data_sha"], result["evaluation"]["questions"]
        with np.load(arrays,allow_pickle=False) as data:
            if anchor is None:
                anchor = common
                panel = {n:data[n] for n in ("web_targets","chain_q","alias_q")}
            check(common == anchor, "different streams or questions")
            for n,val in panel.items():
                np.testing.assert_array_equal(data[n],val)
            web = data["web_"+key].reshape(512,256).mean(1,dtype=np.float64)
            edited = np.stack([data[x+"_"+key+"_ok"][:,1].mean(1) for x in ("chain","alias")])
            quality[label] = (web,edited)
            summary = result["evaluation"]["quality"]
            np.testing.assert_allclose([web.mean(),edited.mean()],
                                       [summary["web"],summary["edited_accuracy"]],rtol=0,atol=1e-7)
        curves[label] = read(directory/"curve.json")
        check(sum(row["targets"] for row in curves[label]) == train["targets"], "changed scoring mask")
        free = min(train["min_free"],result["validation_memory"]["min_free"])
        trials[label] = dict(throughput=train["steady_tps"],wall_seconds=train["wall_seconds"],
                             memory=dict(allocated=train["peak_allocated"],reserved=train["peak_reserved"],
                                         min_free=free,meets_margin=free>=3*(1<<30)),
                             forward_backward_ms=train["mean_region_ms"],web=float(web.mean()),
                             edited_accuracy=float(edited.mean()),summary_sha=sha(directory/"summary.json"))
    check(len(trials) == 4, "expected both lengths for each of the two models")
    comparisons = {}
    for key in KEYS:
        a,b = (f"{key}_{n}" for n in WIDTHS)
        small, large = quality[a], quality[b]
        comparisons[key] = dict(throughput=throughput(curves[a],curves[b]),
                                web_nats_saved=float((small[0]-large[0]).mean()),
                                edited_accuracy_gain=float((large[1]-small[1]).mean()))
    return dict(data_sha=anchor[0], positions=4*512*8192, trials=trials, contrasts=comparisons,
                scope="Training, exposure and held-out scores. Cached parity and generation are separate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("trials", nargs=4, type=Path)
    args = parser.parse_args()
    report = compare(args.trials)
    seal(args.out, report)
    print(report["contrasts"])
