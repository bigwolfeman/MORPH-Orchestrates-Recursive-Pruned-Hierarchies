"""Plot results from the December 15 Parcae filings, with no data copied into code."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def chart(root, output):
    def result(slug):
        return json.loads((root / ("2026-12-15-" + slug) / "summary.json").read_text())

    grid = result("training-and-test-capacity")["iid"]["results"]
    transfer = result("narrowing-after-broad-training")["iid"]["metrics"]
    focus = result("fine-reads-over-coarse-history")["scores"]
    cold = result("reconstruct-detail-on-demand")["scores"]
    assert cold["content"]["ce"] == focus["content"]["ce"]
    ink, blue, muted, gold = "#132c43", "#156990", "#466077", "#ad5c00"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink})
    fig = plt.figure(figsize=(12, 5.7), dpi=135)
    fig.subplots_adjust(left=.065, right=.97, bottom=.23, top=.77, wspace=.32)
    left, right = fig.subplots(1, 2)
    fig.text(.055, .92, "TUL    /    15 DEC 2026                                        SYNTHETIC BINDING   +   WEB TEXT",
             weight="bold", fontsize=10, color=blue)
    fig.text(.055, .84, "More slots during training", fontsize=17, weight="bold")
    fig.text(.55, .84, "Selective reads at inference", fontsize=17, weight="bold")
    data = np.array([[100 * grid[f"r{i}learned_{j}"]["accuracy"] for j in range(1, 9)]
                     for i in range(2, 9)])
    left.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=90)
    for (y, x), v in np.ndenumerate(data):
        left.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=9.6,
                  color="white" if v >= 49 else ink)
    left.set_xticks(range(8), range(1, 9))
    left.set_yticks(range(7), range(2, 9))
    left.set_xlabel("Usable slots at evaluation", labelpad=6)
    left.set_ylabel("Usable slots in training")
    left.tick_params(length=0, pad=6)
    for row in (2, 6):
        left.add_patch(plt.Rectangle((2.52, row-.47), .96, .94, fill=False, lw=2.4, color=gold))
    left.set_title("Answer accuracy, %   /   one training stage", color=muted, loc="left", fontsize=11)
    paths = [("All tokens", focus["dense"]), ("Reconstructed", cold["cold"]),
             ("Retained", focus["content"]), ("Recent", focus["recent"]),
             ("Random", focus["random"]), ("Means only", focus["coarse"])]
    right.set_xlim(3.735, 3.847)
    right.set_ylim(5.6, -.6)
    for i, (name, values) in enumerate(paths):
        v = values["ce"]
        color = gold if i in (1, 2) else blue
        right.plot([3.735, v], [i, i], color="#c4d3df", lw=2)
        right.scatter(v, i, s=68, color=color, marker="D" if i in (1, 2) else "o", zorder=5)
        right.text(v+.0035, i, f"{v:.4f}", va="center", color=color, weight="bold", fontsize=10)
    right.set_xticks(np.arange(3.74, 3.841, .02))
    right.set_yticks(range(len(paths)), [name for name, _ in paths])
    right.tick_params(length=0, pad=7)
    right.grid(axis="x", color="#e4ecf2")
    right.set_axisbelow(True)
    right.set_xlabel("Cross entropy, nats per token", labelpad=6)
    right.set_title("Cached web loss   /   lower is better", color=muted, loc="left", fontsize=11)
    for ax in (left, right):
        for side in ax.spines.values():
            side.set_visible(False)
    a, b = [100 * transfer[f"learned{i}to4"]["correct4"] for i in (4, 8)]
    fig.text(.055, .086, "After another 9,600 updates at four slots", fontsize=11, weight="bold")
    fig.text(.055, .04, f"Started at four   {a:.1f}%        Started at eight   {b:.1f}%", fontsize=11)
    fig.text(.55, .086, "Four heads each choose eight chunks.", fontsize=11, weight="bold")
    fig.text(.55, .04, "Both diamonds use the same selection rule.", fontsize=11)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Parcae docs/experiments/results")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(args.results, args.output)
