"""Render the December 16 coverage and intervention measurements from Parcae."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def chart(root, output):
    def read(slug):
        return json.loads((root / ("2026-12-16-" + slug) / "summary.json").read_text())

    coverage = read("where-the-thought-looks")
    held = read("hold-the-previous-read")
    values = np.array(held["previous_minus_common"]["offsets"])
    ink, blue, amber, slate = "#122f48", "#0b639b", "#a75200", "#4c647a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": slate, "ytick.color": slate})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=142)
    fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.71, wspace=.25)
    fig.text(.045, .923, "TUL    /    16 DEC 2026", color=blue, weight="bold", size=10)
    fig.text(.045, .825, "Fresh locations help most at the start of a four-token output",
             size=17, weight="bold")
    x = np.arange(4)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_xticks(x, ["First", "Second", "Third", "Fourth"])
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1eaf0")
        ax.set_xlim(-.4, 3.4)
    left, right = axes
    left.set_title("Earlier pair found per head, %", loc="left", fontsize=12, pad=10)
    left.set_ylim(0, 82)
    left.set_yticks([0, 20, 40, 60, 80])
    for name, color, marker, dy in (("content", blue, "o", 4), ("previous", amber, "s", -7)):
        y = [100*coverage[str(i)]["rates"][name]["head_rate"] for i in x]
        left.plot(x, y, color=color, marker=marker, ms=7, lw=2)
        for i, v in enumerate(y):
            left.text(i, v+dy, f"{v:.1f}", color=color, weight="bold", ha="center", size=10)
    left.text(.57, .93, "Current selection", color=blue, transform=left.transAxes, weight="bold")
    left.text(.57, .84, "Previous selection", color=amber, transform=left.transAxes, weight="bold")
    right.set_title("Loss saved by choosing again, nats per token", loc="left", fontsize=12, pad=10)
    right.set_ylim(-.062, .437)
    right.set_yticks([0, .1, .2, .3, .4])
    right.axhline(0, color=slate, lw=1)
    right.errorbar(x, values[:, 0], yerr=np.stack((values[:, 0]-values[:, 1], values[:, 2]-values[:, 0])),
                   fmt="o", color=blue, capsize=6, lw=2, ms=7)
    for i, (v, lo, hi) in enumerate(values):
        right.text(i, hi+.016, f"{v:+.3f}", ha="center", weight="bold", color=blue, size=10)
    fig.text(.07, .07, "473 rows with eligible pairs counted by position", color=slate, size=10)
    fig.text(.57, .07, "48 rows   /   95% paired bootstrap intervals", color=slate, size=10)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Parcae docs/experiments/results")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(args.results, args.output)
