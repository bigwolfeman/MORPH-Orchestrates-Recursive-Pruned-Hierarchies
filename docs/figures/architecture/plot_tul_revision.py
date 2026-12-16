"""Plot two distinct interventions along the actual edited 16-hop paths."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def chart(root, output):
    guided = root / "2026-12-16-query-guided-cyclic-revision"
    sys.path.insert(0, str(guided))
    from audit_routes import load, paths

    meta, _, g = load(guided)
    _, _, s = load(root / "2026-12-16-which-prompt-writes-matter")
    np.testing.assert_array_equal(g["labels"], s["labels"])
    route = paths(meta, g["labels"])[..., 1, :].reshape(64, 16)

    def path_means(a):
        rows = a[..., 1, :].reshape(64, 64)
        return np.take_along_axis(rows, route, axis=1).mean(0)

    change = path_means(abs(s["single"].astype(float) - s["normal"][..., None]))
    ink, blue, amber, slate = "#122f48", "#0b639b", "#a75200", "#4c647a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": slate, "ytick.color": slate})
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 6.8), dpi=140, sharex=True)
    fig.subplots_adjust(left=.105, right=.954, bottom=.185, top=.789, hspace=.43)
    fig.text(.06, .938, "TUL    /    16 DEC 2026     •     64 EDITED QUESTIONS", color=blue,
             weight="bold", size=10)
    fig.text(.06, .867, "Which facts get another pass, and which writes affect the answer?",
             size=15, weight="bold")
    x = np.arange(1, 17)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_xticks(x)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ed")
        ax.set_xlim(.45, 16.55)
    top, bottom = axes
    top.set_title("Mean absolute change in answer loss after replacing one write, nats",
                  fontsize=11, loc="left", pad=9)
    top.bar(x, change, color=slate, width=.62)
    top.set_ylim(0, max(change)*1.19)
    for i in change.argsort()[-3:]:
        top.text(x[i], change[i]+.023*max(change), f"{change[i]:.3f}", ha="center",
                 fontsize=10, weight="bold")
    bottom.set_title("Share of questions that select each fact for a sixth pass",
                     fontsize=11, loc="left", pad=9)
    for name, label, color, marker in (("attention", "Question attention", blue, "o"),
                                       ("movement", "Prior change in keys and values", amber, "s")):
        y = 100*path_means(g[name+"_mask"])
        bottom.plot(x, y, marker=marker, color=color, lw=2, ms=5, label=label)
    bottom.axhline(25, ls="--", label="Uniform selection", color=slate, lw=1.2)
    bottom.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    bottom.set_ylim(-4, 104)
    bottom.set_xlabel("Hop on the edited answer path", labelpad=7, color=ink)
    bottom.legend(loc="upper center", bbox_to_anchor=(.5, -.38), ncol=3, frameon=False)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(args.results, args.output)
