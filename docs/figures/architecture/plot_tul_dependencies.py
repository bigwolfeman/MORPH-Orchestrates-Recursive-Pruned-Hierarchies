"""Compare real sixth-pass policies with the dense sweep in both fact orders."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICIES = [
    ("attention", "Question alone"),
    ("dependency", "Question + earlier reads"),
    ("shuffled", "Shuffled earlier reads"),
    ("latest", "Last 16 positions"),
    ("middle", "Positions 17 to 32"),
    ("random", "Random selection"),
    ("none", "No sixth-pass facts"),
    ("hindsight", "Sixth-pass reads *"),
]


def intervals(root):
    settings = json.loads((root / "config.json").read_text())["settings"]
    report = json.loads((root / "summary.json").read_text())
    artifact = json.loads((root / "artifact.json").read_text())
    if hashlib.sha256((root / "answers.npz").read_bytes()).hexdigest() != artifact["answers_sha256"]:
        raise ValueError("Score archive changed")
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = rng.integers(14, size=(settings["resamples"], 32, 14), dtype=np.int32)
    result = {}
    with np.load(root / "answers.npz") as scores:
        dense = scores["dense"][..., 1].astype(float)
        for key, _ in POLICIES:
            paired = scores[key][..., 1].astype(float) - dense
            sampled = np.zeros((2, len(draws)))
            for k, strata in enumerate(paired.reshape(2, 32, 14).transpose(1, 0, 2)):
                sampled += strata[:, draws[:, k]].mean(-1) / 32
            result[key] = np.column_stack((paired.reshape(2, -1).mean(1),
                                           np.quantile(sampled, [.025, .975], axis=1).T))
            for j, condition in enumerate(settings["conditions"]):
                target = report[condition]["edited"].get(key + "_minus_dense")
                if target is not None:
                    np.testing.assert_allclose(result[key][j], target, rtol=0, atol=1e-12)
    return result, report


def chart(root, output):
    result, report = intervals(root)
    ink, blue, amber, slate = "#122f48", "#00629b", "#994800", "#4c647a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": slate, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True, figsize=(11.5, 6.25), dpi=142)
    fig.subplots_adjust(left=.21, right=.918, bottom=.23, top=.735, wspace=.33)
    fig.text(.045, .935, "TUL    /    16 DEC 2026     •     448 EDITED QUESTIONS", color=blue,
             weight="bold", size=10)
    fig.text(.045, .86, "What does a partial sixth pass cost in answer quality?",
             size=17, weight="bold")
    fig.text(.045, .808, "Extra loss per answer relative to updating all 64 facts, in nats. Lower is better.",
             size=11, color=slate)
    pos = np.array([7.5, 6.5, 5.5, 4.2, 3.2, 2.2, 1.2, -.1])
    for j, (order, title, color, marker) in enumerate([
        ("original", "Original order", blue, "o"),
        ("shifted", "Unrelated chains last", amber, "s"),
    ]):
        ax = axes[j]
        arms = report[order]["edited"]["arms"]
        ax.set_title(title, loc="left", fontsize=12, color=color, weight="bold", pad=9)
        ax.text(1.04, 1.03, "Correct", transform=ax.transAxes, color=slate, size=10)
        ax.spines[:].set_visible(False)
        ax.set_yticks(pos, [label for _, label in POLICIES])
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1eaf0")
        ax.axvline(0, lw=1.1, color=slate)
        ax.axhspan(6.03, 6.97, color="#eaf1f6", zorder=-2)
        ax.axhline(.57, lw=1, color="#cedae2")
        for y, (key, _) in zip(pos, POLICIES):
            x, lo, hi = result[key][j]
            c = color if key != "hindsight" else slate
            ax.plot([lo, hi], [y, y], lw=2.2, color=c)
            ax.scatter(x, y, marker=marker, color=c, s=38, zorder=3)
            ax.text(1.085, y, str(arms[key]["correct"]), transform=ax.get_yaxis_transform(),
                    ha="center", va="center", color=c, weight="bold", size=10)
        ax.text(0, -.19, f'Full sweep    {arms["dense"]["correct"]} correct of 448',
                transform=ax.transAxes, weight="bold", color=ink, size=10)
    fig.text(.045, .067, "Intervals resample paired documents within family and phase at 95% confidence.",
             color=slate, size=10)
    fig.text(.045, .027, "* This diagnostic uses reads from a completed sixth pass. It cannot guide that pass in advance.",
             color=slate, size=10)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(args.study, args.output)
