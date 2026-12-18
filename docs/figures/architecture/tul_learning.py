"""Plot the paired continuation checkpoints and held-out grouping frequencies."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def render(study, path):
    points = {3000: study["baseline"], **{int(k): v for k, v in study["checkpoints"].items()}}
    x = sorted(points)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), facecolor="#fafaf7")
    fig.subplots_adjust(left=.061, right=.975, top=.708, bottom=.255, wspace=.34)
    ink, blue, amber, gray = "#183044", "#0868ad", "#a64b08", "#4e6575"
    fig.text(.027, .883, "How much does the learned split recover?", size=19, weight="bold", color=ink)
    fig.text(.027, .807, "Same held-out documents and web windows at every checkpoint. Both optimizers restarted after 3k updates.",
             size=11, color=gray)
    labels = ["Edited 16-hop accuracy", "Web loss in nats per token", "Learned splits after four tokens"]
    for i, (ax, title) in enumerate(zip(axes, labels)):
        ax.set_facecolor("#fafaf7")
        ax.set_title(title, fontsize=11.5, color=ink, weight="bold", pad=12)
        ax.grid(axis="y", color="#cdd8df", lw=.75)
        ax.set_xticks(x, [str(p // 1000) + "k" for p in x])
        ax.tick_params(colors=gray, length=0, pad=5, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.margins(x=.07, y=.17)
        if i != 1:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for arm, domain, name, color, marker, style in (
            ("contextual", "edited", "Contextual TUL", blue, "o", "-"),
            ("token_hnet", "web", "Token H-Net TUL", amber, "D", "--"),
        ):
            if i == 2:
                values = [points[t]["splits"]["token_hnet"][domain]["four_rate"] for t in x]
                name = "Edited questions" if domain == "edited" else "Web text"
            else:
                key = ("edited_accuracy", "web")[i]
                values = [points[t]["arms"][arm][key] for t in x]
            ax.plot(x, values, color=color, lw=2, marker=marker, ls=style, label=name)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False,
                  labelcolor=ink, fontsize=9, columnspacing=.9, handlelength=1.7, handletextpad=.5)
    fig.text(.027, .038, "Cumulative continuation updates   /   one seed   /   one learned split inside each eight-token span",
             fontsize=10, color=gray)
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[2]
    source = docs / "experiments/results/2026-12-18-tul-longer-grouping/summary.json"
    render(json.loads(source.read_text()), docs / "figures/tul-learning-2026-12-18.png")
