"""Plot the independent binding panel using the saved score file and paired intervals."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(path, out):
    r = json.loads((path/"summary.json").read_text())
    colors = ["#135f92", "#a74a08"]
    ink = "#15324b"
    grey = "#526a7e"
    fig, axes = plt.subplots(1,2,figsize=(11.7,4.9),dpi=134)
    fig.subplots_adjust(top=.68,bottom=.26,left=.081,right=.956,wspace=.28)
    fig.text(.056,.92,"TUL    /    16 DEC 2026      •      448 DOCUMENTS      •      16 HOPS",weight="bold",color=grey,size=10)
    fig.text(.056,.82,"What can a later question read from the same facts?",weight="bold",color=ink,size=18)
    idx = np.arange(3)
    for ax, name, title, color in zip(axes, ("clean","link"), ("Original facts","Edited second link"), colors):
        d = r[name]
        assert d["count"]==448
        rates = np.array([d["arms"][k]["accuracy"] for k in ("normal","fifth","second")])*100
        ax.set_title(title,loc="left",pad=14,size=13,weight="bold",color=ink)
        ax.bar(idx, rates, color=[color, color, color], width=.58)
        ax.set_ylim(0,107)
        ax.set_yticks(range(0,101,25))
        ax.set_yticklabels([f"{x}%" for x in range(0,101,25)])
        ax.set_xticks(idx, ["Pass 6\noriginal", "Pass 5\non agreement", "Pass 2\non agreement"])
        for i,rate in enumerate(rates):
            ax.text(i, rate+2, f"{rate:.1f}%", color=ink,weight="bold",ha="center",size=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors=grey)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d4dfe7",linewidth=.8)
    fig.text(.056,.075,"Each bar shows answer accuracy. We replaced only the last cache entry of facts where passes 5 and 6 predicted",size=10.2,color=ink)
    fig.text(.056,.032,"the same first token. The model still ran every pass. Both panels use the same documents and questions.",size=10.2,color=ink)
    fig.savefig(out,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]),sys.argv[2])
