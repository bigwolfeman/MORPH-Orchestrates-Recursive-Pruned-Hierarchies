"""Plot web quality and actual request time for the matched TUL continuations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(root,slug,part):
    return json.loads((root / ("2026-12-16-" + slug) / part).read_text())


def costs(root,output):
    single = "one-midpoint-pass-from-the-initial-thought"
    scores = load(root,single,"quality/summary.json")["arms"]
    times = load(root,single,"timing/audit.json")["clean"]
    ink,blue,amber,slate = "#102d46","#00659c","#a34c00","#546b80"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,
                         "xtick.color":slate,"ytick.color":slate})
    fig,(left,right) = plt.subplots(1,2,figsize=(12,5.9),dpi=146)
    fig.subplots_adjust(left=.075,right=.955,bottom=.265,top=.72,wspace=.24)
    fig.text(.045,.93,"TUL    /    EIGHT OUTPUT TOKENS     •     16 DEC 2026",size=10,color=blue,weight="bold")
    fig.text(.045,.835,"How much work does the midpoint need?",size=19,weight="bold")
    arms = [("hold","Hold",amber,"s"),("single","One pass",blue,"o"),("refresh","Six passes",slate,"^")]
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce6ed")
    left.set_title("Loss by token position, nats",loc="left",fontsize=12,pad=12)
    left.axvspan(4.5,8.4,color="#edf4f9",zorder=-3)
    left.axvline(4.5,color="#869cb0",linestyle="--",lw=1)
    left.set_xlim(.6,8.4)
    left.set_xticks(range(1,9))
    left.set_ylim(3.48,3.89)
    left.set_yticks(np.arange(3.5,3.9,.1))
    right.set_title("Mean loss versus request time",loc="left",fontsize=12,pad=12)
    xs = [times["wall_ms"][key] for key,_,_,_ in arms]
    right.set_xlim(min(xs)-6,max(xs)+7)
    right.set_ylim(3.674,3.807)
    right.set_yticks(np.arange(3.68,3.81,.03))
    right.set_xticks(xs,[f"{x:.1f} ms" for x in xs])
    for key,label,color,marker in arms:
        arm = scores[{"hold":"hold_hold","refresh":"refresh_refresh"}.get(key,key)]
        left.plot(range(1,9),arm["by_position"],marker=marker,color=color,label=label,lw=2,ms=6)
        x,y = times["wall_ms"][key],arm["nats"]
        right.vlines(x,3.674,y,colors=color,linestyles="dotted",lw=1.2)
        right.scatter(x,y,marker=marker,s=72,color=color,zorder=2)
        right.annotate(f"{label}\n{y:.3f}",(x,y),xytext=(0,10),textcoords="offset points",
                       color=color,ha="center",size=10,weight="bold")
    left.legend(loc="upper center",bbox_to_anchor=(.49,-.13),ncol=3,frameon=False,fontsize=10)
    right.set_xlabel("Whole request, including prompt",labelpad=10,color=ink)
    fig.text(.075,.048,"60,544 web targets. Lower loss is better.",color=slate,size=10)
    fig.text(.557,.048,"RTX 5090    /    Batch one    /    768 in, 128 sampled",color=slate,size=10)
    fig.savefig(output,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="Local Parcae docs/experiments/results")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    costs(args.root,args.output)
