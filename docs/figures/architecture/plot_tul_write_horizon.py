"""Plot the paired cost of replacing one published state at a single input position."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def chart(root,output):
    def load(slug):
        return json.loads((root / ("2026-12-16-" + slug) / "quality/summary.json").read_text())

    anchor = load("where-one-prepared-write-still-helps")
    shifted = load("move-the-write-across-cyclic-groups")
    ink,blue,amber,slate = "#132f46","#00659c","#a34c00","#546b80"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,
                         "xtick.color":slate,"ytick.color":slate})
    fig,(left,right) = plt.subplots(1,2,figsize=(12,5.45),dpi=145,sharey=True)
    fig.subplots_adjust(left=.09,right=.96,bottom=.27,top=.71,wspace=.14)
    fig.text(.05,.93,"TUL    /    ONE STORED POSITION     •     473 WEB ROWS",size=10,color=blue,weight="bold")
    fig.text(.05,.83,"A revised write still helps after the mouth resets",size=18,weight="bold")
    buckets = ["5-8","9-12","13-16","17-32"]
    for j,ax in enumerate((left,right)):
        ax.set_title(("Last active group 15","Groups 0, 4, 8 and 12 averaged")[j],loc="left",fontsize=12,pad=12)
        ax.set_ylim(-.005,.030)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_xticks(range(4),buckets)
        ax.set_xlabel("Output token positions",color=slate,labelpad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce6ed")
        ax.axvline(.5,color="#869cb0",ls="--",lw=1)
        ax.text(.56,.027,"Reset",color=slate,fontsize=9)
        ax.axhline(0,color=ink,lw=1)
        for i,(name,label,color,symbol) in enumerate([
                ("prelude","Use pre-loop entry",blue,"o"),("first","Use first revision",amber,"s")]):
            if j==0:
                results = np.array([anchor[name][k]["loss"] for k in buckets])
            else:
                group = shifted[name+"_minus_normal"]
                results = np.array([[group[k]["delta"],*group[k]["ci"]] for k in buckets])
            mu,lo,hi = results.T
            ax.errorbar(np.arange(4)+(.075 if i else -.075),mu,
                        yerr=[mu-lo,hi-mu],fmt=symbol,lw=2,capsize=5,ms=6,label=label,color=color)
    left.set_ylabel("Extra loss, nats per token",labelpad=10,color=ink)
    left.legend(loc="upper left",bbox_to_anchor=(-.14,-.30),ncol=2,frameon=False)
    fig.text(.536,.068,"95% paired intervals. True emitted tokens held fixed.",color=slate,size=10)
    fig.savefig(output,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    chart(args.root,args.output)
