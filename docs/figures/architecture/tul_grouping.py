"""Render the three trained grouping contrasts from the audited result file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def render(data, dest):
    rows = [
        ("Contextual encoder", "contextual", "token_hnet"),
        ("32 slots per head", "broad", "integrated"),
        ("Two event streams", "duplex_axial", "integrated_duplex"),
    ]
    navy, blue, amber, gray = "#183044", "#0868ad", "#a64b08", "#4e6575"
    fig = plt.figure(figsize=(11, 4.3), facecolor="#fafaf7")
    fig.text(.035, .89, "Changing the split costs about 21 accuracy points",
             color=navy, size=20, weight="bold")
    fig.text(.035, .81, "Edited 16-hop answers  /  1,024 targets per model  /  matched work  /  one training seed",
             color=gray, size=11)
    ax = fig.add_axes([.221,.225,.496,.45],facecolor="#fafaf7")
    ax.set(xlim=(57,96), ylim=(-.5,2.5),xticks=range(60,96,5),yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x",color="#d8e0e6",lw=.7)
    ax.tick_params(axis="x",length=0,labelcolor=gray,labelsize=10,pad=6)
    ax.set_xticklabels([f"{t}%" for t in range(60,96,5)])
    ax.text(1.05,1.09,"Drop in points   [95% interval]",size=10,weight="bold",
            color=navy,transform=ax.transAxes)
    for i,(label, fixed, learned) in enumerate(rows):
        y = 2-i
        left, right = [data["arms"][name]["edited_accuracy"]*100 for name in (learned, fixed)]
        delta,lo,hi = [100*v for v in data["contrasts"][learned+"_vs_"+fixed]["edited_accuracy_gain"]]
        ax.plot([left,right],[y,y],lw=3.0,color="#acbdca",zorder=2)
        ax.text(-.38,y,label,transform=ax.get_yaxis_transform(),va="center",fontsize=11,color=navy)
        for x,marker,color,offset,anchor in [(left,"D",amber,-.85,"right"),(right,"o",blue,.85,"left")]:
            ax.scatter([x],[y],marker=marker,s=80,color=color,zorder=3)
            ax.text(x+offset,y,f"{x:.1f}",color=color,ha=anchor,va="center",weight="bold",size=11)
        ax.text(1.05,y,f"{-delta:.2f}    [{-hi:.2f}, {-lo:.2f}]",fontfamily="monospace",fontsize=11,
                color=navy,va="center",transform=ax.get_yaxis_transform())
    legend = [Line2D([],[],marker=m,color=c,ms=8,lw=0,label=k) for m,c,k in
              [("D",amber,"Learned split after 2 to 6 tokens"),("o",blue,"Fixed split after 4 tokens")]]
    fig.legend(handles=legend,frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(.022,.018),
               labelcolor=navy,handletextpad=.25,fontsize=11)
    fig.savefig(dest,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    docs = Path(__file__).resolve().parents[2]
    name = "2026-12-17-tul-context-and-storage"
    data = json.loads((docs/"experiments/results"/name/"summary.json").read_text())
    render(data,docs/"figures/tul-grouping-2026-12-18.png")
