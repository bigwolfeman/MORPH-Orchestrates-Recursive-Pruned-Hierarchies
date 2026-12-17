"""Plot a matched request panel from cross.py's quality/summary.json."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    arms = json.loads(source.read_text())["arms"]
    fig, (loss, spend) = plt.subplots(1, 2, figsize=(13, 6.5), dpi=140)
    fig.subplots_adjust(left=.071, right=.962, top=.745, bottom=.27, wspace=.26)
    ink, slate = "#152e43", "#476075"
    fig.patch.set_facecolor("#f8fafc")
    fig.text(.042,.91,"What changes when the decoder waits for a new state?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.042,.853,"Shard 76   /   512 prompts   /   128 scored outputs per prompt   /   16 full revisions per continuation",
             fontsize=11, color=slate)
    colors = ["#4a6076","#b85600","#075ea1","#755291","#07817e"]
    modes = [("mid","Fixed midpoint","o","--"),
             ("joint","Learned · periodic","s","-"),
             ("aligned","Learned · event","D","-"),
             ("lottery_periodic","Random · periodic","^",":"),
             ("lottery_aligned","Random · event","v","-.")]
    for ax in (loss,spend):
        ax.set_facecolor("white")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cdd8e2")
        ax.tick_params(colors=slate,length=0,pad=7)
        ax.grid(axis="y",color="#dbe3ec",linewidth=.8)
        ax.set_axisbelow(True)
    for (key,label,marker,style),color in zip(modes,colors):
        row = arms[key]
        p = np.asarray(row["quarter_counts"])[:,1]
        if p.sum()!=512*16 or len(row["offsets"])!=8:
            raise ValueError(key)
        for ax,x,y in [(loss,range(1,9),row["offsets"]),(spend,range(1,5),p/512)]:
            ax.plot(x,y,marker=marker,markersize=6.8,linestyle=style,linewidth=2,
                    markeredgecolor="white",markeredgewidth=.75,color=color,label=label)
    loss.set_title("Loss by original eight-token position",loc="left",fontsize=13,pad=14,color=ink,weight="bold")
    loss.set_xticks(range(1,9))
    loss.set_ylabel("Nats per token",color=slate)
    loss.set_xlabel("Position in the original schedule",color=slate,labelpad=10)
    spend.set_title("Where the full revisions went",loc="left",fontsize=13,pad=14,color=ink,weight="bold")
    spend.set_xticks(range(1,5),["1 to 32","33 to 64","65 to 96","97 to 128"])
    spend.set_ylabel("Mean revisions per prompt",color=slate)
    spend.set_xlabel("Output tokens",color=slate,labelpad=10)
    spend.set_ylim(bottom=-.4)
    handles, labels = loss.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,bbox_to_anchor=(.505,.096),
               frameon=False,fontsize=10,columnspacing=1.1,labelcolor=ink)
    fig.text(.042,.046,"Periodic resets occur every eight outputs. Event resets occur at full revisions. A lower loss is better.",
             color=slate,fontsize=10)
    fig.savefig(output)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    plot(args.source,args.output)
