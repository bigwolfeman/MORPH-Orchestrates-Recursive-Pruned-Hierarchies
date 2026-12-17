"""Plot held-out TUL counterfactuals from the two aggregate summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(web, depth, target):
    first = json.loads(web.read_text())
    second = json.loads(depth.read_text())
    fig,(left,right) = plt.subplots(1,2,figsize=(13.4,6.2),dpi=150)
    fig.subplots_adjust(top=.74,bottom=.26,left=.08,right=.965,wspace=.29)
    ink,sub,blue,orange = "#152f43","#405c71","#0867a9","#b55004"
    fig.patch.set_facecolor("#f6f9fc")
    fig.text(.044,.91,"When does the decoder need another pass?",color=ink,fontsize=20,weight="bold")
    fig.text(.045,.85,"Same weights and cyclic work throughout. Only the decoder input or the memory available to later reads changes.",
             fontsize=11,color=sub)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=sub,length=0,pad=7)
        ax.grid(axis="y",color="#e0e9f0")
        ax.set_axisbelow(True)
    left.set_title("Value of revising on held-out text",loc="left",fontsize=13,pad=15,color=ink,weight="bold")
    values = [r["gain"] for r in first["js"]["hold"]["quartiles"]]
    bars = left.bar(range(4),values,color=["#719dbb"]*2+[blue]*2,width=.64)
    left.bar_label(bars,fmt="%.3f",padding=5,color=ink,fontsize=11)
    left.set_xticks(range(4),["Lowest","Second","Third","Highest"])
    left.set_ylim(0,max(values)*1.28)
    left.set_xlabel("Disagreement before token five",color=sub,labelpad=10)
    left.set_ylabel("Nats saved per late token, six vs hold",color=sub)
    right.set_title("Edited 16-hop answer accuracy",loc="left",fontsize=13,pad=15,color=ink,weight="bold")
    for path,prefix,color,fmt,label in [
            ("edited6","read",blue,"o-","Decoder readout, offset 6"),
            ("edited2","publish",orange,"s--","Public memory, offset 2")]:
        stats = second["detail"][path]
        points = []
        for key in [prefix+str(i) for i in range(1,6)]+["full"]:
            points.append(100*np.mean([t[key]["correct"]/t[key]["targets"] for t in stats.values()]))
        right.plot(range(1,7),points,fmt,lw=2.4,color=color,label=label,ms=7)
    right.set_xticks(range(1,7))
    right.set_xlim(.77,6.23)
    right.set_ylim(-4,104)
    right.set_yticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    right.set_xlabel("Last pass visible to the indicated path",color=sub,labelpad=10)
    right.legend(loc="upper center",bbox_to_anchor=(.49,-.22),ncol=2,frameon=False,fontsize=9,labelcolor=ink)
    fig.text(.045,.045,"Left uses 6,144 spans. Right weights chains and aliases equally. Answer positions differ. Neither curve measures runtime.",
             fontsize=10,color=sub)
    fig.savefig(target)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("web","depth","target"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    draw(args.web,args.depth,args.target)
