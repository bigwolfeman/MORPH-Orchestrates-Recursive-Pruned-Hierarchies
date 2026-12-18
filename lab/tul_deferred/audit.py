"""Check signed latency margins, measured call counts and downstream paired changes."""
import argparse
import json
from pathlib import Path
import numpy as np

from lab.tul_stores.audit import read, digest, draw, require, near


def compare_time(folder, tag, cfg, summary, size, graph):
    rows = [r for r in read(folder/tag/"timings.json") if r.get("n",128)==size]
    index = {(r["row"],r["rep"],r["name"]):r for r in rows}
    names = sorted({r["name"] for r in rows})
    require(len(index)==len(rows)==180 and len(names)==5, "request count")
    for (i,j,k),r in index.items():
        actions = "actions" if graph else "mask"
        for field in ("tokens",actions):
            require(index[i,0,k][field]==r[field],"unstable warm sample")
        require(len(r["tokens"])==size and r["ms"]>0 and r["decode"]>0,"missing tokens or time")
        if graph:
            require(r["consumed"]==(768+size-1 if k=="flat14" else (768+size)//4-1),"terminal cache")
        else:
            pairs = sum(not z for z in r["mask"][:-1]) if k.endswith("_paired") else 0
            require(r["incremental_records"]==31 and r["incremental_updates"]==186
                    and r["calls"]==186-5*pairs and r["pairs"]==pairs,"unpaid compute")
    lines = (folder/"guard"/(tag+".host")).read_text().splitlines()
    pauses = [float(l.split()[0]) for l in lines if l.split()[3]!="active"]
    kept = {}
    for i in range(12):
        for rep in range(3):
            batch = [index[i,rep,k] for k in names]
            clean = all(not any(r["stamp"]-1 <= p <= r["stamp"]+1+r["ms"]/1000 for p in pauses) for r in batch)
            if clean:
                kept.setdefault(i,[]).append(rep)
    require(list(kept)==summary["prompts"] and sum(map(len,kept.values()))==summary["kept_sets"],"host mismatch")
    if not kept:
        return len(rows)
    for metric in ("first","ms","decode","cache"):
        values = {}
        for k in names:
            values[k]=np.array([np.median([index[i,j,k][metric] for j in kept[i]]) for i in kept])
            near(values[k].mean(),summary[metric]["mean"][k])
        if graph:
            for name in names:
                if name != "flat14":
                    near(draw(cfg,[values["flat14"]-values[name]]),summary[metric]["flat14-"+name])
            if metric == "ms":
                near(draw(cfg,[values["triggered_paired"]-1.1*values["flat14"]]),summary[metric]["request_margin"])
        if metric=="decode":
            anchor = "flat14" if graph else "all_active"
            for lead,trail,ratio,key in [
                (anchor,"triggered_paired",.95,"triggered_margin" if graph else "triggered_5_percent"),
                ("delayed_serial","delayed_paired",.9,"delayed_margin" if graph else "delayed_10_percent")]:
                near(draw(cfg,[ratio*values[lead]-values[trail]]),summary[metric][key])
                delta = draw(cfg, [values[lead]-values[trail]])
                if graph and lead == "delayed_serial":
                    # Graph reports store raw contrasts against Flat14 only.
                    near(delta[0],summary[metric]["flat14-"+trail][0]-summary[metric]["flat14-"+lead][0])
                    summary[metric][lead+"-"+trail] = delta
                else:
                    near(delta,summary[metric][lead+"-"+trail])
    if graph:
        summary["pairs_ms"] = [
            dict(prompt=i, repetition=j, kept=j in kept.get(i, []),
                 decode={k:index[i,j,k]["decode"] for k in names},
                 request={k:index[i,j,k]["ms"] for k in names})
            for i in range(12) for j in range(3)]
    return len(rows)


def audit(root,graph=False):
    data=read(root/"aggregate.json")
    quality=data["quality"]
    if graph:
        tag=data["job"]
        source=root/tag/"flat_scores.npz"
        rows=read(root/tag/"timings.json")
        head={(r["row"],r["name"]):r for r in rows if r["n"]==128}
        for r in rows:
            if r["n"]==256:
                previous=head[r["row"],r["name"]]
                for key in ("tokens","actions"):
                    require(r[key][:len(previous[key])]==previous[key],"horizon changed sample")
        for size in (128,256):
            cfg=read(root/tag/"config.json")["settings"]
            compare_time(root,tag,cfg,data["timing"][str(size)],size,True)
        parent=Path(cfg["deferred_root"])
        with np.load(parent/read(parent/"aggregate.json")["jobs"]["quality"]/"scores.npz",allow_pickle=False) as z:
            arrays=dict(z)
    else:
        tag=data["jobs"]["timing"]
        cfg=read(root/tag/"config.json")["settings"]
        source=root/data["jobs"]["quality"]/"scores.npz"
        compare_time(root,tag,cfg,data["timing"],128,False)
        arrays={}
        training=root/data["jobs"]["train"]
        data["training"]=read(training/"summary.json")
        data["gradient_check"]=read(training/"gate.json")
        data["updates"]=read(training/"updates.json")
        data["checks"]=read(root/tag/"checks.json")
        for k,v in data["jobs"].items():
            status=read(root/"guard"/(v+".status"))
            meta=read(root/v/"summary.json")
            require(status["completed"] and status["exit_code"]==0 and status["wandb"]==meta["wandb"]
                    and meta["trained_steps"]==3000, "job incomplete")
    require(quality["sha"]==digest(source),"quality archive drift")
    marker=read(root/"guard"/(tag+".status"))
    timing=read(root/tag/"summary.json")
    require(marker["completed"] and marker["exit_code"]==0 and marker["wandb"]==timing["wandb"]
            and digest(root/tag/"timings.json")==timing["sha"],"timing archive drift")
    data["timing_run"]=dict(sha=timing["sha"],wandb=timing["wandb"])
    with np.load(source,allow_pickle=False) as z:
        for k,v in z.items():
            if k in arrays:
                np.testing.assert_array_equal(v,arrays[k])
            arrays[k]=v
    for k,s in quality["arms"].items():
        near(arrays["web_"+k].astype(float).mean(),s["web"])
        near(np.mean([arrays[f+"_"+k+"_ok"][:,1] for f in ("chain","alias")]),s["edited_accuracy"])
    for k,s in quality["contrasts"].items():
        a,b=k.split("_vs_")
        near(draw(cfg,[(arrays["web_"+b].astype(float)-arrays["web_"+a]).mean((1,2))]),s["web_loss_saved"])
        changes=[(arrays[f+"_"+a+"_ok"][:,1].astype(float)-arrays[f+"_"+b+"_ok"][:,1]).mean(1)
                 for f in ("chain","alias")]
        near(draw(cfg,changes),s["edited_accuracy_gain"])
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--graph",action="store_true")
    args=p.parse_args()
    data=audit(args.root,args.graph)
    with args.output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Audited",360 if args.graph else 180,"requests and",len(data["quality"]["arms"]),"quality arms")
