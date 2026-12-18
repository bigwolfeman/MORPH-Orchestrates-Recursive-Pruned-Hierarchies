"""Reconstruct the quality and timing contrasts from the local paired records.

Only non-text aggregates go in the research repository. Run on the finished
storage directory. The raw timing samples, log files and ID arrays stay local.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def require(test, note):
    if not test:
        raise ValueError(note)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def near(left, right):
    np.testing.assert_allclose(left,right,rtol=0,atol=1e-10)


def draw(cfg, groups):
    v = cfg["validation"]
    rng = np.random.default_rng(v["bootstrap_seed"])
    sampled = np.zeros(v["draws"])
    for group in groups:
        ix = rng.integers(len(group), size=(len(sampled),len(group)))
        sampled += group[ix].mean(1)
    return [np.mean([g.mean() for g in groups]),*np.quantile(sampled/len(groups),[.025,.975])]


def timing(root, tag, cfg, result, keys):
    guard = (root/"guard"/(tag+".host")).read_text().splitlines()
    pauses = np.array([float(l.split()[0]) for l in guard if l.split()[3]!="active"])
    rows = read(root/tag/"timings.json")
    groups = defaultdict(dict)
    paths = {}
    v = cfg["validation"]
    for row in rows:
        k = row["name"]
        j = row["row"],row["rep"]
        require(k in keys and k not in groups[j],"duplicate request")
        groups[j][k] = row
        trace = row["tokens"],row["ends"]
        require(paths.setdefault((j[0],k),trace)==trace,"varying repeated sample")
        ends = np.array(row["ends"])
        require(len(ends)==row["records"] and row["cyclic_updates"]==len(ends)*6,"bad work count")
        require((ends>0).all() and (np.diff(ends)>0).all() and
                ends.max()<v["prefix"]+v["targets"] and len(row["tokens"])==v["targets"],"bad trace")
        require(row["incremental_records"]==int((ends>v["prefix"]).sum()),"wrong suffix count")
        require(row["ms"]>row["decode"]>0 and row["ms"]>row["first"]>0,"bad latency")
    require(len(groups)==v["samples"]*cfg["repeats"] and len(rows)==len(groups)*len(keys),"missing sets")
    def valid(row):
        a = row["stamp"]-1
        b = row["stamp"]+row["ms"]/1000+1
        return not ((pauses>a)&(pauses<b)).any()
    kept = defaultdict(list)
    for (prompt,rep),items in groups.items():
        if all(valid(r) for r in items.values()):
            kept[prompt].append(rep)
    require(sorted(kept)==result["prompts"] and sum(map(len,kept.values()))==result["kept_sets"],
            "host exclusion mismatch")
    if kept:
        for field in ["ms","first","decode","cache","records","incremental_records","cyclic_updates"]:
            measures = {}
            for name in keys:
                values = np.array([np.median([groups[i,j][name][field] for j in kept[i]]) for i in sorted(kept)])
                near(values.mean(),result[field]["mean"][name])
                measures[name] = values
            for name in keys[1:]:
                near(draw(cfg,[measures["all_active"]-measures[name]]),result[field]["all_active-"+name])
    return len(rows)


def audit(root):
    study = read(root/"aggregate.json")
    require(not study["missing"] and len(study["timings"])==6,"incomplete study")
    arrays = {}
    evidence = {}
    nrequests = 0
    for pair,jobs in study["jobs"].items():
        folders = {k:root/tag for k,tag in jobs.items()}
        info = read(folders["train"]/"config.json")
        cfg = info["settings"]
        keys = cfg["pairs"][pair]
        records = {k:read(path/"summary.json") for k,path in folders.items()}
        for stage,folder in folders.items():
            status = read(root/"guard"/(jobs[stage]+".status"))
            result = records[stage]
            require(status["completed"] and status["exit_code"]==0 and status["wandb"]==result["wandb"],
                    "guard or run ID mismatch")
            require(result["complete"] and result["trained_steps"]==3000 and
                    result["data_sha"]==cfg["stream_sha"],"exposure drift")
            if stage!="train":
                artifact = "scores.npz" if stage=="quality" else "timings.json"
                require(result["sha"]==digest(folder/artifact),"changed results")
                require(read(folder/"config.json")["trained_run"]["sha"]==records["train"]["sha"],
                        "wrong checkpoint")
        require(records["train"]["scored_per_arm"]==23273012,"incorrect targets")
        curve = read(folders["train"]/"curve.json")
        require(curve[-1]["step"]==3000 and np.all(np.diff([0]+[r["step"] for r in curve])>0),
                "incomplete curve")
        gates = read(folders["train"]/"gate.json")
        updates = read(folders["train"]/"updates.json")
        checks = read(folders["timing"]/"checks.json")
        split = {}
        for key in keys:
            require(gates[key]["rel"]<=cfg["training"]["compile_check_tol"] and min(updates[key].values())>0,
                    "gradient mismatch")
            require(checks[key]["fp32"]["max_error"]<cfg["tol"] and not checks[key]["fp32"]["greedy_changes"]
                    and not checks[key]["fp32"]["differing_actions"],"cache parity failure")
            counts = np.array([[r[key+"/split_"+str(n)] for n in range(2,9)] for r in curve])
            require(np.isfinite([r[key+"/ce"] for r in curve]).all(),"nonfinite loss")
            tail = counts[np.array([r["step"] for r in curve])>2500].sum(0)
            split[key] = (tail/tail.sum()).tolist()
        nrequests += timing(root,jobs["timing"],cfg,study["timings"][pair],["all_active",*keys])
        evidence[pair] = dict(ids={k:v["wandb"] for k,v in records.items()},
                digests={k:v["sha"] for k,v in records.items()},gate=gates,updates=updates,
                parity=checks,split_fraction_last_500=split,train_peak_GiB=records["train"]["peak_GiB"],
                pair_tps=records["train"]["pair_tps"],first_step=info["first_step"])
        with np.load(folders["quality"]/"scores.npz",allow_pickle=False) as archive:
            for k in archive.files:
                if k in arrays:
                    np.testing.assert_array_equal(arrays[k],archive[k])
                else:
                    arrays[k]=archive[k]
    for key,row in study["arms"].items():
        near(arrays["web_"+key].astype(float).mean(),row["web"])
        for j,world in enumerate(["clean","edited"]):
            hits = np.stack([arrays[f+"_"+key+"_ok"][:,j] for f in cfg["families"]])
            require(hits.shape==(2,256,2),"unmatched document")
            near(hits.mean(),row[world+"_accuracy"])
    for name,contrasts in study["contrasts"].items():
        a,b = name.split("_vs_")
        v = arrays["web_"+b].astype(float)-arrays["web_"+a]
        near(draw(cfg,[v.mean((1,2))]),contrasts["web_loss_saved"])
        for suffix,field,sign in [("_ok","edited_accuracy_gain",1),("","edited_loss_saved",-1)]:
            diffs = [sign*(arrays[f+"_"+a+suffix][:,1].astype(float)-
                           arrays[f+"_"+b+suffix][:,1]).mean(1) for f in cfg["families"]]
            near(draw(cfg,diffs),contrasts[field])
            for pos in [2,6]:
                near(draw(cfg,[d[arrays[f+"_q"]%8==pos] for d,f in zip(diffs,cfg["families"])]),
                     contrasts[field+"_"+str(pos)])
    study.pop("sources")
    study["audit"] = dict(requests=nrequests,paired_intervals=len(study["contrasts"])*7,
                          trained_arms=len(study["arms"])-1,evidence=evidence)
    return study


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    study = audit(args.root)
    with args.destination.open("x") as f:
        json.dump(study,f,allow_nan=False,indent=2)
        f.write("\n")
    print("Recomputed",study["audit"]["paired_intervals"],"quality intervals and checked",
          study["audit"]["requests"],"requests")
