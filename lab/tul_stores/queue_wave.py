"""Dispatch the preregistered pairs through the existing lock and UPS supervisor.

The supplied artifact directory must contain a site-configured guard/ directory.
Nothing here can launch the model directly. Reentry accepts only completed
outputs checked against their digest or matching, sealed restart points.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf


ZONE = ZoneInfo("America/Chicago")
LIMIT = datetime.datetime(2026, 12, 18, 15, 30, tzinfo=ZONE).timestamp()
CFG = OmegaConf.load(Path(__file__).with_name("wave.yaml"))


def read(path):
    return json.loads(path.read_text())


def emit(text):
    print(datetime.datetime.now(ZONE).isoformat(timespec="seconds"), text, flush=True)


def validate(root, tag, pair, action):
    job = root/tag
    summary = read(job/"summary.json")
    config = read(job/"config.json")["settings"]
    status = read(root/"guard"/(tag+".status"))
    if (not status["completed"] or status["exit_code"] or not summary["complete"]
            or status["wandb"] != summary["wandb"] or summary["data_sha"] != CFG.stream_sha
            or summary["trained_steps"] != CFG.training.steps or config["pair"] != pair
            or config["action"] != action):
        raise ValueError("invalid completed run "+tag)
    artifact = dict(train="final.pt", quality="scores.npz", timing="timings.json")[action]
    with (job/artifact).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != summary["sha"]:
            raise ValueError("artifact changed "+tag)
    return summary


def attempts(root, pair, action):
    prefix = pair+"-"+action
    number = 1
    previous = []
    while True:
        tag = prefix+(str(number) if number>1 else "")
        guard = root/"guard"
        if not (root/tag).exists() and not list(guard.glob(tag+".*")):
            return tag, previous
        previous.append(tag)
        number += 1


def run(root, pair, action, trained=None):
    guard = root/"guard"
    while True:
        tag, previous = attempts(root, pair, action)
        for old in previous:
            result = guard/(old+".status")
            if result.is_file() and read(result)["completed"]:
                validate(root, old, pair, action)
                return old
        if time.time()+90 >= LIMIT or (root/"STOP").exists():
            raise SystemExit("Queue stopped ahead of deadline or by operator")
        args = ["/usr/bin/python","-B",str(guard/"available.py"),str(guard),tag,"-m",
                "lab.tul_stores."+("train" if action=="train" else "evaluate"),
                "pair="+pair,"action="+action]
        if trained:
            args.append("trained="+str(root/trained))
        else:
            checkpoints = [f.with_suffix("").with_suffix(".pt") for name in previous
                           for f in (root/name).glob("step*.digest.json")]
            if checkpoints:
                last = max(checkpoints,key=lambda p:int(p.stem[4:]))
                args.append("resume="+str(last))
        names = " + ".join(CFG.variants[key].name for key in CFG.pairs[pair])
        emit(f"{tag} {names} {args[-1]}")
        code = subprocess.call(args)
        status = guard/(tag+".status")
        if not code:
            summary = validate(root, tag, pair, action)
            emit(f"{tag} complete W&B {summary['wandb']}")
            return tag
        if status.exists() and read(status)["exit_code"] in (143,124) and (guard/(tag+".host")).exists():
            emit(f"{tag} interrupted, preserving outputs. Recheck for a quiet host before resuming.")
            time.sleep(30)
            continue
        if not status.exists() and not (guard/(tag+".pid")).exists() and not (root/tag).exists():
            emit(f"{tag} no worker started, waiting for the guard")
            time.sleep(60)
            continue
        raise RuntimeError(f"{tag} failed with {code}. Inspect guard logs.")


def report(root, jobs):
    from lab.tul_stores.quality import aggregate
    from lab.tul_stores.benchmark import summarize
    result = aggregate(CFG, [root/x["quality"] for x in jobs.values()])
    result["jobs"] = jobs
    result["timings"] = {k:summarize(CFG, read(root/j["timing"]/"timings.json"),
                                    root/"guard"/(j["timing"]+".host"))
                         for k,j in jobs.items() if "timing" in j}
    tmp = root/"aggregate.next"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    tmp.replace(root/"aggregate.json")
    emit(str(result["primary"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--join", help="Wait for a supervised first training already in progress")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.join:
            if not (root/"guard"/(args.join+".pid")).exists():
                raise RuntimeError("unknown initial worker")
            while not (root/"guard"/(args.join+".status")).exists():
                if time.time() >= LIMIT:
                    raise SystemExit("Deadline")
                time.sleep(5)
            code = read(root/"guard"/(args.join+".status"))["exit_code"]
            if code not in (0,143,124):
                raise RuntimeError(f"{args.join} failed with {code}")
        jobs = {}
        for pair in CFG.pairs:
            item = jobs[pair] = {}
            item["train"] = run(root, pair, "train")
            item["quality"] = run(root, pair, "quality", item["train"])
            report(root,jobs)
            item["timing"] = run(root, pair, "timing", item["train"])
            report(root,jobs)
        emit("All requested pairs and measurements complete")


if __name__ == "__main__":
    main()
