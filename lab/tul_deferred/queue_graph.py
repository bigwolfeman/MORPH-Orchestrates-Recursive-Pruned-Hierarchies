"""Only run graph costs after the previously scheduled comparisons release the GPU."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf
from lab.tul_stores.queue_wave import attempts, emit, read, LIMIT


def run(root, prior):
    while time.time()+90 < LIMIT and not any((d/"STOP").exists() for d in (root,prior)):
        if not any(read(status)["completed"] for status in (prior/"guard").glob("location-evaluation*.status")
                   if status.stat().st_size):
            time.sleep(60)
            continue
        tag, old = attempts(root,"sampled","graph")
        guard = root/"guard"
        for candidate in old:
            status = guard/(candidate+".status")
            if status.exists() and read(status)["completed"]:
                return candidate
        emit("Starting matched full-vocabulary graph generation "+tag)
        code = subprocess.call(["/usr/bin/python","-B",str(guard/"available.py"),str(guard),
                                tag,"-m","lab.tul_deferred.graph_cost"])
        status = guard/(tag+".status")
        if not code:
            return tag
        if status.exists() and read(status)["exit_code"] in (143,124):
            emit("Guard interrupted a request panel")
        elif not status.exists() and not (guard/(tag+".pid")).exists() and not (root/tag).exists():
            emit("Guard did not start a worker")
        else:
            raise RuntimeError("inspect the graph measurement log: "+tag)
        time.sleep(60)
    raise SystemExit("Deadline or operator stop")


def main(root, prior):
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit("Waiting for the scheduled localization test")
        tag = run(root,prior)
        from lab.tul_deferred.graph_cost import summarize
        folder = root/tag
        summary = read(folder/"summary.json")
        cfg = OmegaConf.create(read(folder/"config.json")["settings"])
        status = read(root/"guard"/(tag+".status"))
        if not (status["completed"] and summary["complete"] and status["wandb"]==summary["wandb"]):
            raise ValueError("incomplete job")
        for file,digest in [("timings.json",summary["sha"]),("flat_scores.npz",summary["quality"]["sha"])]:
            with (folder/file).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                    raise ValueError("artifact drift: "+file)
        timing = summarize(cfg,read(folder/"timings.json"),root/"guard"/(tag+".host"))
        primary = timing["256"].get("decode",{}).get("triggered_margin")
        verdict = "unresolved"
        if primary is not None:
            if primary[1]>0:
                verdict = "supported"
            elif primary[2]<0:
                verdict = "not supported"
        final = dict(job=tag,verdict=verdict,primary=primary,timing=timing,**summary)
        part = root/"aggregate.next"
        part.write_text(json.dumps(final,allow_nan=False,indent=2)+"\n")
        part.replace(root/"aggregate.json")
        emit(str(primary)+" "+verdict)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
