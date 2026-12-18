"""Run a paired extension after the scheduled graph comparison, with a bounded runtime."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf
from lab.tul_stores.queue_wave import LIMIT, attempts, emit, read


def main(root, prior):
    guard = root/"guard"
    cfg = OmegaConf.load(Path(__file__).with_name("long.yaml"))
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit("Waiting for graph and fresh-stream evidence")
        while time.time()+90<LIMIT and not any((r/"STOP").exists() for r in (root,prior)):
            source = Path(cfg.stream)/"summary.json"
            if not ((prior/"aggregate.json").exists() and source.exists()):
                time.sleep(20)
                continue
            if not read(source)["complete"] or not read(prior/"aggregate.json")["complete"]:
                raise RuntimeError("invalid job completion")
            tag, history = attempts(root,"grouping","train")
            args = ["/usr/bin/python","-B",str(guard/"available.py"),str(guard),tag,
                    "-m","lab.tul_long.train"]
            for old in history:
                marker = guard/(old+".status")
                if marker.exists() and read(marker)["completed"]:
                    emit("Completed "+old)
                    return
            points = [p.with_suffix("").with_suffix(".pt") for old in history
                      for p in (root/old).glob("step*.digest.json")]
            if points:
                last = max(points,key=lambda p:int(p.stem[4:]))
                args.append("resume="+str(last))
            emit("Starting "+tag+" "+args[-1])
            code = subprocess.call(args)
            status = guard/(tag+".status")
            if not code:
                run = read(root/tag/"summary.json")
                if not (run["complete"] and run["wandb"]==read(status)["wandb"] and run["total_steps"]==12000):
                    raise ValueError("incomplete pair")
                emit("Longer training completed "+tag)
                return
            if status.exists() and read(status)["exit_code"] in (143,124):
                emit("Interrupted by host guard, keeping full updates")
            elif not status.exists() and not (guard/(tag+".pid")).exists() and not (root/tag).exists():
                emit("Waiting for preflight")
            else:
                raise RuntimeError(f"read {tag}.log for failure, code {code}")
            time.sleep(30)
        raise SystemExit("Deadline or operator stop")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
