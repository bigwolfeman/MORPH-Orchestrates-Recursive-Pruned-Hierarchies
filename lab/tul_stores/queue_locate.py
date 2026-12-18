"""Dispatch the preregistered localization test after both training waves."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from lab.tul_stores.queue_wave import LIMIT, attempts, read, emit


def main(root, prior):
    guard = root/"guard"
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit("Waiting for the full training comparisons")
        while time.time()+90 < LIMIT and not any((d/"STOP").exists() for d in (root,prior)):
            if not (prior/"aggregate.json").exists():
                time.sleep(60)
                continue
            tag, old = attempts(root,"location","evaluation")
            for run in old:
                status = guard/(run+".status")
                if status.exists() and read(status)["completed"]:
                    if not read(root/run/"summary.json")["complete"]:
                        raise ValueError("inconsistent completion")
                    emit("Already completed "+run)
                    return
            emit("Starting "+tag)
            code = subprocess.call(["/usr/bin/python","-B",str(guard/"available.py"),str(guard),
                                    tag,"-m","lab.tul_stores.locate"])
            status = guard/(tag+".status")
            if code == 0:
                check = read(status)
                result = read(root/tag/"summary.json")
                if not (check["completed"] and result["complete"] and check["wandb"]==result["wandb"]):
                    raise ValueError("incomplete results")
                emit(str(result["primary"]))
                return
            if status.exists() and read(status)["exit_code"] in (124,143):
                emit("Guard interruption")
            elif not status.exists() and not (guard/(tag+".pid")).exists() and not (root/tag).exists():
                emit("Guard preflight did not launch")
            else:
                raise RuntimeError("evaluation failed "+tag)
            time.sleep(60)
        raise SystemExit("Deadline or operator stop")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
