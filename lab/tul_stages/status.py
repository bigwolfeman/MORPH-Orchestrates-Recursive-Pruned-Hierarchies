"""Read only sealed results and completed log lines. Never acquire the GPU."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from lab.tul_stages.queue import RUN, GUARD, latest, paused, read, say


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def verify(pair):
    folder,_ = latest(pair,12000)
    if not folder:
        raise RuntimeError(f"{pair} incomplete, inspect {RUN}/queue.log")
    result=read(folder/"summary.json")
    status=read(GUARD/(folder.name+".status"))
    stream=read(RUN/"mixed/summary.json")
    if not (result["complete"] and result["wandb"] == status["wandb"] and status["exit_code"]==0
            and result["data_sha"] == stream["data_sha"] and result["step"]==12000
            and result["web_scored"]==73152000 and result["keys"] ==
            read(folder/"config.json")["settings"]["pairs"][pair]):
        raise ValueError(f"{pair} training lineage changed")
    for i in (0,3000,6000,12000):
        stage=result["history"][str(i)]
        summary=Path(stage["folder"])/"summary.json"
        item=read(summary)
        if not (item["complete"] and digest(summary)==stage["sha"] and
                digest(summary.parent/"scores.npz")==item["sha"] and item["quality_step"]==i
                and item["stream_sha"]==stream["data_sha"]):
            raise ValueError(f"{pair} invalid evidence at {i}")
    checkpoint=Path(result["checkpoint"])
    marker=read(checkpoint.with_suffix(".digest.json"))
    replay=result["replay"]
    if not (digest(Path(replay["path"]))==replay["sha"] and
            marker["step"]==12000 and digest(checkpoint)==marker["sha"]):
        raise ValueError(f"{pair} invalid final checkpoint or replay")
    say(pair,folder.name,"passed completion, checkpoint and score checks")


def show():
    print("Stop markers:",[flag for flag in ("PAUSE","STOP") if (RUN/flag).exists()])
    if (RUN/"queue.log").exists():
        for line in (RUN/"queue.log").read_text().splitlines()[-3:]:
            print(line[:300])
    for pair in ("flat","primary","controls"):
        jobs=sorted(RUN.glob(pair+"-det-[0-9]*"))
        if not jobs:
            continue
        folder=jobs[-1]
        print(folder.name, "attempts",len(jobs))
        file=folder/"metrics.jsonl"
        if file.exists():
            rows=file.read_text().splitlines(keepends=True)
            if rows and rows[-1].endswith("\n"):
                row=json.loads(rows[-1])
                print("latest update",row["step"],"training web loss",
                      {k:v for k,v in row.items() if k.endswith("/web_ce")})
        done,latest_file=latest(pair,12000)
        if done:
            print("completed",done.name,read(done/"summary.json")["wandb"])
        elif latest_file:
            print("latest sealed checkpoint",latest_file.name)
        for job in jobs:
            for f in sorted(job.glob("at*/summary.json"),key=lambda p:int(p.parent.name[2:])):
                score=read(f)
                if score["complete"]:
                    print("evaluated",score["quality_step"],
                          {k:(round(a["web"],5),round(a["edited_accuracy"],4))
                           for k,a in score["arms"].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-flat",action="store_true")
    parser.add_argument("--require-flat",action="store_true")
    parser.add_argument("--verify",choices=["primary","flat","controls"])
    args=parser.parse_args()
    if args.wait_flat:
        say("Waiting for Flat14 dispatcher to release its lease")
        with (RUN/"dispatch.lock").open("r") as lease:
            while not paused():
                try:
                    fcntl.flock(lease,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(10)
    elif args.require_flat or args.verify:
        verify(args.verify or "flat")
    else:
        show()
