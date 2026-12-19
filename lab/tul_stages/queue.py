"""Supervise one paired window. A hard stop never waits for checkpoint I/O."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages"
GUARD = RUN / "guard"
LOCK = Path.home() / "morph-scratch/gpu.lock"
MONITOR = Path.home() / ".agents/skills/training-monitor/monitor.py"


def storage():
    """Allow a new attempt on a different volume without moving sealed data."""
    path = Path(os.environ.get("TUL_ATTEMPTS",str(RUN))).resolve(strict=True)
    if not path.is_dir() or not os.access(path,os.W_OK):
        raise RuntimeError(f"no writable attempt storage at {path}")
    return path


def say(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    partial = p.with_suffix(p.suffix+".pending")
    with partial.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    partial.rename(p)


def paused():
    return any((RUN / flag).exists() for flag in ("PAUSE","STOP"))


def kill_owned(worker,reason):
    if worker.poll() is None:
        say("Stopping only our worker",worker.pid,reason)
        os.killpg(worker.pid,signal.SIGTERM)
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid,signal.SIGKILL)
            worker.wait()


def wait_worker(worker):
    """Only an explicit operator stop can terminate an active worker here."""
    while worker.poll() is None:
        if (RUN / "STOP").exists():
            kill_owned(worker, "operator stop")
            return "operator stop"
        time.sleep(.5)
    return None


def latest(pair,until):
    attempts=sorted(RUN.glob(pair+"-det-[0-9]*"))
    for folder in reversed(attempts):
        status=GUARD/(folder.name+".status")
        if status.exists() and read(status)["completed"] and read(folder/"summary.json")["step"]>=until:
            return folder,None
    points = [(int(f.name.split(".")[0][4:]),f) for attempt in attempts
              for f in attempt.glob("step*.digest.json")]
    # For repeated step 32, prefer the latest complete witness.
    if not points:
        return None,None
    step,record=max(points,key=lambda item:(item[0],(item[1].parent/"witness.digest.json").exists(),
                                           item[1].parent.name))
    path=record.with_suffix("").with_suffix(".pt")
    if read(record)["step"]!=step or not path.is_file() or step>until:
        raise RuntimeError("invalid cursor: "+str(record))
    return None,path


def run_one(args,resume,lock):
    tag=args.pair+"-det-"+datetime.now().strftime("%Y%m%d%H%M%S%f")
    out=RUN/tag
    target=storage()/tag
    if target!=out:
        target.mkdir()
        out.symlink_to(target,target_is_directory=True)
        if not out.samefile(target):
            raise RuntimeError("attempt index does not point at the new storage")
        say("new attempt storage",target)
    cfg="stages" if args.pair=="flat" else "tul"
    cmd=[os.environ["TUL_PYTHON"],"-Bu","-m","lab.tul_stages.train","--config-name",cfg,
         "out="+str(out),"until="+str(args.until),"pair="+args.pair]
    if resume:
        cmd.append("resume="+str(resume))
    log=GUARD/(tag+".log")
    say("starting",tag,"from",resume)
    with log.open("x") as stream, (GUARD/(tag+".monitor")).open("x") as watch:
        worker=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,
                                pass_fds=(lock.fileno(),))
        try:
            write(GUARD/(tag+".pid.json"),dict(pid=worker.pid,argv=cmd))
            monitor=subprocess.Popen(["/usr/bin/python",str(MONITOR),"--pid",str(worker.pid),
                    "--log-file",str(log),"--pattern","^__DONE__$",
                    "--error-pattern","Traceback |non-finite loss|CUDA out of memory",
                    "--notify-file",str(GUARD/(tag+".watcher.json")),"--poll-interval","5"],
                    stdout=watch,stderr=subprocess.STDOUT)
            reason=wait_worker(worker)
        finally:
            kill_owned(worker,"supervisor exiting")
        code=worker.wait()
        try:
            monitor.wait(timeout=12)
        except subprocess.TimeoutExpired:
            monitor.terminate()
            monitor.wait(timeout=5)
            say("monitor exceeded exit timeout",tag)
    status=dict(exit_code=code,completed=False,reason=reason,tag=tag)
    if code==0:
        result=read(out/"summary.json")
        if not (result["complete"] and result["step"]==args.until and result["wandb"]
                and Path(result["checkpoint"]).exists() and result["replay"]
                and str(args.until) in result["history"]):
            raise RuntimeError("incomplete final step")
        status.update(completed=True,wandb=result["wandb"])
    write(GUARD/(tag+".status"),status)
    say(status)
    return code,reason


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair",choices=["flat","primary","controls"])
    p.add_argument("--until",type=int,choices=[12000,24000,48000],default=12000)
    args=p.parse_args()
    GUARD.mkdir(exist_ok=True,parents=True)
    if not MONITOR.is_file() or os.sched_getaffinity(0)!={0}:
        raise RuntimeError("missing monitor or CPU pin")
    with (RUN/"dispatch.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not paused():
            done,resume=latest(args.pair,args.until)
            if done:
                say("already complete",done)
                return
            if not read(RUN/"mixed/summary.json")["complete"]:
                raise ValueError("incomplete training data")
            with LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if paused():
                    break
                if shutil.disk_usage(storage()).free < 64*1024**3:
                    raise RuntimeError("insufficient space for immutable snapshots")
                code,reason=run_one(args,resume,lock)
            if code==0:
                return
            if code==76 or paused():
                break
            if code==75:
                say("re-entering in a fresh process for optimizer replay")
            else:
                raise SystemExit(f"worker failed with code {code}, inspect the latest log")
        say("paused by operator")


if __name__ == "__main__":
    main()
