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
import sys
import time
import psutil

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages"
GUARD = RUN / "guard"
LOCK = Path.home() / "morph-scratch/gpu.lock"
MONITOR = Path.home() / ".agents/skills/training-monitor/monitor.py"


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


def sample(seconds):
    # Job and monitor share CPU 0. Everything else competes for UPS headroom.
    other = sum(psutil.cpu_percent(interval=seconds,percpu=True)[1:])/100
    blockers = []
    for p in psutil.process_iter(["name"]):
        name = (p.info["name"] or "").lower()
        if name in ("cargo","rustc","rust-lld","wow.exe","wowclassic.exe","wowclassic_t.exe"):
            blockers.append(p.pid)
    return other,blockers


def smi(query):
    return subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"],
                                   timeout=5,text=True).splitlines()


def gpu():
    rows = smi("--query-gpu=memory.free,utilization.gpu,power.draw")
    if len(rows)!=1:
        raise RuntimeError("expected only the local GPU")
    return tuple(map(float,rows[0].split(",")))


def competing(worker=None):
    processes=[]
    for line in smi("--query-compute-apps=pid,used_memory"):
        pid,mem = map(int,line.split(","))
        if pid != worker and mem>512:
            processes.append(pid)
    return processes


def paused():
    return any((RUN / flag).exists() for flag in ("PAUSE","STOP"))


def prepare():
    consecutive = 0
    last = 0
    while not paused():
        if not (RUN/"mixed/summary.json").exists():
            if time.monotonic()-last>120:
                say("Waiting for sealed training and evaluation data")
                last = time.monotonic()
            time.sleep(5)
            continue
        if not read(RUN/"mixed/summary.json")["complete"]:
            raise ValueError("invalid data")
        c,blockers=sample(2)
        free,util,watts=gpu()
        competitors=competing()
        safe = not blockers and not competitors and c<1.35 and free>=21000 and util<35 and watts<180
        consecutive = consecutive+1 if safe else 0
        if time.monotonic()-last>90 or consecutive>=6:
            say("preflight",consecutive,"other CPU",round(c,2),"blockers",blockers,
                "GPU jobs",competitors,"free MiB",free,"util",util,"watts",watts)
            last=time.monotonic()
        if consecutive>=6:
            return True
    return False


def kill_owned(worker,reason):
    if worker.poll() is None:
        say("Stopping only our worker",worker.pid,reason)
        # A stopped process needs SIGCONT for pending SIGTERM to take effect.
        os.killpg(worker.pid,signal.SIGTERM)
        os.killpg(worker.pid,signal.SIGCONT)
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid,signal.SIGKILL)
            worker.wait()


def guard(worker,path):
    quiet=0
    suspended=None
    next_gpu=0.
    with path.open("x",buffering=1) as host:
        while worker.poll() is None:
            c,blockers=sample(.5)
            if worker.poll() is not None:
                break
            now=time.time()
            status="active"
            reason=None
            if now>=next_gpu:
                rivals=competing(worker.pid)
                next_gpu=now+3
                if rivals:
                    reason=f"another compute job {rivals}"
            high=c>=5
            if high and suspended is not None and psutil.Process(worker.pid).status()==psutil.STATUS_STOPPED:
                # As in the previous guard, only a confirmed idle device
                # and suspended worker can wait through an external spike.
                _,util,watts=gpu()
                if watts<180 and util<35:
                    high=False
                    quiet=0
            if blockers or high or (RUN/"STOP").exists():
                reason=f"operator stop or conflicting work, cores {c}, pids {blockers}"
            if reason:
                host.write(f"{now:.3f} {c:.2f} {blockers} hard-stop\n")
                kill_owned(worker,reason)
                return reason
            if suspended is None:
                if c>1.55:
                    worker.send_signal(signal.SIGSTOP)
                    suspended=now
                    quiet=0
                    status="pause"
            else:
                quiet=quiet+1 if c<1.25 else 0
                status="waiting"
                if now-suspended>1.4:
                    free,util,watts=gpu()
                    status=f"waiting {util} {watts}"
                    if watts>180 or now-suspended>1800:
                        host.write(f"{now:.3f} {c:.2f} {blockers} hard-stop {watts}\n")
                        kill_owned(worker,"suspension did not clear power or load")
                        return "suspension limit"
                    if quiet>=8 and util<35:
                        worker.send_signal(signal.SIGCONT)
                        status="continue"
                        suspended=None
            host.write(f"{now:.3f} {c:.2f} {blockers} {status}\n")
    return None


def latest(pair,until):
    attempts=sorted(RUN.glob(pair+"-[0-9]*"))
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
    tag=args.pair+"-"+datetime.now().strftime("%Y%m%d%H%M%S%f")
    out=RUN/tag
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
            reason=guard(worker,GUARD/(tag+".host"))
        finally:
            kill_owned(worker,"guard exiting")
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
            if not prepare():
                break
            with LOCK.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if paused():
                    break
                if shutil.disk_usage(RUN).free < 64*1024**3:
                    raise RuntimeError("insufficient space for immutable snapshots")
                code,reason=run_one(args,resume,lock)
            if code==0:
                return
            if code==76 or paused():
                break
            if code==75:
                say("re-entering in a fresh process for optimizer replay")
            elif reason:
                say("host interruption, waiting for preflight")
                time.sleep(30)
            else:
                raise SystemExit(f"worker failed with code {code}, inspect the latest log")
        say("paused by operator")


if __name__ == "__main__":
    main()
