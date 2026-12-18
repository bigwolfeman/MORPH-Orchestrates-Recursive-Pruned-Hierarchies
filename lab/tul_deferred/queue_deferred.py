"""Run the follow-up once all six storage pairs finish, before the same shutdown."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from omegaconf import OmegaConf
from lab.tul_stores.queue_wave import LIMIT, attempts, emit, read, validate
from lab.tul_deferred.benchmark import summarize


def stop(root):
    if time.time()+90 >= LIMIT or (root/"STOP").exists():
        raise SystemExit("Deferred queue stopped at deadline or by operator")


def job(root, action, trained=None):
    guard = root/"guard"
    while True:
        stop(root)
        tag, history = attempts(root,"deferred",action)
        for previous in history:
            status = guard/(previous+".status")
            if status.exists() and read(status)["completed"]:
                validate(root, previous,"deferred", action)
                return previous
        launch = "train" if action=="train" else "evaluate"
        args = ["/usr/bin/python","-B",str(guard/"available.py"),str(guard),tag,"-m",
                "lab.tul_deferred."+launch,"action="+action]
        if trained:
            args.append("trained="+str(root/trained))
        else:
            sealed = [p.with_suffix("").with_suffix(".pt") for old in history
                      for p in (root/old).glob("step*.digest.json")]
            if sealed:
                args.append("resume="+str(max(sealed,key=lambda p:int(p.stem[4:]))))
        emit(tag+" Delayed TUL + Triggered TUL "+args[-1])
        code = subprocess.call(args)
        status = guard/(tag+".status")
        if code == 0:
            result = validate(root,tag,"deferred",action)
            emit(f"{tag} complete W&B {result['wandb']}")
            return tag
        if status.exists() and read(status)["exit_code"] in (143,124):
            emit(tag+" guard interrupted, retaining sealed progress")
            time.sleep(30)
        elif not status.exists() and not (guard/(tag+".pid")).exists() and not (root/tag).exists():
            emit(tag+" waiting for preflight")
            time.sleep(60)
        else:
            raise RuntimeError(f"{tag} failed, code {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--after",required=True,type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(Path(__file__).with_name("deferred.yaml"))
    root, prior = args.root.resolve(),args.after.resolve()
    with (root/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit("Waiting for the full storage wave before deferred execution")
        while True:
            stop(root)
            stop(prior)
            if (prior/"aggregate.json").exists():
                state = read(prior/"aggregate.json")
                if not state["missing"] and len(state["timings"])==6:
                    break
            time.sleep(30)
        train = job(root,"train")
        quality = job(root,"quality",train)
        timing = job(root,"timing",train)
        measured = summarize(cfg,read(root/timing/"timings.json"),root/"guard"/(timing+".host"))
        primary = None
        verdict = "unresolved"
        if measured["kept_sets"]:
            primary = measured["decode"]["delayed_10_percent"]
            if primary[1]>0:
                verdict = "supported"
            elif primary[2]<0:
                verdict = "not supported"
        output = dict(jobs=dict(train=train,quality=quality,timing=timing),
                      quality=read(root/quality/"summary.json"),timing=measured,
                      verdict=verdict,primary=primary)
        tmp = root/"aggregate.next"
        tmp.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
        tmp.replace(root/"aggregate.json")
        emit("Deferred TUL measured. Primary "+verdict)


if __name__=="__main__":
    main()
