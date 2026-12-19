"""Sealed, immutable checkpoints and an update replay across real worker processes."""
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from omegaconf import OmegaConf

from unpack import check, read, sha


def seal(file, record):
    """Write once and publish only after the payload has reached disk."""
    part = file.with_suffix(file.suffix + ".pending")
    with part.open("x") as out:
        json.dump(record, out, allow_nan=False, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    check(not file.exists(), f"refusing to replace {file}")
    part.rename(file)
    fd = os.open(file.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def signature(cfg, sources, data):
    settings = OmegaConf.to_container(cfg, resolve=True)
    for key in ("out", "until", "resume"):
        settings.pop(key)
    return dict(settings=settings, sources=sources, stream=data["files"],
                torch=str(torch.__version__), cuda=torch.version.cuda)


def snapshot(out, sig, step, models, opts, curve, history, checked):
    path = out / f"step{step}.pt"
    pending = path.with_suffix(".writing")
    with pending.open("xb") as stream:
        torch.save(dict(signature=sig, step=step, curve=curve, history=history, checked=checked,
                        models={key:m.state_dict() for key,m in models.items()},
                        opts={key:o.state_dict() for key,o in opts.items()},
                        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                        python=random.getstate(), numpy=np.random.get_state()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    checksum = sha(pending)
    check(not path.exists(), "duplicate checkpoint")
    pending.rename(path)
    seal(path.with_suffix(".digest.json"), dict(step=step, sha=checksum, bytes=path.stat().st_size))
    print("checkpoint", step, checksum, flush=True)
    return path


def restore(path, sig, models, opts):
    digest = read(path.with_suffix(".digest.json"))
    check(path.stat().st_size == digest["bytes"] and sha(path) == digest["sha"],
          f"corrupt checkpoint {path}")
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    check(state["signature"] == sig and state["step"] == digest["step"] == state["curve"][-1]["step"],
          "changed stream, source, policy, cursor or configuration")
    check(state["models"].keys() == state["opts"].keys() == models.keys(), "wrong training group")
    for key,m in models.items():
        m.load_state_dict(state["models"][key], strict=True)
        opts[key].load_state_dict(state["opts"][key])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    return state["step"], state["curve"], state["history"], state["checked"]


def sample_state(models, opts, count):
    """Inspect the beginning and end of every parameter and optimizer tensor."""
    values = {}
    for key,model in models.items():
        samples = []
        def add(t):
            t = t.detach().flatten()
            samples.extend((t[:count],t[-count:]))
        steps = []
        for parameter in model.parameters():
            add(parameter)
            for name,val in sorted(opts[key].state.get(parameter,{}).items()):
                if isinstance(val,torch.Tensor):
                    add(val)
                else:
                    steps.append([name,val])
        values[key] = dict(samples=torch.cat(samples).float().cpu(), steps=steps)
    return values


def state_digest(models,opts):
    """Compare every parameter and optimizer tensor at the input of the replay."""
    result = {}
    for key,model in models.items():
        h = hashlib.sha256()
        for name,param in model.named_parameters():
            for field,value in [("parameter",param),*sorted(opts[key].state.get(param,{}).items())]:
                h.update((name+"."+field).encode())
                if torch.is_tensor(value):
                    h.update(str((value.dtype,tuple(value.shape))).encode())
                    h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
                else:
                    h.update(repr(value).encode())
        result[key] = h.hexdigest()
    return result


def witness(out, path, cfg, models, opts, seen, row, rates):
    """Write a reference on first execution, compare on the first resumed step."""
    saved = path.parent / "witness.pt"
    stamp = saved.with_suffix(".digest.json")
    actual = sample_state(models, opts, cfg.replay.sample)
    exact = dict(cursor=row["step"], rates=rates, **seen)
    measures = {k:v for k,v in row.items() if "/" in k}
    if not stamp.exists():
        check(out == path.parent, "missing original witness")
        with saved.open("xb") as f:
            torch.save(dict(actual=actual, exact=exact, measures=measures), f)
            f.flush()
            os.fsync(f.fileno())
        seal(stamp, dict(sha=sha(saved), step=row["step"]))
        return False
    check(sha(saved) == read(stamp)["sha"], "changed replay witness")
    prior = torch.load(saved, map_location="cpu", weights_only=True)
    seal(out/"comparison.json", dict(
        same_input_state=exact["before"]==prior["exact"]["before"],
        same_batch=exact["batch"]==prior["exact"]["batch"],
        values=measures, expected=prior["measures"],
        max_error={k:float((a["samples"]-prior["actual"][k]["samples"]).abs().max())
                   for k,a in actual.items()}))
    check(exact == prior["exact"], "replayed different actions or targets")
    tol = dict(atol=cfg.replay.atol, rtol=cfg.replay.rtol)
    check(measures.keys()==prior["measures"].keys(), "missing replay metric")
    np.testing.assert_allclose(list(measures.values()), [prior["measures"][k] for k in measures], **tol)
    delta = {}
    for key,arm in actual.items():
        before = prior["actual"][key]
        check(before["steps"] == arm["steps"], "optimizer counter drift")
        torch.testing.assert_close(arm["samples"],before["samples"],**tol)
        delta[key] = float((arm["samples"]-before["samples"]).abs().max())
    seal(out/"replay.json",dict(reference=str(saved), step=row["step"], exact=exact, metrics=measures,
                                reference_metrics=prior["measures"], max_state_error=delta))
    print("cold replay matched",row["step"],delta,flush=True)
    return True


def batch_hash(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
