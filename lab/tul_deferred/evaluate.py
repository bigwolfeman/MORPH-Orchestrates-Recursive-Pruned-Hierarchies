"""Score the two trained schedules and compare serial and paired cached generation."""
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb

import score_active as ref
from lab.tul_stores.quality import _arm, _control, _paired, contrast
from lab.tul_stores.train import runtime, metadata, load
from lab.tul_deferred.model import attach, packed
from lab.tul_deferred.train import experiment
from lab.tul_deferred.benchmark import benchmark
from unpack import parent, save, check, read, sha


def actions_for_questions(cfg, model, data):
    ids, positions, labels = ref.depth.cases(data)
    losses, right, previous = [], [], []
    b = cfg.validation.eval_batch
    for i in range(0,len(ids),b):
        x = torch.as_tensor(ids[i:i+b],device=cfg.device)
        q = torch.as_tensor(positions[i:i+b],device=x.device)
        h, actions = packed(model,x)
        rows = torch.arange(len(x),device=x.device)
        idx = rows, q//8-1, q%8
        state = h[idx]
        # Last midpoint whose action was visible at the answer. At offset
        # two this lies before the question, not four tokens into this span.
        prior = (q-4)//8-1
        check(prior.min()>=0, "missing previous midpoint")
        selected = actions[rows,prior]
        if i == 0:
            later = torch.arange(x.size(1),device=x.device)[None] >= q[:,None]
            altered = torch.where(later,(x+87)%model.cfg.vocab_size,x)
            other, alt = packed(model,altered)
            check(torch.equal(state,other[idx]) and torch.equal(selected,alt[rows,prior]),
                  "future query leakage")
        target = x[rows,q]
        loss, word = ref.scores(model,state,target)
        losses.append(loss)
        right.append(word == target)
        previous.append(selected)
    return [torch.cat(items).cpu().numpy().reshape(labels.shape) for items in (losses,right,previous)]


def score(cfg,models,out,wb):
    panels, hashes = ref.depth.fixtures(cfg)
    arrays = _control(cfg,ref,panels,hashes)
    v = cfg.validation
    windows = ref.depth.panel(cfg)
    stats = {"all_active":_arm(cfg,arrays,"all_active")}
    contrasts = {}
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for key, model in models.items():
            if key == "all_active":
                continue
            print("scoring",key,flush=True)
            factors = {}
            for fam in cfg.families:
                name = fam+"_"+key
                ids = panels[fam+"_head_first_16"]
                loss, hits, active = actions_for_questions(cfg,model,ids)
                arrays[name] = loss
                arrays[name+"_ok"] = hits
                arrays[name+"_actions"] = active
                for offset in (2,6):
                    mask = arrays[fam+"_q"]%8 == offset
                    factors[fam+"_edited"+str(offset)] = float(active[mask,1].mean())
            web, choices = [],[]
            skip = v.prefix//8-1
            for i,x in enumerate(windows.split(v.eval_batch)):
                h, mask = packed(model,x)
                if i == 0:
                    alt = x.clone()
                    alt[:,v.prefix+4:] = (alt[:,v.prefix+4:]+87)%model.cfg.vocab_size
                    other, change = packed(model,alt)
                    check(torch.equal(h[:,skip,:5],other[:,skip,:5]) and torch.equal(mask[:,skip],change[:,skip]),
                          "noncausal web policy")
                gold = x[:,v.prefix:].reshape(len(x),-1,8)
                web.append(ref.scores(model,h[:,skip:],gold)[0])
                choices.append(mask[:,skip:])
            arrays["web_"+key] = torch.cat(web).cpu().numpy()
            rates = torch.cat(choices).cpu().numpy()
            arrays["actions_"+key] = rates
            stats[key] = _arm(cfg,arrays,key)
            stats[key]["refresh"] = dict(web=_paired(v,[rates.astype(float).mean(1)]),**factors)
            contrasts[key+"_vs_all_active"] = contrast(cfg,arrays,key)
            wb.log({key+"/web":stats[key]["web"],key+"/edited":stats[key]["edited_accuracy"],
                    key+"/refresh":float(rates.mean())})
            print(key,stats[key]["web"],stats[key]["edited_accuracy"],factors,rates.mean(),flush=True)
    contrasts["triggered_vs_delayed"] = contrast(cfg,arrays,"triggered","delayed")
    with (out/"scores.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    return dict(arms=stats,contrasts=contrasts,sha=sha(out/"scores.npz"),hashes=hashes)


@hydra.main(config_path=".",config_name="deferred",version_base=None)
@torch.no_grad()
def main(cfg):
    keys = runtime(cfg)
    check(cfg.action in ("quality","timing"),"bad evaluation action")
    root,out = Path(cfg.trained),Path(cfg.out)
    training = read(root/"summary.json")
    check(training["complete"] and training["keys"]==keys and training["trained_steps"]==cfg.training.steps
          and training["scored_per_arm"]==cfg.scored and training["data_sha"]==cfg.stream_sha
          and training["sha"]==read(root/"final.digest.json")["sha"],"wrong training run")
    control = Path(cfg.control)/"final.pt"
    check(sha(control)==cfg.control_sha,"wrong baseline")
    match = read(Path(cfg.storage_quality)/"summary.json")
    check(match["complete"] and match["control_replayed"] and match["reference_sha"]==cfg.score_sha
          and match["sha"]==sha(Path(cfg.storage_quality)/"scores.npz"),"missing matched control replay")
    snap = load(root/"final.pt",experiment(cfg))
    check(snap["step"] == cfg.training.steps,"partial checkpoint")
    models = {}
    if cfg.action == "timing":
        base,_ = parent(cfg,"cpu")
        base.load_state_dict(torch.load(control,map_location="cpu",weights_only=False)["model"],strict=True)
        models["all_active"] = base.eval().to(cfg.device)
    for key in keys:
        m,_ = parent(cfg,"cpu")
        m = attach(m,cfg,key)
        m.load_state_dict(snap["arms"][key]["model"],strict=True)
        models[key] = m.eval().to(cfg.device)
    del snap
    info = metadata(cfg,keys)
    info.update(source=experiment(cfg)["files"],training=training,measurement={name:sha(
        Path(__file__).with_name(name)) for name in ("evaluate.py","benchmark.py")})
    save(out/"config.json",info)
    with wandb.init(project=cfg.project,mode="offline",name=out.name,config=info,dir=str(out)) as wb:
        if cfg.action == "quality":
            result = score(cfg,models,out,wb)
        else:
            result = dict(unfiltered=benchmark(cfg,models,out,wb),sha=sha(out/"timings.json"))
        result.update(complete=True,trained_steps=cfg.training.steps,data_sha=cfg.stream_sha,
                      wandb=wb.id,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        save(out/"summary.json",result)
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
