"""Localize grouping damage while replaying actual frozen schedule decisions."""
from pathlib import Path
import gc

import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

import score_active as ref
from unpack import check, read, save, sha
from lab.tul_stores.model import hidden, split_points
from lab.tul_stores.train import build, load, runtime, signature
from lab.tul_stores.quality import _paired


def source(cfg, state, pair, key):
    root = Path(cfg.storage_root)
    train = root/state["jobs"][pair]["train"]
    scores = root/state["jobs"][pair]["quality"]
    settings = OmegaConf.create(read(train/"config.json")["settings"])
    check(settings.pair == pair and key in settings.pairs[pair] and settings.stream_sha == cfg.stream_sha
          and settings.parent_sha == cfg.parent_sha and settings.seed == cfg.seed, "training mismatch")
    training, panel = (read(p/"summary.json") for p in (train, scores))
    check(training["complete"] and panel["complete"] and training["trained_steps"] == cfg.training.steps
          and panel["trained_steps"] == cfg.training.steps, "missing exposure")
    check(training["sha"] == read(train/"final.digest.json")["sha"] and
          panel["sha"] == state["sources"][str(scores)] == sha(scores/"scores.npz"), "source drift")
    checkpoint = load(train/"final.pt", signature(settings))
    model = build(settings, key)
    model.load_state_dict(checkpoint["models"][key], strict=True)
    return model.eval(), scores, training


def assay(cfg, model, key, family, data, previous):
    words, answer, labels = ref.depth.cases(data)
    draws = previous["document_draws"].repeat(4,axis=0)
    check(len(draws)==len(words) and draws.shape[1]*8==words.shape[1], "row layout")
    pieces = {}
    width = cfg.validation.eval_batch
    for i in range(0, len(words), width):
        x = torch.as_tensor(words[i:i+width],device=cfg.device)
        q = torch.as_tensor(answer[i:i+width],device=x.device,dtype=torch.long)
        natural = torch.as_tensor(draws[i:i+width],device=x.device)
        query = q-6
        position = torch.as_tensor(np.repeat(data["position"],4)[i:i+width],device=x.device)
        check(torch.equal(query,position*4), "wrong question onset")
        block = torch.arange(natural.size(1),device=x.device)[None]
        earlier = block < (query//8)[:,None]
        visible = block <= (q//8)[:,None]
        row = torch.arange(len(x),device=x.device)
        ix = row, q//8-1, q%8
        splits = lambda ids,u:split_points(model,model.encoder(model.embed(ids))[1],u)[0]
        base = splits(x,natural)
        force = torch.ones_like(natural)
        force[:,:,cfg.where.split-2] = 0
        for part in cfg.where.modes:
            use = {"original":torch.zeros_like(earlier), "history":earlier, "question":~earlier,
                   "both":torch.ones_like(earlier)}[part]
            u = torch.where(use[...,None],force,natural)
            observed = splits(x,u)
            check(torch.equal(observed,torch.where(use,cfg.where.split,base)), "wrong intervention")
            changes = ((observed != base)&visible).sum(1)
            h = hidden(model,x,u)[ix]
            if part == "original":
                reference = h
            else:
                same = changes == 0
                check(torch.equal(h[same],reference[same]), "unchanged action changed hidden state")
            if i == 0:
                unread = torch.arange(x.size(1),device=x.device)[None]>=q[:,None]
                alt = torch.where(unread,(x+cfg.where.corruption)%model.cfg.vocab_size,x)
                check(torch.equal(h,hidden(model,alt,u)[ix]),"suffix exposure")
            loss, pred = ref.scores(model,h,x[row,q])
            for suffix,a in (("ok",pred==x[row,q]),("loss",loss),("changes",changes)):
                pieces.setdefault(part+"_"+suffix,[]).append(a)
    final = {name:torch.cat(parts).cpu().numpy().reshape(labels.shape) for name,parts in pieces.items()}
    for name,suffix in (("original_ok","_ok"),("original_loss","")):
        np.testing.assert_array_equal(final[name],previous[family+"_"+key+suffix])
    final["offset"] = previous[family+"_q"]%8
    return final


def analyze(cfg, panels):
    point = {}
    for mode in cfg.where.modes:
        row = point[mode] = {}
        for label,world in (("clean",0),("edited",1)):
            for suffix in ("ok","loss","changes"):
                values = [p[mode+"_"+suffix][:,world] for p in panels]
                row[label+"_"+suffix] = float(np.mean([v.mean() for v in values]))
                if suffix == "ok":
                    for i in (2,6):
                        row[label+str(i)] = float(np.mean([v[p["offset"]==i].mean()
                                                    for p,v in zip(panels,values)]))
    effects = {}
    for first,second in (("history","question"),("history","original"),("question","original"),("both","original")):
        diffs = [(p[first+"_ok"][:,1].astype(float)-p[second+"_ok"][:,1]).mean(1) for p in panels]
        effects[first+"_minus_"+second] = _paired(cfg.validation,diffs)
    return dict(outcomes=point,contrasts=effects)


@hydra.main(config_path=".",config_name="locate",version_base=None)
@torch.no_grad()
def main(cfg):
    runtime(cfg)
    out = Path(cfg.out)
    state = read(Path(cfg.storage_root)/"aggregate.json")
    check(not state["missing"] and cfg.where.local_start=="question_span"
          and cfg.where.direction=="history_minus_question" and cfg.where.split==4,
          "unsupported or missing panel")
    fixtures, hashes = ref.depth.fixtures(cfg)
    info = dict(settings=OmegaConf.to_container(cfg,resolve=True), inputs=state["jobs"], hashes=hashes,
                source=sha(__file__),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                configs={k:read(Path(cfg.storage_root)/state["jobs"][k]["train"]/"config.json")
                         for k in cfg.where.arms})
    save(out/"config.json",info)
    result, evidence = {},{}
    with wandb.init(project=cfg.project,mode="offline",config=info,name=out.name,dir=str(out)) as wb:
        for pair,key in cfg.where.arms.items():
            model,scores,training = source(cfg,state,pair,key)
            check(read(scores/"summary.json")["hashes"] == hashes,"fixtures drifted")
            print("loaded",cfg.variants[key].name,training["wandb"],flush=True)
            panels = []
            with np.load(scores/"scores.npz",allow_pickle=False) as prior, torch.autocast("cuda",dtype=torch.bfloat16):
                for fam in cfg.families:
                    p = assay(cfg,model,key,fam,fixtures[fam+"_head_first_16"],prior)
                    panels.append(p)
                    evidence.update({key+"_"+fam+"_"+n:v for n,v in p.items()})
                    print("replayed",fam,flush=True)
            result[key] = analyze(cfg,panels)
            wb.log({key+"/"+name:d["edited_ok"] for name,d in result[key]["outcomes"].items()})
            print(key,result[key]["contrasts"],flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        main_result = result[cfg.where.primary]["contrasts"]
        advantage = main_result["history_minus_question"]
        deficit = state["arms"]["broad"]["edited_accuracy"]-state["arms"][cfg.where.primary]["edited_accuracy"]
        recovered = main_result["both_minus_original"][0] >= cfg.where.recovery_fraction*deficit
        with (out/"scores.npz").open("xb") as f:
            np.savez_compressed(f,**evidence)
        verdict = "supported" if advantage[1]>0 else "not supported" if advantage[2]<0 else "unresolved"
        save(out/"summary.json",dict(complete=True,sha=sha(out/"scores.npz"),wandb=wb.id,arms=result,
             primary=advantage,verdict=verdict,deficit=deficit,recovered_half=recovered,
             peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
