"""Warm end-to-end, live sampled request costs, including the host trigger."""
import gc
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

import score_active as ref
from lab.tul_stores.quality import contrast
from lab.tul_stores.train import load, runtime
from lab.tul_deferred.train import experiment
from lab.tul_deferred.model import attach, DeferredGenerator
from lab.tul_deferred import flat
from lab.tul_deferred.trigger_graph import TriggerGraph
from unpack import parent, save, sha, read, check


def decoder(models, name, p, n):
    if name=="flat14":
        return flat.FlatGenerator(models[name], 1, p, n)
    if name=="all_active":
        return ref.Generator(models[name], 1, p, n, "refresh")
    key,variant = name.split("_")
    return DeferredGenerator(models[key], 1, p, n, wavefront=variant=="paired")


def consumed(dec):
    if hasattr(dec, "length"):
        return dec.length
    return dec.bb.length


class Static:
    def __init__(self, dec, prompt, events, warm):
        self.prompt = prompt.clone()
        self.dec = dec
        rng = torch.cuda.default_generators[prompt.device.index]
        def sample():
            return dec.generate(self.prompt, rng=rng, mark=lambda mark:events[mark].record())
        for _ in range(warm):
            sample()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        then = time.perf_counter()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream(), capture_error_mode="thread_local"):
            self.tokens = sample()
        self.graph.replay()
        torch.cuda.synchronize()
        self.capture_s = time.perf_counter()-then
        self.length = consumed(dec)
        self.decisions = list(getattr(dec, "decisions", []))
        for _ in range(warm):
            self.graph.replay()
        torch.cuda.synchronize()

    def replay(self):
        self.graph.replay()
        return self.tokens

    def cache_bytes(self):
        return self.dec.cache_bytes()


def request(route, events, prompt, seed, name, p, n):
    route.prompt.copy_(prompt)
    torch.cuda.synchronize()
    torch.cuda.manual_seed(seed)
    stamp = time.time()
    start = time.perf_counter()
    events["start"].record()
    ids = route.replay()
    events["end"].record()
    torch.cuda.synchronize()
    wall = (time.perf_counter()-start)*1000
    first = events["start"].elapsed_time(events["first"])
    decode = events["prefill"].elapsed_time(events["end"])
    device = events["start"].elapsed_time(events["end"])
    check(0<first<device and 0<decode<device and wall>0 and ids.shape==(1,n), "invalid request")
    count = p+n-1 if name=="flat14" else (p+n)//4-1
    check(route.length==count, "incomplete generation")
    return dict(stamp=stamp,ms=wall,first=first,decode=decode,device=device,cache=route.cache_bytes(),
                tokens=ids[0].tolist(),actions=list(route.decisions),consumed=count)


def measure(cfg, models, rows, n, prefix):
    v, g = cfg.validation, cfg.graph
    names = list(g.order)
    p = v.prefix
    routes, events, reference = {}, {}, {}
    rng = torch.cuda.default_generators[rows.device.index]
    torch.cuda.reset_peak_memory_stats()
    for name in names:
        print("capture",name,n,flush=True)
        dec = decoder(models,name,p,n)
        # The reference sampler uses the same prompt and seed as the live
        # graph. No sampled words or actions are passed to a captured path.
        for i in range(v.samples):
            torch.cuda.manual_seed(v.sample_seed+i)
            words = dec.generate(rows[i:i+1,:p],rng=rng)
            ids = words[0].tolist()
            actions = list(getattr(dec,"decisions",[]))
            check(consumed(dec)==(p+n-1 if name=="flat14" else (p+n)//4-1), "wrong eager history")
            if name.startswith(("delayed","triggered")):
                check(len(actions)==n//8, "wrong action count")
            if prefix:
                old, prior_actions = prefix[name,i]
                check(old==ids[:len(old)] and prior_actions==actions[:len(prior_actions)],
                      f"stopping horizon changed {name} prompt {i}")
            reference[name,i] = (ids,actions)
        events[name] = {stage:torch.cuda.Event(enable_timing=True,external=True)
                        for stage in ("start","prefill","first","end")}
        prompt = rows[:1,:p]
        if name=="triggered_paired":
            routes[name] = TriggerGraph(models["triggered"],p,n,prompt,events[name],warm=g.warm,wavefront=True)
        else:
            routes[name] = Static(dec,prompt,events[name],g.warm)
        del dec
    records = []
    for rep in range(-1,g.repetitions):
        for i in range(v.samples if rep>=0 else 1):
            for j in range(len(names)):
                key = names[(rep+i+j)%len(names)]
                entry = request(routes[key],events[key],rows[i:i+1,:p],v.sample_seed+i,key,p,n)
                check((entry["tokens"],entry["actions"])==reference[key,i],
                      f"graph changed eager IDs or actions in {key} at {n} outputs, prompt {i}")
                if rep>=0:
                    records.append(dict(row=i,rep=rep,name=key,n=n,**entry))
        print("warm round",rep,n,flush=True)
    summary = dict(capture_s={k:m.capture_s for k,m in routes.items()},
                   peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                   prompts=v.samples,outputs=n,replays=len(records))
    return reference,records,summary


def summarize(cfg, rows, host=None):
    names = list(cfg.graph.order)
    results = {}
    if host:
        samples = [line.split() for line in Path(host).read_text().splitlines()]
        check(float(samples[0][0])<=min(r["stamp"] for r in rows) and
              max(r["stamp"]+r["ms"]/1000 for r in rows)<=float(samples[-1][0])+1,"host time coverage")
        pauses = [float(r[0]) for r in samples if r[3]!="active"]
        margin = cfg.graph.pause_buffer
        def clean(r):
            return not any(r["stamp"]-margin<=s<=r["stamp"]+r["ms"]/1000+margin for s in pauses)
    v = cfg.validation
    for n in cfg.graph.sizes:
        records = {(r["name"],r["row"],r["rep"]):r for r in rows if r["n"]==n}
        check(len(records)==len(names)*v.samples*cfg.graph.repetitions,"incomplete timing panel")
        good = [(i,j) for i in range(v.samples) for j in range(cfg.graph.repetitions)
                if not host or all(clean(records[k,i,j]) for k in names)]
        prompts = sorted({i for i,j in good})
        d = results[str(n)] = dict(kept_sets=len(good),prompts=prompts)
        if not prompts:
            d["status"] = "no clean blocks"
            continue
        ix = np.random.default_rng(v.bootstrap_seed).integers(len(prompts),size=(v.draws,len(prompts)))
        for metric in ("first","ms","decode","device","cache"):
            values = {k:np.array([np.median([records[k,i,j][metric] for a,j in good if a==i])
                                  for i in prompts]) for k in names}
            t = d[metric] = dict(mean={k:float(x.mean()) for k,x in values.items()})
            def put(key, delta):
                t[key] = [float(delta.mean()),*np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist()]
            for k in names[1:]:
                put("flat14-"+k,values["flat14"]-values[k])
            if metric=="decode":
                put("triggered_margin",cfg.graph.post_prefill_fraction*values["flat14"]-values["triggered_paired"])
                put("delayed_margin",cfg.graph.paired_fraction*values["delayed_serial"]-values["delayed_paired"])
                t["ms_per_token"] = {k:float(x.mean()/n) for k,x in values.items()}
            if metric=="ms":
                put("request_margin",values["triggered_paired"]-cfg.graph.short_request_factor*values["flat14"])
    return results


def quality(cfg, out, wb, ar, report):
    source = Path(cfg.deferred_root)/report["jobs"]["quality"]/"scores.npz"
    check(sha(source)==report["quality"]["sha"],"deferred scores changed")
    stats = flat.score(cfg,ar,out,wb)
    with np.load(source,allow_pickle=False) as old, np.load(out/"flat_scores.npz",allow_pickle=False) as new:
        for key in set(old.files).intersection(new.files):
            np.testing.assert_array_equal(old[key],new[key])
        arrays = {**old,**new}
        for name in ("delayed","triggered"):
            stats["arms"][name] = report["quality"]["arms"][name]
            stats["contrasts"][name+"_vs_flat14"] = contrast(cfg,arrays,name,"flat14")
    return stats


def load_models(cfg, root, prior, train_cfg):
    models = {}
    control = Path(cfg.control)/"final.pt"
    check(sha(control)==cfg.control_sha,"changed all-active checkpoint")
    base,_ = parent(cfg,"cpu")
    base.load_state_dict(torch.load(control,map_location="cpu",weights_only=False)["model"],strict=True)
    models["all_active"] = base.eval().to(cfg.device)
    path = root/prior["jobs"]["train"]/"final.pt"
    check(read(path.with_suffix(".digest.json"))["sha"]==read(path.parent/"summary.json")["sha"],
          "changed pair checkpoint")
    snap = load(path,experiment(train_cfg))
    check(snap["step"]==cfg.training.steps,"incomplete pair")
    for key in ("delayed","triggered"):
        m,_ = parent(cfg,"cpu")
        attach(m,train_cfg,key)
        m.load_state_dict(snap["arms"][key]["model"],strict=True)
        models[key] = m.eval().to(cfg.device)
    return models


@hydra.main(config_path=".",config_name="graph",version_base=None)
@torch.no_grad()
def main(cfg):
    runtime(cfg)
    g,v = cfg.graph,cfg.validation
    check(g.primary=="triggered_paired" and g.batch==1 and g.full_vocab and g.rng=="cuda_default"
          and g.precision=="bf16" and g.trigger=="host_choice_per_span" and g.prefill_events
          and list(g.sizes)==[128,256] and v.temperature==1,"wrong graph protocol")
    root,out = Path(cfg.deferred_root),Path(cfg.out)
    prior = read(root/"aggregate.json")
    source = read(root/prior["jobs"]["train"]/"config.json")
    train_cfg = OmegaConf.create(source["settings"])
    info = dict(settings=OmegaConf.to_container(cfg,resolve=True),trained=source,
                ar=read(Path(cfg.flat.path).parent/"config.json"),gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),files={k:sha(Path(__file__).with_name(k))
                    for k in ("trigger_graph.py","flat.py","graph_cost.py","graph.yaml")})
    save(out/"config.json",info)
    with wandb.init(project=cfg.project,mode="offline",dir=str(out),config=info,name=out.name) as wb:
        ar = flat.load(cfg)
        stats = quality(cfg,out,wb,ar,prior)
        save(out/"quality.json",stats)
        models = load_models(cfg,root,prior,train_cfg)
        models["flat14"] = ar
        rows = ref.depth.panel(cfg)[:v.samples]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        checks = {}
        prefix = {}
        timing = []
        with torch.cuda.stream(stream):
            for n in g.sizes:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    prefix,records,notes = measure(cfg,models,rows,n,prefix)
                torch.cuda.synchronize()
                checks[str(n)] = notes
                timing.extend(records)
                save(out/f"timings{n}.json",records)
                gc.collect()
                torch.cuda.empty_cache()
        raw = summarize(cfg,timing)
        save(out/"timings.json",timing)
        wb.log({"graph/"+k:val for k,val in raw["256"]["decode"]["ms_per_token"].items()})
        save(out/"summary.json",dict(complete=True,wandb=wb.id,unfiltered=raw,checks=checks,
             quality=stats,sha=sha(out/"timings.json")))
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
