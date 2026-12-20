"""Live, charged CUDA graph generation at batch one, with eager references."""
from pathlib import Path
import json
import os
import time
import signal

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from lab.tul_capacity import data, fork
from lab.tul_deferred import flat
from lab.tul_deferred.graph_cost import Static
from lab.tul_stages import model as stages
from lab.tul_stages.cache import StageDecoder
from lab.tul_stages.restart import seal
from lxtul.pcalm import ar_train
from unpack import sha, check, read
from .stage_graph import StageGraph


class Watch:
    """Record actual resume/suspend events. Do not remove ordinary slow requests."""
    def __init__(self, out):
        self.root = out.parent.parent
        self.pauses = []
        self.available = []
        self.offset = self.suspend_offset()
        signal.signal(signal.SIGCONT, self.resumed)

    @staticmethod
    def suspend_offset():
        return time.clock_gettime(time.CLOCK_BOOTTIME)-time.monotonic()

    def resumed(self, signum, frame):
        self.pauses.append(time.time())

    def check(self):
        if any((self.root/k).exists() for k in ("STOP","PAUSE")):
            raise InterruptedError("operator ended timing")
        offset = self.suspend_offset()
        if offset > self.offset + .01:
            self.pauses.append(time.time())
        self.offset = offset
        self.available.append(torch.cuda.mem_get_info()[0])


def inputs(cfg):
    """The two-stage panel has 896 words. Sample all 256 outputs from the prompt alone."""
    if cfg.mode == "capacity":
        width = cfg.prefix + max(cfg.outputs)
        check(width in (1024,4096) and width <= cfg.capacity_width, "unsupported prefix")
        x,u = data.panel(Path(cfg.capacity_data),width)
        return (torch.tensor(x[:cfg.samples],device="cuda",dtype=torch.long),
                torch.tensor(u[:cfg.samples],device="cuda"),read(Path(cfg.capacity_data)/"summary.json")["data_sha"])
    _,_,info = fork.parent("twice_learned")
    root = Path(info["settings"]["stream"])
    digest = read(root/"summary.json")["files"]["web.npy"]
    check(sha(root/"web.npy")==digest,"web prompts changed")
    x = torch.tensor(np.load(root/"web.npy")[:cfg.samples],device="cuda",dtype=torch.long)
    tape = torch.rand(cfg.samples,cfg.prefix+max(cfg.outputs),2,device="cuda",
                      generator=torch.Generator(device="cuda").manual_seed(cfg.draw_seed))
    return x,tape,digest


def build(cfg):
    models, provenance = {}, {}
    if cfg.mode == "capacity":
        k = cfg.capacity_key
        trial = read(Path(cfg.capacity_trial)/"summary.json")
        check(trial["complete"] and trial["step"] == fork.END and trial["key"] == k
              and trial["length"] == cfg.capacity_width
              and Path(trial["checkpoint"]).resolve(strict=True) == Path(cfg.capacity_checkpoint).resolve(strict=True),
              "expected a scored capacity trial and its own checkpoint")
        m,recipe,step = fork.load(k,cfg.capacity_width,cfg.capacity_checkpoint)
        check(step==fork.END,"capacity run is incomplete")
        path = Path(cfg.capacity_checkpoint)
        models[k] = m
        provenance[k] = dict(checkpoint_sha=read(path.with_suffix(".digest.json"))["sha"],
                             recipe=OmegaConf.to_container(recipe,resolve=True),
                             trial=read(path.parent/"config.json"))
    else:
        check(cfg.mode=="parents" and cfg.prefix==768 and list(cfg.outputs)==[128,256],"wrong parent panel")
        for k in ("flat14","twice_learned","learned_revision"):
            source = k if k=="flat14" else "twice_learned"
            path,digest,info = fork.parent(source)
            if k=="learned_revision":
                recipe = fork.recipe_for(info,1024,"cuda")
                m = stages.build(recipe,k)
                m.load_state_dict(fork.snapshot(path,digest)["models"][k],strict=True)
                m.backbone.set_step(recipe.base_updates+fork.START)
                models[k] = m.eval()
            else:
                models[k],_,step = fork.load(k,1024)
                check(step==fork.START,"wrong parent step")
            provenance[source] = dict(checkpoint_sha=digest,recipe=info)
        if cfg.controls:
            path = Path(cfg.controls)
            snap = fork.snapshot(path)
            info = read(path.parent/"config.json")
            check(snap["step"]==fork.START and set(snap["models"])=={"fixed_pair","learned_group"}
                  and info["settings"]["stream_sha"]==recipe.stream_sha,"wrong matched controls")
            for k in ("fixed_pair","learned_group"):
                m = stages.build(recipe,k)
                m.load_state_dict(snap["models"][k],strict=True)
                m.backbone.set_step(recipe.base_updates+fork.START)
                models[k] = m.eval()
            provenance["controls"] = dict(checkpoint_sha=read(path.with_suffix(".digest.json"))["sha"],recipe=info)
    return models,provenance


def forced(model,key,x,u,prefix,tol):
    """All scored positions, including the final sampled word, must agree."""
    p,n = prefix,x.size(1)-prefix
    check(x.size(0)==1 and n>0,"bad forced panel")
    if key=="flat14":
        dec = flat.FlatGenerator(model,1,p,n)
        words,logits,done = dec.generate(x[:,:p],forced=x[:,p:],record=True)
        h = ar_train.hidden(model,x[:,:-1])[:,p-1:]
        native = flat._project(model,h)
        check(done==p+n-1,"wrong AR prefix length")
    else:
        dec = StageDecoder(model,p,n)
        words,logits,low,full = dec.generate(x[:,:p],draws=u,forced=x[:,p:],record=True)
        h,trace = stages.hidden(model,x,u,return_plan=True)
        native = h[:,p-8:] @ model.embed.weight[:model.cfg.vocab_size].T
        check(torch.equal(trace.local,low) and torch.equal(trace.full,full)
              and dec.length==int(full.sum()) and dec.cursor==p+n,"forced trajectory changed")
    error = float((logits-native).abs().max())
    changed = int((logits.argmax(-1)!=native.argmax(-1)).sum())
    check(torch.equal(words,x[:,p:]) and error<tol and not changed,
          f"forced parity failed: {key}, error {error}, changed {changed}")
    return dict(prefix=p,targets=n,max_error=error,greedy_changes=changed)


def signature(route,p,n):
    """Return complete boundary masks and the terminal cache position."""
    local = route.local[0,:p+n]
    full = route.full[0,:p+n]
    check(route.length==int(full.sum()) and route.cursor==p+n
          and route.local_count==int(local.sum()) and not (full & ~local).any(),
          "unpaid terminal work")
    return dict(local=local.nonzero().flatten().tolist(), full=full.nonzero().flatten().tolist(),
                last=int(route.bb.end),open_tokens=int(route.open_tokens),open_groups=int(route.open_groups))


def sample(m,k,p,n,prompt,tape,seed):
    rng = torch.cuda.default_generators[prompt.device.index]
    torch.cuda.manual_seed(seed)
    if k=="flat14":
        dec = flat.FlatGenerator(m,1,p,n)
        ids = dec.generate(prompt,rng=rng)
        check(dec.length==p+n-1,"incomplete AR reference")
        return ids[0].tolist(),None
    dec = StageDecoder(m,p,n)
    ids = dec.generate(prompt,draws=tape[:,:p+n],rng=rng)
    return ids[0].tolist(),signature(dec,p,n)


def timed(k,route,events,p,n,prompt,tape,seed,reference):
    route.prompt.copy_(prompt)
    if k!="flat14":
        route.draws.copy_(tape)
    torch.cuda.synchronize()
    torch.cuda.manual_seed(seed)
    stamp = time.time()
    tick = time.perf_counter()
    events["start"].record()
    words = route.replay() if k=="flat14" else route.replay(outputs=n)
    events["end"].record()
    torch.cuda.synchronize()
    wall = (time.perf_counter()-tick)*1000
    first = events["start"].elapsed_time(events["first"])
    decode = events["prefill"].elapsed_time(events["end"])
    device = events["start"].elapsed_time(events["end"])
    check(0<first<device and 0<decode<device and wall>0 and words.shape==(1,n),"invalid event ordering")
    actions = None if k=="flat14" else signature(route,p,n)
    if k=="flat14":
        check(route.length==p+n-1,"incomplete AR graph")
    check((words[0].tolist(),actions)==reference, f"eager/graph mismatch for {k} seed {seed} outputs {n}")
    return dict(key=k,n=n,stamp=stamp,wall_ms=wall,first_ms=first,decode_ms=decode,
                device_ms=device,ms_per_token=decode/n,cache_bytes=route.cache_bytes(),
                host_branches=getattr(route,"host_branches",0),
                revisions=None if actions is None else sum(j>=p for j in actions["full"]))


def measure(cfg,models,x,u,wb,out,watch):
    p = cfg.prefix
    names = list(models)
    prompts = x[:,:p].contiguous()
    events = {k:{label:torch.cuda.Event(enable_timing=True,external=True)
              for label in ("start","prefill","first","end")} for k in names}
    records, setup, refs, routes = [], {}, {}, {}
    for n in cfg.outputs:
        for key,m in models.items():
            print("Building reference",key,p,n,flush=True)
            for i in range(cfg.samples):
                watch.check()
                words,actions = sample(m,key,p,n,prompts[i:i+1],u[i:i+1],cfg.seed+i)
                if (key,i) in refs:
                    prev,prior = refs[key,i]
                    check(words[:len(prev)]==prev,"horizon changed eager words")
                    if prior:
                        for level in ("local","full"):
                            check(prior[level]==[j for j in actions[level] if j<p+len(prev)],
                                  "horizon changed eager choices")
                refs[key,i] = words,actions
            cached = key in routes and key!="flat14"
            if key=="flat14":
                routes.pop(key,None)
                routes[key] = Static(flat.FlatGenerator(m,1,p,n),prompts[:1],events[key],cfg.warm)
            elif key not in routes:
                routes[key] = StageGraph(m,p,max(cfg.outputs),prompts[:1],events[key],draws=u[:1],
                                         warm=cfg.warm,panel=prompts,panel_draws=u[:,:p])
            route = routes[key]
            setup[f"{key}_{n}"] = dict(reused=cached,seconds=0. if cached else route.capture_s,
                                       setup_s=0. if cached else getattr(route,"setup_s",0.),
                                       reserved_outputs=n if key=="flat14" else max(cfg.outputs),
                                       graphs=getattr(route,"capture_counts",1))
            print("Graph bank",key,setup[f"{key}_{n}"],flush=True)
        for rep in range(-1,cfg.rounds):
            for i in range(1 if rep<0 else cfg.samples):
                for j in range(len(names)):
                    k = names[(i+rep+j)%len(names)]
                    watch.check()
                    row = timed(k,routes[k],events[k],p,n,prompts[i:i+1],u[i:i+1],cfg.seed+i,refs[k,i])
                    watch.check()
                    if rep>=0:
                        records.append(dict(prompt=i,rep=rep,**row))
            print("Round",n,rep,"complete",flush=True)
        wb.log({"outputs":n,"peak_GiB":torch.cuda.max_memory_allocated()/2**30})
    seal(out/"samples.json",{f"{k}_{i}":v for (k,i),v in refs.items()})
    return records,setup


def summarize(cfg,names,records,pauses=()):
    """A missing or repeated observation invalidates the panel. Never select by speed."""
    stats = {}
    for n in cfg.outputs:
        rows = {(r["key"],r["prompt"],r["rep"]):r for r in records if r["n"]==n}
        size = len(names)*cfg.samples*cfg.rounds
        check(len(rows)==size==sum(r["n"]==n for r in records),"incomplete timing blocks")
        def clean(row):
            return not any(row["stamp"]-cfg.pause_margin <= t <=
                           row["stamp"]+row["wall_ms"]/1000+cfg.pause_margin for t in pauses)
        kept = {i:[j for j in range(cfg.rounds) if all(clean(rows[k,i,j]) for k in names)]
                for i in range(cfg.samples)}
        prompts = [i for i in kept if kept[i]]
        summary = stats[str(n)] = dict(prompts=prompts, retained=sum(map(len, kept.values())),
                                       rounds=cfg.rounds, valid=len(prompts)>=cfg.min_matched_prompts)
        if not summary["valid"]:
            continue
        ix = np.random.default_rng(cfg.bootstrap_seed).integers(len(prompts),size=(cfg.bootstrap_samples,len(prompts)))
        def paired(x):
            return [float(x.mean()), *np.percentile(x[ix].mean(1),[2.5,97.5]).tolist()]
        for field in ("ms_per_token","first_ms","decode_ms","wall_ms","device_ms","cache_bytes"):
            values = {k:np.array([np.median([rows[k,i,j][field] for j in kept[i]])
                                  for i in prompts]) for k in names}
            table = summary[field] = dict(mean={k:float(v.mean()) for k,v in values.items()})
            if "flat14" in names:
                for k in names:
                    if k=="flat14":
                        continue
                    table["flat_minus_"+k] = paired(values["flat14"]-values[k])
                    if field=="ms_per_token":
                        table["five_percent_margin_"+k] = paired(cfg.flat_fraction*values["flat14"]-values[k])
    return stats


@hydra.main(config_path=".",config_name="timing",version_base=None)
def main(cfg):
    out = Path(cfg.out)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(cfg.seed)
    check(cfg.samples==12 and cfg.rounds==3 and cfg.min_matched_prompts<=cfg.samples
          and cfg.precision=="bf16" and torch.cuda.is_bf16_supported()
          and cfg.mode in ("capacity","parents") and (cfg.mode!="capacity" or
          list(cfg.outputs)==[256] and cfg.prefix in (768,3840)), "invalid timing protocol")
    check(os.environ.get("WANDB_MODE")=="offline","local logging only")
    free,total = torch.cuda.mem_get_info()
    check(free>cfg.reserve_gib*2**30,"no memory margin")
    torch.cuda.set_per_process_memory_fraction((free-cfg.reserve_gib*2**30)/total)
    watch = Watch(out)
    watch.check()
    models,provenance = build(cfg)
    x,u,panel_sha = inputs(cfg)
    if cfg.mode=="capacity":
        check(provenance[cfg.capacity_key]["trial"]["signature"]["capacity_data_sha"] == panel_sha
              == read(Path(cfg.capacity_trial)/"summary.json")["data_sha"], "wrong capacity panel")
    sources = [Path(__file__),Path(__file__).with_name("timing.yaml"),
               Path(__file__).with_name("stage_graph.py"),Path(fork.__file__),
               Path(data.__file__),Path(stages.__file__),Path(stages.__file__).with_name("cache.py"),
               Path(flat.__file__),Path(flat.__file__).with_name("graph_cost.py")]
    meta = dict(settings=OmegaConf.to_container(cfg,resolve=True),models=provenance,panel=panel_sha,
                torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                source={p.name:sha(p) for p in sources})
    seal(out/"config.json",meta)
    with wandb.init(project=cfg.project,dir=str(out),name=out.name,mode="offline",config=meta) as wb:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        with torch.no_grad(),torch.cuda.stream(stream),torch.compiler.set_stance("force_eager"):
            parity = {}
            for k,m in models.items():
                print("Forced cache check",k,flush=True)
                parity[k] = forced(m,k,x[:1],u[:1,:x.size(1)],cfg.prefix,cfg.tolerance)
            seal(out/"parity.json",parity)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                records,setup = measure(cfg,models,x,u,wb,out,watch)
        seal(out/"times.json",records)
        watch.check()
        summary = summarize(cfg,list(models),records,watch.pauses)
        if not all(v["valid"] for v in summary.values()):
            seal(out/"insufficient.json",dict(coverage=summary,pauses=watch.pauses))
            raise SystemExit(75)
        wb.log({"timing":summary})
        data_out = dict(complete=True,wandb=wb.id,mode=cfg.mode,prefix=cfg.prefix,models=list(models),
                        measured=summary,parity=parity,setup=setup,pauses=watch.pauses,
                        observed_min_free=min(watch.available),
                        provisional=cfg.mode=="parents" and not cfg.controls,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                        times_sha=sha(out/"times.json"),samples_sha=sha(out/"samples.json"),panel_sha=panel_sha)
    seal(out/"summary.json",data_out)
    print("Results",json.dumps({n:v["ms_per_token"] for n,v in summary.items()}),flush=True)
    print("__DONE__",flush=True)


if __name__=="__main__":
    main()
