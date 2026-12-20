"""Shared web targets, edited questions, paired effects and private selector traces."""
import json

import numpy as np
import torch
from tokenizers import Tokenizer

from lab.tul_stages import quality, restart
from unpack import check, sha
from . import checks, model
from .cache import ReadoutDecoder


def contrast(recipe, arrays, candidate, baseline):
    result = quality.compare(recipe,arrays,candidate,baseline)
    delta = (arrays["web_"+baseline].astype(np.float64)-arrays["web_"+candidate]).reshape(
        recipe.windows,-1,4)
    repeated = arrays["web_bucket"].reshape(delta.shape) == 0
    slots = result["positions"] = {}
    for i in range(4):
        saved = delta[:,:,i]
        mask = repeated[:,:,i]
        slots[str(i+1)] = dict(
            web_loss_saved=quality.prior._paired(recipe.validation,[saved.mean(1)]),
            repeated_pair_frequency=float(mask.mean()),
            repeated_pair_contribution=quality.prior._paired(recipe.validation,[(saved*mask).mean(1)]))
    result["after_midpoint"] = quality.prior._paired(recipe.validation,[delta[:,:,2:].mean((1,2))])
    return result


def _domain(cfg, m, x, draws, arrays, family, pause, q=None):
    t = torch.arange(x.size(1),device=x.device)[None]
    name = family+"_"+m.readout.key
    v = cfg.validation
    lengths = q+1 if q is not None else x.new_full((len(x),),x.size(1))
    losses, hits = [], []
    stats, audit = {}, {}
    for i in range(0,len(x),v.eval_batch):
        pause()
        part = slice(i,i+v.eval_batch)
        ids, tape = x[part], draws[part]
        keep = t[:,8:] < lengths[part,None]
        h,trace = model.hidden(m,ids,tape,keep)
        valid = t < lengths[part,None]
        check(torch.equal(trace.local,(t%2 == 1) & valid)
              and torch.equal(trace.full,(t%4 == 3) & valid), "wrong fixed route")
        for key, value in trace.stats.items():
            if key.startswith(("n_", "open_", "padded_")):
                stats[key] = stats.get(key,0) + value
        if i == 0:
            cut = (q[part] if q is not None else v.prefix+torch.arange(len(ids),device=x.device))[:,None]
            other = torch.where(t>=cut,(ids+cfg.checks.mutation)%m.cfg.vocab_size,ids)
            alt, _ = model.hidden(m,other,tape,keep)
            visible = t[:,8:] <= cut
            audit["bf16"] = quality._projection_drift(m,h[visible],alt[visible])
            if audit["bf16"]["changed_states"]:
                with torch.autocast(x.device.type,enabled=False):
                    first,_ = model.hidden(m,ids,tape,keep)
                    second,_ = model.hidden(m,other,tape,keep)
                    drift = audit["fp32"] = quality._projection_drift(m,first[visible],second[visible])
                    check(drift["max_error"] < cfg.checks.fp32_tol and drift["greedy_changes"] == 0,
                          f"noncausal predictions in {name}")
        if q is None:
            states, gold = h[:,v.prefix-8:], ids[:,v.prefix:]
        else:
            rows, pos = torch.arange(len(ids),device=x.device), q[part]
            states, gold = h[rows,pos-8], ids[rows,pos]
        loss, predictions = quality.ref.scores(m,states,gold)
        losses.append(loss)
        hits.append(predictions==gold)
    shape = (cfg.windows,v.targets//8,8) if q is None else (cfg.documents,2,2)
    arrays[name] = torch.cat(losses).cpu().numpy().reshape(shape)
    arrays[name+"_ok"] = torch.cat(hits).cpu().numpy().reshape(shape)
    work = {k:int(value) for k,value in stats.items()}
    check(work["n_tokens"] == int(lengths.sum()) and np.isfinite(arrays[name]).all(), "invalid scores")
    return dict(work=work, suffix_check=audit)


def _private_samples(cfg, machines, web, folder, pause):
    v = cfg.samples
    check((v.rows,v.prefix,v.outputs)==(cfg.validation.samples,cfg.validation.prefix,256),
          "unexpected timing panel")
    tokenizer = Tokenizer.from_file(cfg.samples.tokenizer)
    file = folder/"samples.jsonl"
    tape = torch.zeros((1,v.prefix+v.outputs,2),device=web.device)
    with file.open("x") as log, torch.autocast(web.device.type,dtype=torch.bfloat16):
        for i in range(v.rows):
            prompt = web[i:i+1,:v.prefix]
            seed = cfg.validation.sample_seed+i
            item = dict(window=i, seed=seed, prefix=prompt[0].tolist(), samples={})
            for key,m in machines.items():
                pause()
                decoder = ReadoutDecoder(m,v.prefix,v.outputs,capture=True)
                tokens = decoder.generate(prompt,draws=tape,
                                          rng=torch.Generator(device=web.device).manual_seed(seed))
                weights = decoder.weights[0,v.prefix:]
                check(tokens.shape == (1,v.outputs) and decoder.cursor == v.prefix+v.outputs
                      and decoder.length == decoder.cursor//4, "missing terminal work")
                torch.testing.assert_close(weights.sum(-1),torch.ones_like(weights[:,0]),rtol=0,atol=1e-5)
                words = tokens[0].tolist()
                item["samples"][key] = dict(tokens=words, text=tokenizer.decode(words), weights=weights.tolist())
            log.write(json.dumps(item,allow_nan=False)+"\n")
    return dict(rows=v.rows,outputs=v.outputs,sha=sha(file))


@torch.no_grad()
def evaluate(cfg, machines, folder, wb, milestone, pause):
    """Reuse the stage study's web windows, questions, RNG stream and bootstrap units."""
    check(milestone in cfg.eval_steps and tuple(machines) == model.ARMS, "wrong readout panel")
    web, questions, arrays, hashes = quality._panels(cfg)
    generator = torch.Generator(device=web.device).manual_seed(cfg.policy.eval_draw_seed)
    def uniforms(rows,length):
        return torch.rand(rows,length,2,device=web.device,generator=generator)
    web_draws = uniforms(*web.shape)
    data = {"web":(web,web_draws,None)}
    for family,fixture in questions.items():
        ids, positions, _ = quality.ref.depth.cases(fixture)
        draws = uniforms(cfg.documents,ids.shape[1]).repeat_interleave(4,dim=0)
        data[family] = (torch.as_tensor(ids,device=web.device),draws,
                        torch.as_tensor(positions,device=web.device,dtype=torch.long))
    arms, routes = {}, {}
    with torch.compiler.set_stance("force_eager"):
        row = cfg.checks.web_row
        parity = checks.paired(machines,web[row:row+1,:cfg.checks.length],
                               web_draws[row:row+1,:cfg.checks.length],cfg,initial=milestone==0)
        with torch.autocast(web.device.type,dtype=torch.bfloat16):
            for name,m in machines.items():
                routes[name] = {family:_domain(cfg,m,x,u,arrays,family,pause,q)
                                for family,(x,u,q) in data.items()}
                arms[name] = quality._stats(cfg,arrays,name)
                print("held out",milestone,name,arms[name]["web"],arms[name]["edited_accuracy"],flush=True)
        samples = _private_samples(cfg,machines,web,folder,pause) if milestone == cfg.until else None
    check(routes[model.POSITION]["web"]["work"] == routes[model.COMMITMENT]["web"]["work"],
          "different fixed-route work")
    effects = contrast(cfg,arrays,model.COMMITMENT,model.POSITION)
    path = folder/"scores.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**arrays)
    report = dict(quality_step=milestone,complete=True,arms=arms,contrasts={"commitment_vs_position":effects},
                  parity=parity,routes=routes,private_samples=samples,hashes=hashes,sha=sha(path),
                  stream_sha=cfg.stream_sha,eval_draw_seed=cfg.policy.eval_draw_seed,
                  bootstrap_seed=cfg.validation.bootstrap_seed,draws=cfg.validation.draws,wandb=wb.id)
    restart.seal(folder/"summary.json",report)
    wb.log({"quality/step":milestone} | {
        f"quality/{k}/{metric}":v[metric] for k,v in arms.items()
        for metric in ("web","edited_accuracy","clean_accuracy","edited_loss")})
    return dict(folder=str(folder),sha=sha(folder/"summary.json"))
