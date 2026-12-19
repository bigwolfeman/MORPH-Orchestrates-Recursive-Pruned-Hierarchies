"""Recreate the first training batches and compare bf16 and fp32 routing."""
from pathlib import Path
import hydra
import torch
import wandb
from experiments.runtime import apply_schedule, schedule
from lab.tul_stages import restart
from unpack import check, read, sha, token_loss
from . import batched, bounded, forecast, gate


@torch.no_grad()
def reference(m, ids, u, keep):
    with torch.autocast("cuda",enabled=False):
        ref = batched.observe(m,ids,u,keep)
        trace,_ = forecast.route(m,ids,u,keep,ref,verify_actions=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        base,gain = batched.stages.conditions(m,trace)
        h,_ = batched.ragged.decode(m.mouth,ids,keep,base,gain,trace.full,
                                    trace.local,trace.ends,m.design.min_mouth_bucket)
        labels = ids[:,8:].masked_fill(~keep,-100)
        costs = token_loss(m,h.unsqueeze(2),labels)
    return ref,costs


@hydra.main(config_path=".",config_name="precision",version_base=None)
def main(cfg):
    out = Path(cfg.out)
    p = cfg.precision_test
    recipe,data,sig,models,opts,state,meta = gate.setup(cfg)
    check(state[0]==cfg.start and not cfg.resume, "need original warm start")
    original = read(Path(p.failed_attempt)/"updates.json")
    meta["diagnostic_sources"] = {k:sha(Path(__file__).with_name(k))
                                  for k in ("precision.py","precision.yaml","bounded.py")}
    restart.seal(out/"config.json",meta)
    rows = []
    with wandb.init(project=recipe.project,dir=str(out),mode="offline",name=out.name,config=meta) as wb:
        for m in models.values():
            m.backbone.compile_blocks()
        for i in range(cfg.start,cfg.start+p.updates):
            ids,keep,web,u = gate.batch(recipe,data,i)
            rates = schedule(sig["settings"],recipe.training.batch_rows,i)
            for k,m in models.items():
                opt = opts[k]
                apply_schedule(opt,rates)
                m.backbone.set_step(recipe.base_updates+i)
                opt.zero_grad(set_to_none=True)
                params = list(m.forecast.parameters())
                before = [q.detach().clone() for q in params]
                evidence,r = bounded.observe(m,ids,u,keep,limit=p.pass_limit,diagnose=True)
                ref,gold = reference(m,ids,u,keep)
                check(torch.equal(evidence.local,ref.local), "lower masks differ")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,costs,_ = bounded.train_cost(m,ids,u,keep,evidence)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),recipe.training.grad_clip,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                r.update(step=i+1,arm=k,different=int((evidence.full!=ref.full).sum()))
                r["different_rate"] = r["different"]/r["eligible"]
                if i==cfg.start:
                    change = [float((q.detach()-a).abs().max()) for q,a in zip(params,before,strict=True)]
                    r.update(first_change=change,exact_first=change==original[k])
                for name,mask in (("all",keep),("web",keep & web[:,None])):
                    a,b = float(costs[mask].double().mean()),float(gold[mask].double().mean())
                    r[name] = dict(targets=int(mask.sum()),bf16=a,fp32_route=b,relative=abs(a-b)/b)
                r["passed"] = all(v<=p.tolerance for v in
                    (r["residual_rate"],r["different_rate"],r["all"]["relative"],r["web"]["relative"]))
                wb.log({k:r})
                rows.append(r)
                restart.seal(out/f"{i}-{k}.json",r)
                print(r,flush=True)
                del loss,costs,gold,ref,evidence
        result = dict(rows=rows,wandb=wb.id,passed=all(r["passed"] for r in rows),
                      reproduced=any(r["cycle_length"] for r in rows) and
                      all(r["exact_first"] for r in rows[:2]),sources=meta["diagnostic_sources"])
    restart.seal(out/"summary.json",result)
    print("Tolerance",result["passed"],"reproduced",result["reproduced"],flush=True)


if __name__=="__main__":
    main()
