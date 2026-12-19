"""Match word streams and fixed gate masks across three local correction signals."""
from pathlib import Path

import torch
from lab.tul_stages import model, restart
from lxtul.build import make_optimizer
from unpack import check, sha
from . import gate, local, local_inherit
from .test_local import check_live


class Corrections:
    sources = ("local.yaml","local_job.py","local.py","local_inherit.py","test_local.py")

    @staticmethod
    def build(cfg,recipe,old,key):
        check(tuple(cfg.arms)==local.ARMS and cfg.route_precision=="fp32"
              and cfg.forward_precision==recipe.precision=="bf16"
              and cfg.teacher=="detached_local_segment_scan"
              and list(cfg.freeze)==["embed","lower","upper"],"wrong local configuration")
        m = model.build(recipe,cfg.parent)
        m.load_state_dict(old["models"][cfg.parent],strict=True)
        torch.manual_seed(cfg.adapter_seed)
        local.attach(m,key,cfg.adapter)
        opt = (make_optimizer(m,recipe) if cfg.resume else
               local_inherit.inherit(m,recipe,old["opts"][cfg.parent]))
        active = {p for group in opt.param_groups for p in group["params"]}
        check(active=={p for p in m.parameters() if p.requires_grad},
              "frozen tensors in optimizer or missing trainable tensors")
        return m,opt

    @staticmethod
    def validate(cfg,recipe,data,models,wb):
        ids,keep,web,draws = gate.batch(recipe,data,cfg.start)
        rows = torch.stack((web.nonzero()[0,0], (~web).nonzero()[0,0]))
        results,matched = {},{}
        with torch.compiler.set_stance("force_eager"):
            for key,m in models.items():
                m.backbone.set_step(recipe.base_updates+cfg.start)
                print("Checking live local corrections",key,flush=True)
                results[key] = check_live(m.eval(),ids[rows],draws[rows],keep[rows],
                                          tol=cfg.fp32_tol,matched=matched)
                print(key,results[key],flush=True)
                m.train()
        path = Path(cfg.out)/"parity.json"
        restart.seal(path,results)
        wb.log({"parity":results},step=cfg.start)
        return dict(path=str(path),sha=sha(path))

    @staticmethod
    def objective(cfg,m,ids,u,keep,shared):
        loss,ce,stats = local.objective(m,ids,u,keep,matched=shared)
        return loss,ce,stats,shared["local"],shared["full"]
