"""Cross two choices of trainable weights without changing the decoder."""
from pathlib import Path

import torch
from lxtul.build import make_optimizer
from lab.tul_stages import model as stages, restart
from unpack import check, sha, token_loss
from . import gate, local, local_inherit
from .test_local import check_live

ARMS = ("both_frozen", "train_table", "train_encoders", "train_both")


def attach(m, key, cfg):
    check(key in ARMS, "unknown freeze setting")
    local.attach(m, local.ENCODER, cfg)
    m.embed.requires_grad_(key in ("train_table","train_both"))
    for encoder in (m.lower,m.upper):
        encoder.requires_grad_(key in ("train_encoders","train_both"))
    check(m.mouth.embed.weight is m.embed.weight, "broken token tie")
    return m


def hidden(m, ids, draws, keep, *, matched=None, capture=None):
    # A frozen encoder must still backpropagate into a trainable table.
    with torch.autocast(ids.device.type, enabled=False):
        trace = stages.plan(m, ids, draws, keep=keep)
    if matched is not None:
        if not matched:
            matched.update(local=trace.local, full=trace.full)
        else:
            check(torch.equal(trace.local,matched["local"]) and
                  torch.equal(trace.full,matched["full"]), "initial route mismatch")
    return local.from_route(m,ids,keep,trace,capture=capture)


class Factorial:
    sources = ("factorial.py","factorial.yaml","local.py","local_inherit.py","test_local.py")

    @staticmethod
    def build(cfg, recipe, old, key):
        check(tuple(cfg.arms)==ARMS and cfg.teacher==local.ENCODER
              and cfg.route_precision=="fp32" and cfg.forward_precision==recipe.precision=="bf16",
              "wrong freeze comparison")
        m = stages.build(recipe,cfg.parent)
        m.load_state_dict(old["models"][cfg.parent],strict=True)
        torch.manual_seed(cfg.adapter_seed)
        attach(m,key,cfg.adapter)
        frozen = {p for p in m.parameters() if not p.requires_grad}
        if cfg.resume:
            opt = make_optimizer(m,recipe)
        else:
            opt = local_inherit.inherit(m,recipe,old["opts"][cfg.parent],frozen_subset=frozen)
        active = {p for group in opt.param_groups for p in group["params"]}
        check(active==set(m.parameters())-frozen,"optimizer mismatch")
        return m,opt

    @staticmethod
    def validate(cfg,recipe,data,models,wb):
        ids,keep,web,draws = gate.batch(recipe,data,cfg.start)
        rows = torch.stack((web.nonzero()[0,0], (~web).nonzero()[0,0]))
        results,matched = {},{}
        with torch.compiler.set_stance("force_eager"):
            for key,m in models.items():
                m.backbone.set_step(recipe.base_updates+cfg.start)
                print("Checking live cache",key,flush=True)
                results[key] = check_live(m.eval(),ids[rows],draws[rows],keep[rows],
                                          tol=cfg.fp32_tol,matched=matched,packed_forward=hidden)
                print(key,results[key],flush=True)
                m.train()
        path = Path(cfg.out)/"parity.json"
        restart.seal(path,results)
        wb.log({"parity":results},step=cfg.start)
        return dict(path=str(path),sha=sha(path))

    @staticmethod
    def objective(cfg,m,ids,u,keep,shared):
        h, trace = hidden(m,ids,u,keep)
        labels = ids[:,8:].masked_fill(~keep,-100)
        ce = token_loss(m,h.unsqueeze(2),labels)
        policy = stages.policy_loss(trace,ce.detach(),keep,m.design)
        trace.stats["policy"] = policy.detach()
        loss = ce.sum()/keep.sum()+policy+trace.rate_penalty
        return loss,ce.detach(),trace.stats,trace.local,trace.full
