"""Matched continuation of Persistent Forecast TUL and Encoder Reset."""
from pathlib import Path

import torch
from lab.tul_stages import model, restart
from lxtul.build import make_optimizer
from unpack import check, sha
from . import gate, local_inherit, reset
from .test_reset import check_live, check_persistence


class Resets:
    sources = ("reset.yaml", "reset_job.py", "reset.py", "local_inherit.py", "test_reset.py")

    @staticmethod
    def build(cfg, recipe, old, key):
        check(cfg.comparison == "reset" and tuple(cfg.arms) == reset.ARMS
              and cfg.parent == "learned_revision" and cfg.route_precision == "fp32"
              and cfg.forward_precision == recipe.precision == "bf16"
              and cfg.teacher == "detached_reset_fixed_point" and cfg.fp32_tol == 0.001
              and list(cfg.freeze) == ["embed", "lower", "upper"], "wrong reset configuration")
        m = model.build(recipe, cfg.parent)
        m.load_state_dict(old["models"][cfg.parent], strict=True)
        torch.manual_seed(cfg.adapter_seed)
        reset.attach(m, key, cfg.adapter)
        opt = (make_optimizer(m, recipe) if cfg.resume else
               local_inherit.inherit(m, recipe, old["opts"][cfg.parent]))
        active = {p for group in opt.param_groups for p in group["params"]}
        check(active == {p for p in m.parameters() if p.requires_grad},
              "frozen tensors in optimizer or missing trainable tensors")
        return m, opt

    @staticmethod
    def validate(cfg, recipe, data, models, wb):
        ids, keep, web, draws = gate.batch(recipe, data, cfg.start)
        rows = torch.stack((web.nonzero()[0, 0], (~web).nonzero()[0, 0]))
        results, matched = {}, {}
        with torch.compiler.set_stance("force_eager"):
            for key, m in models.items():
                m.backbone.set_step(recipe.base_updates + cfg.start)
                print("Checking live resets", key, flush=True)
                result = check_live(m.eval(), ids[rows], draws[rows], keep[rows],
                                    tol=cfg.fp32_tol, matched=matched)
                check(result["resets"] > 0 and (result["teacher_passes"] == 0) == (key == reset.ENCODER),
                      "no active reset or wrong teacher")
                result.update(check_persistence(m, ids[rows[:1]], draws[rows[:1]], tol=cfg.fp32_tol))
                results[key] = result
                print(key, result, flush=True)
                m.train()
        path = Path(cfg.out) / "parity.json"
        restart.seal(path, results)
        wb.log({"parity": results}, step=cfg.start)
        return dict(path=str(path), sha=sha(path))

    @staticmethod
    def objective(cfg, m, ids, u, keep, shared):
        loss, ce, stats = reset.objective(m, ids, u, keep, matched=shared)
        return loss, ce, stats, shared["local"], shared["full"]
