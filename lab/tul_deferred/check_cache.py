#!/usr/bin/env python
"""CPU contract test against the pinned seed-one parent, without training.

Run with the usual Parcae PYTHONPATH and CUDA_VISIBLE_DEVICES empty.
This checks a deliberately manipulated gate, not its quality as a policy.
"""
import copy
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

import score_active as ref
from lab.tul_deferred.benchmark import parity
from lab.tul_deferred.model import attach, packed, rating
from unpack import conditions


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = OmegaConf.load(Path(__file__).with_name("deferred.yaml"))
    cfg.device = "cpu"
    cfg.validation.prefix = 136  # 34 records, then 31 appends including a group wrap.
    v = cfg.validation
    ref.check(v.targets == 128, "expected 128 outputs")
    torch.random.default_generator.manual_seed(cfg.seed)
    base, _ = ref.parent(cfg, "cpu")
    base.eval().requires_grad_(False)
    models = {"all_active": base}
    for name in ("delayed", "triggered"):
        models[name] = attach(copy.deepcopy(base), cfg, name).eval().requires_grad_(False)
    source = np.load(Path(cfg.stream) / "tokens.npy", mmap_mode="r")
    lengths = np.load(Path(cfg.stream) / "lengths.npy", mmap_mode="r")
    row = np.flatnonzero(lengths.reshape(-1) >= v.prefix + v.targets)[0]
    ids = torch.from_numpy(source.reshape(-1, source.shape[-1])[row:row+1, :v.prefix+v.targets]
                           .astype(np.int64))
    triggered = models["triggered"]
    layer = triggered.trigger.net[-1]
    ref.check(not layer.weight.count_nonzero() and not layer.bias.count_nonzero(),
              "expected zero-initialized trigger")
    delayed, _ = packed(models["delayed"], ids)
    initial, actions = packed(triggered, ids)
    ref.check(not actions.any() and torch.equal(delayed, initial), "zero trigger differs from hold")

    # Test-only intervention. Set nonzero weights and center the logits on this
    # fixture to require both routes. Freeze that gate before any perturbation.
    # Nothing here writes a model, calibrates training or estimates quality.
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
    layer.weight.normal_(generator=rng, std=layer.in_features**-0.5)
    first = conditions(triggered, ids, "refresh")[:, :, 0]
    words = ids[:, 8:].reshape(1, -1, 8)
    raw = rating(triggered, first, words[:, :, :4])[:, v.prefix // 8 - 1:]
    layer.bias.fill_(-raw.quantile(0.5))
    checks = parity(cfg, models, ids)
    fp32 = checks["fp32"]
    ref.check(0 < fp32["triggered_paired"]["selected"] < v.targets // 8, "inactive test gate")
    ref.check(fp32["delayed_paired"]["calls"] == 111 and fp32["delayed_paired"]["pairs"] == 15
              and fp32["delayed_serial"]["calls"] == 186, "wrong terminal settlement")
    for dtype, report in checks.items():
        for path, metrics in report.items():
            if isinstance(metrics, dict):
                print(dtype, path, {k: val for k, val in metrics.items()
                                    if k not in ("dispatch_widths", "mask")}, flush=True)


if __name__ == "__main__":
    main()
