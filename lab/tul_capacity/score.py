"""Archive full-vocabulary losses on aligned last-256 targets and edited questions."""
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
from lab.tul_stages import quality
from unpack import check, sha

from .data import panel


@torch.no_grad()
def evaluate(cfg, recipe, m, stop):
    """Return raw losses and outcomes. Web evaluation has one window per document."""
    key = cfg.key
    x, u = panel(cfg.data, cfg.length)
    _, questions, arrays, files = quality._panels(recipe)
    # Discard the 12k web split. Only the original edited fixtures and question
    # positions are reused. These held-out web rows are an independent panel.
    arrays = {k:v for k,v in arrays.items() if k.endswith("_q")}
    v = OmegaConf.create(OmegaConf.to_container(recipe, resolve=True))
    v.validation.prefix, v.validation.targets = cfg.length-256, 256
    v.validation.eval_batch = cfg.eval_positions // cfg.length
    web = torch.as_tensor(x, device=v.device)
    arrays["web_targets"] = x[:, -256:].astype("<u2")
    stats = {}
    m.eval()
    # The inherited evaluators call the token embedding for every minibatch.
    # Check the operator flags and deadline there, including during causal replay.
    embed = m.transformer.wte if key == "flat14" else m.embed
    def before_batch(module, args):
        stop()
    hook = embed.register_forward_pre_hook(before_batch)
    try:
        with torch.compiler.set_stance("force_eager"), torch.autocast("cuda", dtype=torch.bfloat16):
            if key == "flat14":
                quality._reference(v, key, m, web, questions, arrays)
            else:
                stats["web"] = quality._run(v, key, m, web, torch.as_tensor(u, device=v.device),
                                            arrays, "web")
                # Draw one tape per question document and reuse it for all four renderings.
                generator = torch.Generator(device=v.device).manual_seed(v.policy.eval_draw_seed)
                for name, fixture in questions.items():
                    ids, q, _ = quality.ref.depth.cases(fixture)
                    tapes = torch.rand(v.documents, ids.shape[1], 2, device=v.device, generator=generator)
                    arrays[name+"_draws"] = tapes.cpu().numpy()
                    stats[name] = quality._run(v, key, m, torch.as_tensor(ids, device=v.device),
                                               tapes.repeat_interleave(4, dim=0), arrays, name,
                                               q=torch.as_tensor(q, device=v.device, dtype=torch.long))
    finally:
        hook.remove()
    arm = quality.prior._arm(v, arrays, key)
    stop()
    path = Path(cfg.out)/"scores.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], value)
    check(arrays["web_"+key].size == 512*256, "wrong web target count")
    return dict(quality=arm, routes=stats, prefix=v.validation.prefix, targets=v.validation.targets,
                questions={n:h for n,h in files.items() if n.endswith(".npz")}, sha=sha(path))
