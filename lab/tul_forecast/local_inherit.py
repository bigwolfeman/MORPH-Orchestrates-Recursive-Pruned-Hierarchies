"""Preserve Learned Revision history while fixing both boundary encoders."""
from copy import deepcopy

import torch
from lxtul.build import make_optimizer

from .inherit import inherit as extend


def _routing(model):
    if model.mouth.embed.weight is not model.embed.weight:
        raise ValueError("expected a shared routing and decoder token table")
    return {p for mod in (model.embed, model.lower, model.upper) for p in mod.parameters()}


def freeze(model):
    """Call after attaching the local adapter, including on every restart."""
    frozen = _routing(model)
    if any(not p.requires_grad and p not in frozen for p in model.parameters()):
        raise ValueError("unexpected frozen parameter outside routing and embeddings")
    for p in frozen:
        p.requires_grad_(False)
        p.grad = None
    return model


@torch.no_grad()
def inherit(model, recipe, parent_optimizer_state, *, frozen_subset=None):
    """Restore the full parent by position, then retain trainable rows by identity.

    The checkpoint has no parameter names. Reconstruct its layout with the
    pinned builder before removing any parameter. The returned optimizer has
    exactly the grouping of make_optimizer(frozen_model, recipe) on resume.
    """
    allowed = _routing(model)
    frozen = allowed if frozen_subset is None else set(frozen_subset)
    if not frozen <= allowed:
        raise ValueError("can only freeze tied embeddings or routing encoders")
    if frozen != {p for p in model.parameters() if not p.requires_grad}:
        raise ValueError("call freeze before inheriting local optimizer state")

    # Include frozen parameters only while reconstructing positional slots.
    # Never run the full optimizer. Muon can move a row even with no gradient.
    try:
        for p in frozen:
            p.requires_grad_(True)
        full = extend(model, recipe, parent_optimizer_state)
    finally:
        for p in frozen:
            p.requires_grad_(False)

    opt = make_optimizer(model, recipe)
    lookup = {p: group for group in full.param_groups for p in group["params"]}
    live = [p for group in opt.param_groups for p in group["params"]]
    if len(live) != len(set(live)) or set(live) != set(lookup) - frozen:
        raise ValueError("child optimizer must include exactly the trainable parameters")

    for group in opt.param_groups:
        params = group["params"]
        if not params:
            continue
        source = lookup[params[0]]
        old = source["params"]
        if group["kind"] != source["kind"] or any(lookup[p] is not source for p in params):
            raise ValueError("incompatible parent and child groups")
        group.update({k: deepcopy(v) for k, v in source.items() if k != "params"})
        if group["kind"] == "adamw":
            for p in params:
                if p in full.state:
                    opt.state[p] = full.state[p]
            continue

        # New shapes start without history. An existing shape stores both
        # stacks under its original first parameter, which may now be frozen.
        slot = full.state.get(old[0])
        if slot is None:
            if not set(params).issubset(model.forecast.parameters()):
                raise ValueError("missing inherited Muon stack")
            continue
        if len(params) == len(old) and all(a is b for a, b in zip(params, old, strict=True)):
            opt.state[params[0]] = slot
        else:
            rank = {p: i for i, p in enumerate(old)}
            rows = torch.tensor([rank[p] for p in params], device=params[0].device)
            opt.state[params[0]] = {k: v.index_select(0, rows) for k, v in slot.items()}
    return opt
