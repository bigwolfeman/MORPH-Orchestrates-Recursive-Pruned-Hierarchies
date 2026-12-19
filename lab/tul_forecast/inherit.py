"""Extend the pinned Learned Revision MuonAdamW state after forecast.attach."""
from copy import deepcopy

from lxtul.build import make_optimizer


def _moment(tensor, parameter, expected, extra=0):
    if tensor.shape != expected or tensor.dtype != parameter.dtype:
        raise ValueError(f"moment mismatch: expected {expected}, {parameter.dtype}, "
                         f"got {tensor.shape}, {tensor.dtype}")
    if not extra:
        # A CPU rehearsal or two simultaneous children must not alias the parent.
        return tensor.detach().to(parameter.device, copy=True)
    result = parameter.new_zeros(expected[0] + extra, *expected[1:])
    result[:expected[0]].copy_(tensor.detach())
    return result


def inherit(model, recipe, parent_optimizer_state):
    """Return a normal optimizer with parent history and fresh forecast slots.

    The original checkpoint has positional parameter IDs, no names. Require the
    pinned parent registration order with forecast appended. The caller must
    check source and checkpoint digests before trusting this reconstruction.
    """
    names = {p: name for name, p in model.named_parameters()}
    added = set(model.forecast.parameters())
    if (not added or set(list(names)[-len(added):]) != added
            or any(not n.startswith("forecast.") for p, n in names.items() if p in added)
            or any(not p.requires_grad for p in names)):
        raise ValueError("expected an appended trainable forecast and no frozen parameters")
    opt = make_optimizer(model, recipe)
    old_groups = parent_optimizer_state["param_groups"]
    states = parent_optimizer_state["state"]
    consumed = set()
    cursor = 0
    if len(old_groups) > len(opt.param_groups):
        raise ValueError("missing parent optimizer group")
    for i, group in enumerate(opt.param_groups):
        params = group["params"]
        n = sum(p not in added for p in params)
        if any(p in added for p in params[:n]):
            raise ValueError("new parameters must follow inherited parameters in each group")
        kind = group["kind"]
        if i >= len(old_groups):
            if n or kind != "muon":
                raise ValueError("unexpected optimizer group after parent groups")
            # The pinned scheduler uses the same rates for every Muon shape.
            source = next(g for g in old_groups if g["kind"] == "muon")
        else:
            source = old_groups[i]
            if source["params"] != list(range(cursor, cursor+n)):
                raise ValueError(f"parent parameter order mismatch in group {i}")
            cursor += n
        dynamic = {"lr", "momentum", "weight_decay"} if kind == "muon" else {"lr"}
        for key in group.keys() - dynamic - {"params"}:
            if group[key] != source[key]:
                raise ValueError(f"parent optimizer group {i} differs in {key}")
        for key in dynamic:
            group[key] = deepcopy(source[key])
        if not n:
            continue
        if kind == "adamw":
            for p, index in zip(params[:n], source["params"], strict=True):
                if index not in states and names[p] == "lower.boundary.bias":
                    # Fixed lower groups never updated this AdamW parameter.
                    continue
                item = states.get(index, {})
                if set(item) != {"step", "m", "v"}:
                    raise ValueError(f"missing AdamW history for {names[p]}")
                opt.state[p] = dict(step=deepcopy(item["step"]),
                                    m=_moment(item["m"], p, p.shape),
                                    v=_moment(item["v"], p, p.shape))
                consumed.add(index)
        elif kind == "muon":
            # Muon stores one stack under the first parameter of each shape.
            p = params[0]
            index = source["params"][0]
            item = states.get(index, {})
            if set(item) != {"m", "v"} or any(q.shape != p.shape for q in params):
                raise ValueError(f"invalid Muon group for {names[p]}")
            h, w = p.shape
            variance = (n, h, 1) if h >= w else (n, 1, w)
            extra = len(params)-n
            opt.state[p] = dict(m=_moment(item["m"], p, (n,h,w), extra),
                                v=_moment(item["v"], p, variance, extra))
            consumed.add(index)
        else:
            raise ValueError(f"unsupported optimizer kind {kind}")
    if consumed != states.keys() or cursor + len(added) != len(names):
        raise ValueError("unmapped parent optimizer state or parameter")
    return opt
