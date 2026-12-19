"""Train two independent boundary trajectories on each teacher-forced row.

Both arms use the same decoder, number of trajectories, CE and rate penalty.
Only the detached baseline for the two routing heads differs. The caller
supplies distinct source rows and independent draws on the replica axis.
"""
import torch
from torch.nn import functional as F

from lab.tul_stages import model as stages


@torch.no_grad()
def advantages(ce, keep, *, sibling: bool):
    """Detached future cost at each decision, indexed by the just-seen word.

    CE has shape [documents, 2, scored width]. Tokens 0..7 are the same
    fixed seed as in the original two-stage objective. A decision at token
    i can affect the loss on token i+1, never the loss on i itself.
    """
    if (ce.ndim != 3 or ce.size(0) < 2 or ce.size(1) != 2 or ce.size(2) < 1
            or not ce.is_floating_point() or keep.dtype != torch.bool
            or keep.shape != (ce.size(0), ce.size(2)) or not isinstance(sibling, bool)):
        raise ValueError("need [B,2,T-8] costs, [B,T-8] mask, B>=2, and a Boolean sibling mode")
    valid = keep[:, None, :]
    costs = ce.masked_fill(~valid, 0)
    if sibling:
        baseline = costs.flip(1)
    else:
        # Exclude both replicas of the same source. At a position with no
        # valid peer the baseline is zero, as in the original controller.
        # Prefix and suffix sums exclude own costs even in finite precision.
        totals = costs.sum(1)
        left = totals[:-1].cumsum(0)
        right = totals[1:].flip(0).cumsum(0).flip(0)
        others = F.pad(left, (0, 0, 1, 0)) + F.pad(right, (0, 0, 0, 1))
        count = 2 * (keep.sum(0) - keep.long())
        baseline = (others / count.clamp_min(1))[:, None, :]
    centered = (costs - baseline).masked_fill(~valid, 0)
    future = centered.flip(2).cumsum(2).flip(2)
    return F.pad(future[:, :, 1:], (8, 1))


def policy_loss(trace, ce, keep, design, *, sibling: bool):
    """Weight local and upper action scores by cost at the same token clock."""
    advantage = advantages(ce, keep, sibling=sibling).flatten(0, 1)
    # Upper-stage actions use group ranks. Their ends are exclusive token
    # counts, with zero for padding. The fixed seed has zero advantage.
    upper = advantage.gather(1, (trace.local_ends - 1).clamp_min(0))
    total = (trace.local_logp * advantage).sum() + (trace.upper_logp * upper).sum()
    return design.policy_weight * total / (design.return_scale * 2 * keep.sum().clamp_min(1))


def objective(model, ids, draws, keep, *, sibling: bool):
    """Return scalar objective, detached per-token CE [B,2,T-8], and paired totals."""
    if ids.ndim != 2 or ids.dtype != torch.long:
        raise ValueError("expected long token IDs with shape [B,T]")
    b, t = ids.shape
    if (b < 2 or t <= 8 or draws.shape != (b, 2, t, 2) or not draws.is_floating_point()
            or keep.shape != (b, t - 8) or keep.dtype != torch.bool or not isinstance(sibling, bool)):
        raise ValueError("expected B>=2 rows, two independent [T,2] draws per row and [B,T-8] mask")
    if model.variant.local != "learned" or model.variant.upper != "learned":
        raise ValueError("paired training requires both learned boundary policies")
    tokens = ids.repeat_interleave(2, dim=0)
    mask = keep.repeat_interleave(2, dim=0)
    hidden, trace = stages.hidden(model, tokens, draws.flatten(0, 1), keep=mask, return_plan=True)
    labels = tokens[:, 8:].masked_fill(~mask, -100)
    losses = stages.token_loss(model, hidden.unsqueeze(2), labels)
    ce = losses.detach().view(b, 2, t - 8)
    policy = policy_loss(trace, ce, keep, model.design, sibling=sibling)
    loss = losses.sum() / mask.sum() + policy + trace.rate_penalty
    return loss, ce, dict(trace.stats, policy=policy.detach())
