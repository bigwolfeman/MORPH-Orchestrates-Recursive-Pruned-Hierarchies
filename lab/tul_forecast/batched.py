"""Batched, detached replay of fixed-pair TUL gate decisions.

Given a proposed route, score all decisions with the ordinary packed
six-pass cyclic reader and GDN2 decoder. The forecast for a decision at
position i depends only on decisions strictly before i. A simultaneous
update therefore fixes at least one more decision per row on each pass
in exact arithmetic. Return only a verified fixed point on the original
draws. Fail if floating-point differences prevent convergence.
"""
import torch

from lab.tul_stages import model as stages
from lab.tul_stages.model import probability, ragged
from unpack import check, token_loss

from . import forecast as fc


def _replay(model, ids, draws, keep):
    check(model.forecast.arm in fc.GATES and model.variant.local == "fixed"
          and model.variant.upper == "learned", "batched replay requires fixed pairs and a forecast gate")
    check(model.backbone._plan()[:2] == (16, 6), "unexpected cyclic schedule")
    check(keep.ndim == 2 and keep.size(1) > 0 and keep[:, 0].all(),
          "each row needs at least one scored token")
    # Encoder states and group ranks are independent of all upper decisions.
    # Start with the original gate, which already follows the seed schedule.
    trace = stages.plan(model, ids, draws, keep=keep)
    ends = trace.local_ends
    index = (ends - 1).clamp_min(0)
    _, logits, _ = model.upper(trace.group_means, valid=ends > 0)
    uniforms = draws[:, :, 1].gather(1, index)
    rank = (trace.local.long().cumsum(1) - 1).clamp_min(0)
    features = torch.zeros_like(trace.embeddings)
    # Only complete post-seed pairs can trigger full decisions. Slice before
    # padded groups in the encoder and exclude unpaired tails in every row.
    eligible = trace.local[:, 9::2, None]
    count = eligible.size(1)
    independent = model.forecast.arm == "encoder_gate"
    if independent:
        features[:, 9::2] = trace.group_means[:, 4:4+count].masked_fill(~eligible, 0)

    rounds = 0
    visited = {}
    for _ in range(count + 1):
        key = trace.full.detach().cpu().numpy().tobytes()
        if key in visited:
            raise RuntimeError(f"routing cycle of length {rounds-visited[key]} on pass {rounds}")
        visited[key] = rounds
        if not independent:
            base, gain = stages.conditions(model, trace)
            h, _ = ragged.decode(model.mouth, ids, keep, base, gain, trace.full,
                                 trace.local, trace.ends, model.design.min_mouth_bucket)
            # h[:,0] predicts the ninth word. The first eligible decision
            # follows the tenth word, using its prediction at h[:,1].
            features[:, 9::2] = h[:, 1::2].masked_fill(~eligible, 0)
            rounds += 1
        extra = model.forecast(ragged.take(features, index), trace.upper).squeeze(-1)
        prob = probability(logits + extra, model.design.logit_bound)
        high = torch.where(ends > 8, uniforms < prob, trace.upper_full)
        full = trace.local & high.gather(1, rank)
        if independent or torch.equal(full, trace.full):
            return fc.Evidence(features, full, trace.local), rounds
        # A changed full boundary changes the input bins, cyclic slot ranks,
        # detail masks and decoder resets. Rebuild all four on the next pass.
        full_ends, _ = ragged.pack_ends(full, model.design.full_bucket)
        trace = trace._replace(full=full, upper_full=high, ends=full_ends)
    raise RuntimeError(f"causal replay failed to converge in {rounds} passes")


@torch.no_grad()
def observe(model, ids, draws, keep, *, stats=None):
    """Return the same Evidence contract as forecast.observe for both gates."""
    training = model.training
    device = ids.device.type
    try:
        model.eval()
        # Small changes in bucket layout can round bf16 forecasts differently.
        # Evaluate the complete teacher and the policy on the same fp32 path.
        with torch.autocast(device, enabled=False), torch.compiler.set_stance("force_eager"):
            evidence, rounds = _replay(model, ids, draws, keep)
        if stats is not None:
            stats["teacher_passes"] = ids.new_tensor(rounds)
        return evidence
    finally:
        model.train(training)


def hidden(model, ids, draws, keep):
    """Differentiate through the packed decoder on the converged actions."""
    stats = {}
    evidence = observe(model, ids, draws, keep, stats=stats)
    with torch.autocast(ids.device.type, enabled=False):
        trace, _ = fc.route(model, ids, draws, keep, evidence, verify_actions=True)
    base, gain = stages.conditions(model, trace)
    h, padding = ragged.decode(model.mouth, ids, keep, base, gain, trace.full,
                               trace.local, trace.ends, model.design.min_mouth_bucket)
    trace.stats["padded_mouth"] = padding
    trace.stats.update(stats)
    return h, trace


def objective(model, ids, draws, keep):
    """Training entry point matching forecast.objective, with batched replay."""
    h, trace = hidden(model, ids, draws, keep)
    labels = ids[:, 8:].masked_fill(~keep, -100)
    ce = token_loss(model, h.unsqueeze(2), labels)
    policy = stages.policy_loss(trace, ce.detach(), keep, model.design)
    trace.stats["policy"] = policy.detach()
    return ce.sum() / keep.sum() + policy + trace.rate_penalty, ce.detach(), trace.stats
