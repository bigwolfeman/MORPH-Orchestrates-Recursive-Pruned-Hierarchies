"""Carry a detached forecast into the next thought across a full close.

The cyclic states and cheap correction gains do not depend on this signal.
A segment's final forecast depends on its own incoming condition, which
can depend only on the preceding segment. Solve all segments in parallel
on fixed routes, retaining the original six-pass cyclic forward exactly once.
"""
import torch

from lab.tul_stages import model as stages
from lab.tul_stages.model import probability, ragged
from unpack import check, token_loss
from . import forecast as fc
from .local_inherit import freeze


ENCODER = "encoder_reset"
ARMS = (fc.PERSIST, ENCODER)


def attach(model, arm, cfg):
    """Use the same parameterization and frozen routes in both arms."""
    check(arm in ARMS, "unknown reset arm")
    fc.attach(model, fc.PERSIST, cfg)
    model.forecast.arm = arm
    return freeze(model)


class ResetDecoder(fc.ForecastDecoder):
    """Consume each word once. Modify the incoming base only after a full close."""

    def __init__(self, model, prefix, outputs, *, capture=False, disable=False):
        check(model.forecast.arm in ARMS, "expected a reset model")
        super().__init__(model, prefix, outputs, capture=capture, disable=disable)

    def _commit(self, draw, forecast, scores):
        m, end = self.model, self.cursor
        context, _, self.lower_state = m.lower.step(m.embed(self.ids[:, end-1]), self.lower_state)
        n = end - self.bb.end
        self.pending[:, n-1].copy_(context)
        if end % 2:
            return
        self.local[0, end-1] = True
        self.local_count += 1
        group = self.pending[:, self.last_local-self.bb.end:n]
        self.last_local = end
        mean = group.float().mean(1).to(context.dtype)
        upper, score, self.upper_state = m.upper.step(mean, self.upper_state)
        group.add_((upper - mean)[:, None])
        prob = probability(score[0], self.limit)
        if self.capture:
            self.original[end-1] = self.adjusted[end-1] = prob
        if not bool(draw[1] < prob):
            # _correct modulates the modified base until a full close replaces it.
            self._correct(upper)
            return
        self.full[0, end-1] = True
        self.last_full_rank = self.local_count
        bins = ragged.segment_means(self.pending[:, :n], self.ids.new_full((1, 1), n), bins=4)
        self._full(m.chunk_in(bins), end)
        if not self.disable:
            source = mean if m.forecast.arm == ENCODER else forecast
            if self.capture:
                self.features[:, end-1].copy_(source)
            self.base = self.base * (1 + m.forecast(source, upper))
            self.condition = self.base


@torch.no_grad()
def route(model, ids, draws, keep, *, matched=None):
    check(model.forecast.arm in ARMS and model.variant.local == "fixed"
          and model.variant.upper == "learned", "expected fixed pairs and learned upper boundaries")
    check(not any(p.requires_grad for mod in (model.lower, model.upper, model.embed)
                  for p in mod.parameters()), "reset encoders and token table must be frozen")
    check(keep.ndim == 2 and keep.size(1) > 0 and keep[:, 0].all(), "empty scored row")
    with torch.autocast(ids.device.type, enabled=False):
        trace = stages.plan(model, ids, draws, keep=keep)
    if matched is not None:
        if not matched:
            matched.update(local=trace.local, full=trace.full)
        else:
            check(torch.equal(matched["local"], trace.local) and torch.equal(matched["full"], trace.full),
                  "different local or full boundaries")
    return trace


def _decode(model, ids, keep, trace, base, gain):
    return ragged.decode(model.mouth, ids, keep, base, gain, trace.full, trace.local,
                         trace.ends, model.design.min_mouth_bucket)


def _incoming(model, base, source, upper, invalid):
    return base * (1 + model.forecast(source, upper).masked_fill(invalid, 0))


def _last_predictions(hidden, ends, invalid):
    # h[:, 0] predicts word 9. An exclusive end e closes after word e.
    return ragged.take(hidden, (ends-9).clamp_min(0)).masked_fill(invalid, 0)


@torch.no_grad()
def _teacher(model, ids, keep, trace, base, gain, upper, invalid):
    """Solve the triangular recurrence. Every pass fixes another full close.

    A fixed layout is important. No gate is resampled, and all segment
    shapes stay the same, including on the final differentiable pass.
    """
    depth = int((trace.ends > 8).sum(1).max())
    if not depth:
        return torch.zeros_like(upper), 0
    current = base.float()
    for iteration in range(1, depth + 2):
        h, _ = _decode(model, ids, keep, trace, current, gain)
        source = _last_predictions(h, trace.ends, invalid)
        proposed = _incoming(model, base, source, upper, invalid)
        if torch.equal(proposed, current):
            return source, iteration
        current = proposed
    raise RuntimeError(f"reset replay failed to converge across {depth} full closes")


def hidden(model, ids, draws, keep, *, matched=None, capture=None):
    """A shared dictionary per batch enforces equal masks across both arms."""
    trace = route(model, ids, draws, keep, matched=matched)
    base, gain = stages.conditions(model, trace)
    # Full closes are a subset of the fixed pairs. Gather by packed rank
    # so even a heavily padded batch never reads past its last real pair.
    rank = (trace.ends // 2 - 1).clamp_min(0)
    upper = ragged.take(trace.upper, rank)
    invalid = (trace.ends <= 8)[..., None]
    if model.forecast.arm == ENCODER:
        source = ragged.take(trace.group_means, rank).masked_fill(invalid, 0)
        passes = 0
    else:
        device = ids.device.type
        # Keep the no-grad teacher's casts out of the trainable mouth.
        with torch.autocast(device, enabled=torch.is_autocast_enabled(device),
                            dtype=torch.get_autocast_dtype(device), cache_enabled=False):
            source, passes = _teacher(model, ids, keep, trace, base.detach(), gain.detach(), upper, invalid)
    if capture is not None:
        capture["source"] = source
    incoming = _incoming(model, base, source, upper, invalid)
    h, padding = _decode(model, ids, keep, trace, incoming, gain)
    if passes:
        check(torch.equal(_last_predictions(h.detach(), trace.ends, invalid), source),
              "differentiable reset pass disagreed with detached teacher")
    trace.stats.update(padded_mouth=padding, teacher_passes=ids.new_tensor(passes),
                       teacher_tokens=passes * (trace.stats["n_scored"] + padding),
                       n_resets=(trace.ends > 8).sum())
    return h, trace


def objective(model, ids, draws, keep, *, matched=None):
    h, trace = hidden(model, ids, draws, keep, matched=matched)
    labels = ids[:, 8:].masked_fill(~keep, -100)
    ce = token_loss(model, h.unsqueeze(2), labels)
    policy = stages.policy_loss(trace, ce.detach(), keep, model.design)
    trace.stats["policy"] = policy.detach()
    return ce.sum() / keep.sum() + policy + trace.rate_penalty, ce.detach(), trace.stats
