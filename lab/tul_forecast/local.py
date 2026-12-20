"""Local-only corrections on a frozen fixed-pair routing policy.

A full close resets both the mouth and the correction. All segments can
therefore replay in parallel, even if their token offsets differ. At depth
d each surviving segment consumes the two words since the previous local
close, then uses the prediction of the second word to correct the next pair.
The detached teacher shares the differentiable pass's six-pass conditions.
"""
import torch
from torch.nn import functional as F

from lab.tul_stages import model as stages
from lab.tul_stages.cache import _Mouth
from lab.tul_stages.model import probability, ragged
from unpack import check, token_loss

from . import forecast as fc
from .local_inherit import freeze


ENCODER = "encoder_correction"
ARMS = (*fc.LOCAL, ENCODER)


def attach(model, arm, cfg):
    """Append the same projection to all three arms and freeze before optimization."""
    check(arm in ARMS, "unknown local correction arm")
    fc.attach(model, "hidden_correction" if arm == ENCODER else arm, cfg)
    model.forecast.arm = arm
    return freeze(model)


def _source(model, mean, prediction, word, scores=None):
    arm = model.forecast.arm
    if arm == ENCODER:
        return mean
    if arm == "hidden_correction":
        return prediction
    check(arm == "commitment_residual" and scores is not None, "missing residual logits")
    return fc.residual(model, scores, word)


class LocalDecoder(fc.ForecastDecoder):
    """Live cache. Capture only inputs at corrections, never at full closes."""

    def __init__(self, model, prefix, outputs, *, capture=False, disable=False):
        check(model.forecast.arm in ARMS, "expected a local correction model")
        super().__init__(model, prefix, outputs, capture=capture, disable=disable)

    def _commit(self, draw, forecast, scores):
        m, end = self.model, self.cursor
        word = self.ids[:, end - 1]
        context, _, self.lower_state = m.lower.step(m.embed(word), self.lower_state)
        n = end - self.bb.end
        self.pending[:, n - 1].copy_(context)
        if end % 2:
            return
        self.local[0, end - 1] = True
        self.local_count += 1
        group = self.pending[:, self.last_local - self.bb.end:n]
        self.last_local = end
        mean = group.float().mean(1).to(context.dtype)
        upper, score, self.upper_state = m.upper.step(mean, self.upper_state)
        group.add_((upper - mean)[:, None])
        prob = probability(score[0], self.limit)
        if self.capture:
            self.original[end - 1] = self.adjusted[end - 1] = prob
        if bool(draw[1] < prob):
            self.full[0, end - 1] = True
            self.last_full_rank = self.local_count
            bins = ragged.segment_means(self.pending[:, :n], self.ids.new_full((1, 1), n), bins=4)
            self._full(m.chunk_in(bins), end)
            return
        self._correct(upper)
        if not self.disable:
            source = _source(m, mean, forecast, word, scores)
            if self.capture:
                self.features[:, end - 1].copy_(source)
            self.condition = self.condition + self.base * m.forecast(source, upper)


class _ActiveMouth(_Mouth):
    """Retire the shortest segments without moving the surviving GDN2 states."""

    def trim(self, size):
        self.cond = self.cond[:size]
        for layer in self.layers:
            layer.history = layer.history[:size]
            layer.state = layer.state[:size * layer.mixer.cfg.heads]


@torch.no_grad()
def route(model, ids, draws, keep, *, matched=None):
    """Use one empty matched dict per batch to assert identical actions across arms."""
    check(model.forecast.arm in ARMS and model.variant.local == "fixed"
          and model.variant.upper == "learned", "local replay requires fixed pairs")
    check(not any(p.requires_grad for module in (model.embed, model.lower, model.upper)
                  for p in module.parameters()), "routing parameters must be frozen")
    check(keep.ndim == 2 and keep.size(1) > 0 and keep[:, 0].all(),
          "each row needs a scored token")
    with torch.autocast(ids.device.type, enabled=False):
        trace = stages.plan(model, ids, draws, keep=keep)
    if matched is not None:
        if not matched:
            matched.update(local=trace.local, full=trace.full)
        else:
            check(torch.equal(matched["local"], trace.local)
                  and torch.equal(matched["full"], trace.full), "different local or full boundaries")
    return trace


def _scan(model, ids, keep, trace, base, gain, features):
    # For a segment beginning after token s, local-only closes occur at
    # s+2, s+4, ... strictly before the next full close. If there is no
    # next full close, charge a local close even on the last real token.
    ends = trace.ends
    following = F.pad(ends[:, 1:], (0, 1))
    lengths = keep.long().sum(1, keepdim=True) + 8
    limit = torch.where(following > 0, following - 1, lengths)
    counts = ((limit - ends) // 2).masked_fill(ends < 8, 0)
    sorted_counts, order = counts.flatten().sort(descending=True, stable=True)
    sizes = sorted_counts.tolist()
    active = len(sizes)
    while active and sizes[active - 1] == 0:
        active -= 1
    if not active:
        return 0, 0
    order = order[:active]
    row = order // ends.size(1)
    start = ends.flatten()[order]
    initial = base.flatten(0, 1)[order]
    condition = initial
    decoder = _ActiveMouth(model.mouth)
    decoder.begin(initial, ids.new_empty((active, 0)))
    table = None
    if model.forecast.arm == "commitment_residual":
        table = model.embed.weight[:model.cfg.vocab_size]
        if torch.is_autocast_enabled(ids.device.type):
            table = table.to(torch.get_autocast_dtype(ids.device.type))

    for depth in range(1, sizes[0] + 1):
        rows = row[:active]
        pos = start[:active] + 2 * depth - 1
        # Only the first word has entered the mouth at prediction time.
        predicted = decoder.advance_with(ids[rows, pos - 1], condition)
        scores = (predicted @ table.T).float() if table is not None else None
        word = ids[rows, pos]
        source = _source(model, None, predicted, word, scores)
        features[rows, pos] = source.to(features.dtype)
        del scores
        while active and sizes[active - 1] == depth:
            active -= 1
        if active:
            decoder.trim(active)
            rows = row[:active]
            rank = pos[:active] // 2
            extra = model.forecast(source[:active], trace.upper[rows, rank])
            root = initial[:active]
            condition = root * (1 + gain[rows, rank]) + root * extra
            decoder.advance_with(word[:active], condition)
    return sizes[0], sum(sizes)


@torch.no_grad()
def _features(model, ids, keep, trace, base, gain):
    features = torch.zeros_like(trace.embeddings)
    if model.forecast.arm == ENCODER:
        eligible = trace.local[:, 9::2] & ~trace.full[:, 9::2]
        fc.encoder_features(features, trace, eligible[..., None])
        return features, 0, 0
    # Never cache no-grad weight casts for the later differentiable mouth.
    training = model.mouth.training
    device = ids.device.type
    try:
        model.mouth.eval()
        with torch.autocast(device, enabled=torch.is_autocast_enabled(device),
                            dtype=torch.get_autocast_dtype(device), cache_enabled=False):
            depth, pairs = _scan(model, ids, keep, trace, base.detach(), gain.detach(), features)
    finally:
        model.mouth.train(training)
    return features, depth, pairs


def hidden(model, ids, draws, keep, *, matched=None, capture=None):
    """One original cyclic forward, a detached local replay and a packed decoder."""
    trace = route(model, ids, draws, keep, matched=matched)
    return from_route(model, ids, keep, trace, capture=capture)


def from_route(model, ids, keep, trace, *, capture=None):
    """Use the same decoder whether or not the route has trainable inputs."""
    base, gain = stages.conditions(model, trace)
    features, depth, pairs = _features(model, ids, keep, trace, base, gain)
    if capture is not None:
        capture["features"] = features
    ends = trace.local_ends
    inputs = ragged.take(features, (ends - 1).clamp_min(0))
    extra = model.forecast(inputs, trace.upper)
    gain = gain + extra.masked_fill(((ends <= 8) | trace.upper_full)[..., None], 0)
    h, padding = ragged.decode(model.mouth, ids, keep, base, gain, trace.full,
                               trace.local, trace.ends, model.design.min_mouth_bucket)
    trace.stats.update(padded_mouth=padding, teacher_passes=ids.new_tensor(depth),
                       teacher_pairs=ids.new_tensor(pairs))
    return h, trace


def objective(model, ids, draws, keep, *, matched=None):
    h, trace = hidden(model, ids, draws, keep, matched=matched)
    labels = ids[:, 8:].masked_fill(~keep, -100)
    ce = token_loss(model, h.unsqueeze(2), labels)
    # Keep the stage metric definitions. Both policy terms are constant
    # with respect to the trainable weights because routing is frozen.
    policy = stages.policy_loss(trace, ce.detach(), keep, model.design)
    trace.stats["policy"] = policy.detach()
    return ce.sum() / keep.sum() + policy + trace.rate_penalty, ce.detach(), trace.stats
