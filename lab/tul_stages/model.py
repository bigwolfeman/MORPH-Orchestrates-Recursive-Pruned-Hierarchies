"""Train two causal boundaries in token space over the six-pass TUL core.

An event at index i sees token i and may first affect prediction i+1.
Only completed full records enter the original cyclic loop. An earlier
local close changes the gain on the current condition, without resetting
the GDN2 decoder. Both recurrent grouping encoders persist across closes.
"""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import score_active as ref
from placement import detail_read
from unpack import token_loss
from lab.tul_stores.encoder import ContextEncoder, _scan
from . import ragged


class Stage(ContextEncoder):
    """Run the same contextual recurrence with identity steps in padded lanes."""

    def forward(self, x, state=None, valid=None):
        raw = x.float()
        rms = (raw.square().mean(-1, keepdim=True) + self.eps).sqrt()
        candidate, update = self.project((raw / rms).to(x.dtype)).float().chunk(2, -1)
        candidate, gate = candidate.tanh(), update.sigmoid()
        if valid is not None:
            gate = gate.masked_fill(~valid[..., None], 0)
        if state is None:
            state = raw.new_zeros(len(x), self.hidden)
        memory = _scan(1 - gate, gate * candidate, state)
        features = F.rms_norm(memory, (self.hidden,), eps=self.eps)
        offset = self.output(features.to(x.dtype))
        context = (raw + self.residual_scale * rms * offset.float()).to(x.dtype)
        with torch.autocast(x.device.type, enabled=False):
            z = torch.cat((memory, candidate - memory), -1)
            logits = self.boundary(z).squeeze(-1)
        if valid is not None:
            context = context.masked_fill(~valid[..., None], 0)
            logits = logits.masked_fill(~valid, 0)
        return context, logits, memory[:, -1].clone()


class Correction(nn.Module):
    """Bounded multiplicative residual on the projected thought.

    A full close resets this small state to zero, and a local-only close
    updates it. Even with a large gap an absent thought supplies zero.
    """

    def __init__(self, dim, out_dim, d):
        super().__init__()
        self.width, self.scale, self.eps = d.correction_width, d.correction_scale, d.eps
        self.project = nn.Linear(dim, 2 * self.width)
        self.out = nn.Linear(self.width, out_dim, bias=False)
        nn.init.zeros_(self.project.bias[:self.width])
        nn.init.constant_(self.project.bias[self.width:], d.update_bias)

    def forward(self, upper, state=None, full=None, valid=None):
        z = F.layer_norm(upper.float(), (upper.size(-1),), eps=self.eps)
        value, gate = self.project(z).float().chunk(2, -1)
        gate = gate.sigmoid()
        if valid is not None:
            gate = gate.masked_fill(~valid[..., None], 0)
        keep, write = 1 - gate, gate * value.tanh()
        if full is not None:
            keep = keep.masked_fill(full[..., None], 0)
            write = write.masked_fill(full[..., None], 0)
        if state is None:
            state = value.new_zeros(len(value), self.width)
        hist = _scan(keep, write, state)
        return self.scale * self.out(hist).float().tanh(), hist[:, -1].clone()

    def step(self, upper, state=None):
        """One *local-only* close. The full-close path clears state directly."""
        gain, next_state = self(upper[:, None], state)
        return gain[:, 0], next_state


def attach(model, cfg, key):
    d, v = cfg.design, cfg.variants[key]
    ref.check(d.prefix == 8 and d.fixed_seed and d.local_interval == d.upper_interval == 2
              and d.local_bucket > 0 and d.full_bucket > 0 and d.full_bucket % 16 == 0
              and d.min_mouth_bucket >= 1 and not d.min_mouth_bucket & (d.min_mouth_bucket - 1)
              and d.input_width == model.embed.weight.size(1) and len(model.mouth.blocks) == 2
              and model.mouth.context == 0 and model.detail.kind == "full"
              and model.backbone.schedule.grad_passes == 2 and model.backbone._plan()[:2] == (16, 6)
              and v.local in ("learned", "fixed") and v.upper in ("learned", "fixed")
              and d.target_local == 0.5 and d.target_full == 0.25
              and d.logit_bound > 0 and d.return_scale > 0 and 0 < d.correction_scale < 1
              and d.return_horizon == "document_suffix" and d.baseline == "leave_one_row_out_at_token"
              and d.loss == "next_token" and d.boundary_init == "zero" and d.upper_input == "mean_context"
              and d.full_input == "ordered_bins_plus_upper_residual"
              and d.correction == "recurrent_multiplicative" and d.terminal == "charge_actual_closes",
              "unsupported TUL stage recipe")
    model.design, model.variant = d, v
    for name in ("lower", "upper"):
        layer = Stage(d.input_width, d.hidden, update_bias=d.update_bias,
                      residual_scale=d.residual_scale, eps=d.eps)
        nn.init.zeros_(layer.boundary.weight)
        setattr(model, name, layer)
    model.correction = Correction(d.input_width, model.mouth.place_embedding.size(-1), d)
    return model.to(model.embed.weight.device)


def build(cfg, key):
    torch.manual_seed(cfg.seed)
    model, _ = ref.parent(cfg, "cpu")
    torch.manual_seed(cfg.seed)
    return attach(model, cfg, key).to(cfg.device).train()


def watch(model):
    weights = dict(lower=model.lower.project.weight, upper=model.upper.project.weight,
                   correction=model.correction.out.weight,
                   core=model.backbone.blocks[0].q_proj.weight, reader=model.detail.gate,
                   mouth=model.mouth.cond_proj.weight)
    if model.variant.local == "learned":
        weights["local_policy"] = model.lower.boundary.weight
    if model.variant.upper == "learned":
        weights["upper_policy"] = model.upper.boundary.weight
    return weights


class Plan(NamedTuple):
    local: Tensor          # [B,T] close after the committed token
    full: Tensor           # [B,T] subset of local
    local_ends: Tensor     # [B,L] exclusive token counts, zero in unused positions
    ends: Tensor           # [B,C] exclusive token counts at full closes
    upper_full: Tensor     # [B,L] full decisions in local-group coordinates
    embeddings: Tensor
    contextual: Tensor
    group_means: Tensor
    upper: Tensor
    local_logp: Tensor
    upper_logp: Tensor
    rate_penalty: Tensor
    stats: dict


def probability(logits, bound):
    """Boundary probabilities for the cached and packed paths."""
    return (bound * torch.tanh(logits / bound)).sigmoid()


def _choose(mode, logits, draws, fixed, seed, valid, bound, override=None):
    free = valid & ~seed
    if mode == "fixed":
        p = fixed.float()
        choice = valid & fixed
        logp = torch.zeros_like(logits)
    else:
        p = probability(logits, bound)
        sampled = draws < p if override is None else override
        choice = valid & torch.where(seed, fixed, sampled)
        logp = torch.where(choice, p, 1 - p).log().masked_fill(~free, 0)
    rate = (p * free).sum() / free.sum().clamp_min(1)
    return choice, logp, rate


def plan(model, ids, draws, keep=None, local_override=None):
    b, t = ids.shape
    if t <= 8 or ids.dtype != torch.long or draws.shape != (b, t, 2) or not draws.is_floating_point():
        raise ValueError("expected long tokens [B,T>8] and uniform draws [B,T,2]")
    d, v = model.design, model.variant
    pos = torch.arange(1, t+1, device=ids.device)
    seed = pos <= 8
    if keep is None:
        keep = torch.ones((b, t-8), device=ids.device, dtype=torch.bool)
    if keep.shape != (b, t-8) or keep.dtype != torch.bool:
        raise ValueError("keep must be a boolean [B,T-8] prefix mask")
    valid = F.pad(keep, (8, 0), value=True)
    legal = (keep[:, :-1] | ~keep[:, 1:]).all()
    fixed_low = pos % 2 == 0
    if local_override is not None:
        if (v.local != "learned" or local_override.shape != ids.shape
                or local_override.dtype != torch.bool):
            raise ValueError("local override requires learned [B,T] Boolean actions")
        legal = (legal & (local_override[:, :8] == fixed_low[:8]).all()
                 & ~(local_override & ~valid).any())
    emb = model.embed(ids)
    context, low_logits, _ = model.lower(emb, valid=valid)
    local, low_lp, low_rate = _choose(v.local, low_logits, draws[:, :, 0], fixed_low, seed,
                                      valid, d.logit_bound, local_override)
    local_ends, nlow = ragged.pack_ends(local, d.local_bucket, ~legal)
    means = ragged.segment_means(context, local_ends)
    active = local_ends > 0
    upper, high_logits, _ = model.upper(means, valid=active)
    rank = torch.arange(1, local_ends.size(1) + 1, device=ids.device)
    high_draw = draws[:, :, 1].gather(1, (local_ends-1).clamp_min(0))
    high, high_lp, high_rate = _choose(v.upper, high_logits, high_draw, rank % 2 == 0,
                                        local_ends <= 8, active, d.logit_bound)
    last = local.long().cumsum(1)
    full = local & high.gather(1, (last-1).clamp_min(0))
    ends, nfull = ragged.pack_ends(full, d.full_bucket)
    # Penalize expected batch rates away from their target, without any
    # per-row quota. The full rate is conditional on forming a local group.
    rate = d.rate_weight * ((low_rate / d.target_local - 1).square()
                            + (low_rate * high_rate / d.target_full - 1).square())
    last_end = ends.amax(1)
    stats = dict(
        n_tokens=valid.sum(), n_scored=keep.sum(), n_local=nlow.sum(), n_full=nfull.sum(),
        n_correction=nlow.sum() - nfull.sum(), padded_local=local_ends.numel()-nlow.sum(),
        padded_full=ends.numel()-nfull.sum(), padded_tokens=valid.numel()-valid.sum(),
        open_tokens=(valid.long().sum(1)-local_ends.amax(1)).sum(),
        open_groups=(local_ends > last_end[:, None]).sum(), rate=rate.detach(),
    )
    return Plan(local, full, local_ends, ends, high, emb, context, means, upper,
                low_lp, high_lp, rate, stats)


def records(model, trace):
    """Combine all closed local groups in order, retaining the original four bins."""
    # Attribute each upper-layer residual to each token in that group.
    # It only enters the core at a full close, never before that group's end.
    ordinal = trace.local.long().cumsum(1) - trace.local.long()
    delta = trace.upper - trace.group_means
    members = ragged.take(delta, ordinal.clamp_max(delta.size(1)-1))
    bins = ragged.segment_means(trace.contextual + members, trace.ends, bins=4)
    return model.chunk_in(bins).masked_fill((trace.ends == 0)[..., None], 0)


def conditions(model, trace):
    def retrieve(states, source):
        # HistoryDetail uses four-wide tiles. A final partial tile is
        # projected, but no read can see any position beyond its end.
        source = F.pad(source, (0, 0, 0, -source.size(1) % 4))
        return detail_read(model.detail, states, *model.detail.project(source), trace.ends)

    retrieve.kind = model.detail.kind
    z = model.backbone(records(model, trace), detail_input=(retrieve, trace.embeddings))
    base = model.mouth.cond(z)
    gain, _ = model.correction(trace.upper, full=trace.upper_full, valid=trace.local_ends > 0)
    return base, gain


def hidden(model, ids, draws, keep=None, local_override=None, return_plan=False):
    if keep is None:
        keep = torch.ones_like(ids[:, 8:], dtype=torch.bool)
    trace = plan(model, ids, draws, keep, local_override)
    base, gain = conditions(model, trace)
    output, padding = ragged.decode(model.mouth, ids, keep, base, gain, trace.full,
                                    trace.local, trace.ends, model.design.min_mouth_bucket)
    trace.stats["padded_mouth"] = padding
    return (output, trace) if return_plan else output


def policy_loss(trace, ce, keep, d):
    """Every decision sees only returns *after* the observed word.

    At each target the leave-one-row-out mean of other valid rows is
    independent of this row's actions. Missing peer observations give
    baseline zero. A common scale preserves relative weighting of actions.
    """
    peers = keep.sum(0) - keep.long()
    baseline = (ce.sum(0) - ce) / peers.clamp_min(1)
    centered = (ce - baseline) * keep
    future = centered.flip(1).cumsum(1).flip(1)
    advantage = F.pad(future[:, 1:], (8, 1))
    upper = advantage.gather(1, (trace.local_ends-1).clamp_min(0))
    cost = (trace.local_logp * advantage).sum() + (trace.upper_logp * upper).sum()
    return d.policy_weight * cost / (d.return_scale * keep.sum().clamp_min(1))


def objective(model, ids, draws, keep):
    h, trace = hidden(model, ids, draws, keep=keep, return_plan=True)
    labels = ids[:, 8:].masked_fill(~keep, -100)
    # Reuse the original chunked tied vocabulary computation with a
    # singleton position dimension. The decoder has no fixed token count.
    ce = token_loss(model, h.unsqueeze(2), labels)
    policy = policy_loss(trace, ce.detach(), keep, model.design)
    loss = ce.sum() / keep.sum() + policy + trace.rate_penalty
    trace.stats["policy"] = policy.detach()
    return loss, ce.detach(), trace.stats
