"""Causal TUL interventions on the 12k Learned Revision parent.

A forecast at t predicts ids[t]. Only AFTER committing ids[t] may that
forecast inform a close and change the condition for ids[t+1].
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from lab.tul_stages import model as stages
from lab.tul_stages.cache import StageDecoder
from lab.tul_stages.model import probability, ragged
from unpack import check, token_loss

GATES = ("forecast_aware", "encoder_gate")
LOCAL = ("commitment_residual", "hidden_correction")
PERSIST = "persistent_forecast"
ARMS = GATES + LOCAL + (PERSIST,)


class Adapter(nn.Module):
    def __init__(self, model, arm, cfg):
        super().__init__()
        check(arm in ARMS and model.variant.local == "fixed" and model.variant.upper == "learned",
              "forecast variants require fixed local groups and learned full closes")
        self.arm, self.eps = arm, cfg.eps
        self.gate = arm in GATES
        self.scale = cfg.gate_scale if self.gate else cfg.gain_scale
        dim = model.embed.weight.shape[1]
        self.input = nn.Linear(dim * (2 if self.gate else 1), cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, 1 if self.gate else model.mouth.place_embedding.size(-1), bias=False)
        self.temperature = cfg.temperature
        check(self.temperature > 0 and 0 < cfg.gain_scale < 1 and self.scale > 0,
              "invalid feedback scales")

    def forward(self, feature, upper):
        # Only the source of the forecast is detached. The projection learns.
        def norm(x):
            return F.rms_norm(x.detach().float(), (x.size(-1),), eps=self.eps)
        x = norm(feature)
        if self.gate:
            x = torch.cat((x, norm(upper)), dim=-1)
        return self.scale * self.out(F.silu(self.input(x))).float().tanh()


def attach(model, arm, cfg):
    check(not hasattr(model, "forecast"), "duplicate feedback adapter")
    model.forecast = Adapter(model, arm, cfg).to(model.embed.weight.device)
    return model


@torch.no_grad()
def residual(model, scores, word):
    # Reuse the already computed precommit logits. Never include the pad class.
    with torch.autocast(scores.device.type, enabled=False):
        vocab = model.cfg.vocab_size
        check(scores.shape[-1] == vocab, "wrong forecast vocabulary")
        p = (scores.float() / model.forecast.temperature).softmax(-1)
        return model.embed(word).float() - p @ model.embed.weight[:vocab].float()


def encoder_features(features, trace, eligible):
    """Scatter packed post-seed groups into the token-width output.

    The longest real row may end before the padded token width. Only
    actual closes have a group mean. Leave all other features at zero.
    """
    dest = features[:, 9::2]
    source = trace.group_means[:, 4:4+dest.size(1)]
    width = source.size(1)
    if width < dest.size(1):
        check(not eligible[:, width:].any(), "missing a valid encoder group")
    dest[:, :width] = source.masked_fill(~eligible[:, :width], 0)


class Evidence(NamedTuple):
    features: torch.Tensor       # [batch, time, dim] at eligible local closes
    full: torch.Tensor           # [batch, time] after consuming each word
    local: torch.Tensor


class ForecastDecoder(StageDecoder):
    """Exact, detached teacher or batch-one cached generator on the same clock."""

    def __init__(self, model, prefix, outputs, *, capture=False, disable=False):
        super().__init__(model, prefix, outputs)
        check(hasattr(model, "forecast") and not self.learn_local and self.learn_full,
              "wrong forecast decoder")
        self.capture, self.disable = capture, disable
        self.request_prefix = prefix
        if capture:
            self.features = self.pending.new_zeros(1, self.total, self.pending.size(-1))
            self.original = self.pending.new_zeros(self.total)
            self.adjusted = self.pending.new_zeros(self.total)

    def prefill(self, ids, draws):
        p = self.request_prefix
        check(ids.shape == (1, p) and draws.shape == (1, p, 2), "incorrect prompt layout")
        # Everything after the fixed seed must observe the actual forecast.
        self.prefix = 8
        try:
            super().prefill(ids[:, :8], draws[:, :8])
            if self.capture:
                self.features.zero_()
                self.original.zero_()
                self.adjusted.zero_()
            if p > 8:
                self._decode(draws[:, 8:], ids[:, 8:], None, None, False, self._table())
        finally:
            self.prefix = p

    def _table(self):
        table = self.model.embed.weight[:self.model.cfg.vocab_size]
        if torch.is_autocast_enabled(table.device.type):
            table = table.to(torch.get_autocast_dtype(table.device.type))
        return table

    def _commit(self, draw, forecast, scores):
        m, end = self.model, self.cursor
        a = m.forecast
        word = self.ids[:, end-1]
        context, _, self.lower_state = m.lower.step(m.embed(word), self.lower_state)
        n = end - self.bb.end
        self.pending[:, n-1].copy_(context)
        if end % 2:
            return
        self.local[0,end-1] = True
        self.local_count += 1
        group = self.pending[:,self.last_local-self.bb.end:n]
        self.last_local = end
        mean = group.float().mean(1).to(context.dtype)
        upper, score, self.upper_state = m.upper.step(mean, self.upper_state)
        group.add_((upper-mean)[:,None])
        original = probability(score[0], self.limit)
        feature = mean if a.arm == "encoder_gate" else forecast
        if a.gate and not self.disable:
            score = score + a(feature, upper).squeeze(-1)
        prob = probability(score[0], self.limit)
        high = bool(draw[1] < prob)
        if a.arm == "commitment_residual" and not high and not self.disable:
            feature = residual(m, scores, word)
        if self.capture:
            self.features[:,end-1].copy_(feature)
            self.original[end-1] = original
            self.adjusted[end-1] = prob
        if high:
            self.full[0,end-1] = True
            self.last_full_rank = self.local_count
            bins = ragged.segment_means(self.pending[:,:n], self.ids.new_full((1,1),n), bins=4)
            self._full(m.chunk_in(bins), end)
            if a.arm == PERSIST and not self.disable:
                self.base = self.base * (1 + a(feature, upper))
                self.condition = self.base
        else:
            self._correct(upper)
            if a.arm in LOCAL and not self.disable:
                self.condition = self.condition + self.base * a(feature, upper)

    def _decode(self, draws, forced, rng, mark, record, table):
        start, stop = self.cursor, self.cursor + draws.size(1)
        check(self.prefix <= start < stop <= self.total, "decoder cursor exceeds capacity")
        logits = []
        for t in range(start, stop):
            h = self._predict(t)
            # Teacher forcing needs no vocabulary projection except for
            # the expected embedding on the residual path.
            need = record or forced is None or (
                self.model.forecast.arm == "commitment_residual" and (t+1)%2 == 0)
            scores = (h @ table.T).float() if need else None
            if record:
                logits.append(scores)
            word = (torch.multinomial(scores.softmax(-1),1,generator=rng)[:,0]
                    if forced is None else forced[:,t-start])
            self.ids[:,t].copy_(word)
            if t == self.prefix and mark is not None:
                mark("first")
            self.cursor = t+1
            self._commit(draws[0,t-start],h,scores)
        if record:
            return torch.stack(logits,1)


@torch.no_grad()
def observe(model, ids, draws, keep):
    """Roll through each real prefix only. Never materialize a future-based hint."""
    training = model.training
    model.eval()
    b,t = ids.shape
    result = Evidence(model.embed.weight.new_zeros(b,t,model.embed.weight.size(1)),
                      torch.zeros_like(ids,dtype=torch.bool),torch.zeros_like(ids,dtype=torch.bool))
    try:
        with torch.compiler.set_stance("force_eager"):
            for i,length in enumerate((keep.long().sum(1)+8).tolist()):
                check(length>8, "each row must contain a scored token")
                row = ids[i:i+1,:length]
                dec = ForecastDecoder(model,8,length-8,capture=True)
                dec.generate(row[:,:8],draws=draws[i:i+1,:length],forced=row[:,8:])
                for buffer,source in zip(result,(dec.features,dec.full,dec.local),strict=True):
                    buffer[i,:length].copy_(source[0])
    finally:
        model.train(training)
    return result


def route(model, ids, draws, keep, evidence, *, verify_actions=False):
    """Differentiate the actual cached actions, with detached forecast inputs."""
    check(ids.shape == evidence.full.shape == evidence.local.shape and
          evidence.features.shape[:2] == ids.shape and not evidence.features.requires_grad,
          "invalid detached forecast evidence")
    # Generate the packed indices with the exact live actions. Never use
    # forced draws as probabilities. Evaluate log p(action) on the trained gate.
    replay = torch.stack((draws[:,:,0], (~evidence.full).to(draws.dtype)),dim=-1)
    trace = stages.plan(model,ids,replay,keep=keep)
    check(torch.equal(trace.full,evidence.full) and torch.equal(trace.local,evidence.local),
          "packed actions do not match the live teacher")
    a, ends = model.forecast, trace.local_ends
    features = ragged.take(evidence.features,(ends-1).clamp_min(0))
    extra = a(features, trace.upper).masked_fill((ends<=8)[...,None],0.)
    if a.gate:
        active = ends>0
        _,original,_ = model.upper(trace.group_means,valid=active)
        prob = probability(original + extra.squeeze(-1),model.design.logit_bound)
        logp = torch.where(trace.upper_full,prob,1-prob).log().masked_fill(ends<=8,0.)
        free = ends>8
        if verify_actions:
            uniforms = draws[:,:,1].gather(1,(ends-1).clamp_min(0))
            check(not (((uniforms < prob) != trace.upper_full) & free).any(), "policy action mismatch")
        rate = (prob*free).sum()/free.sum().clamp_min(1)
        d = model.design
        check(d.target_local==0.5 and d.target_full==0.25,"expected fixed two-token lower groups")
        penalty = d.rate_weight*(rate*d.target_local/d.target_full-1).square()
        trace = trace._replace(upper_logp=logp,rate_penalty=penalty)
        trace.stats["rate"] = penalty.detach()
    return trace, extra


def hidden(model, ids, draws, keep, evidence):
    trace, extra = route(model, ids, draws, keep, evidence)
    a = model.forecast
    base, gain = stages.conditions(model,trace)
    if a.arm == PERSIST:
        # Fixed local groups close at 2,4,... Each full close becomes
        # the base for every subsequent cheap correction until the next reset.
        high = (trace.ends//2-1).clamp_min(0)
        base = base * (1 + ragged.take(extra,high).masked_fill((trace.ends<=8)[...,None],0.))
    elif a.arm in LOCAL:
        gain = gain + extra.masked_fill(trace.upper_full[...,None],0.)
    output,padding = ragged.decode(model.mouth,ids,keep,base,gain,trace.full,
                                   trace.local,trace.ends,model.design.min_mouth_bucket)
    trace.stats["padded_mouth"] = padding
    return output,trace


def objective(model,ids,draws,keep):
    """One on-policy update with the live cache as detached teacher."""
    # Disable weight caching on the no-grad pass so its casts cannot
    # detach the trainable projections in the subsequent packed pass.
    device = ids.device.type
    with torch.autocast(device, enabled=torch.is_autocast_enabled(device),
                        dtype=torch.get_autocast_dtype(device), cache_enabled=False):
        evidence = observe(model,ids,draws,keep)
    h,trace = hidden(model,ids,draws,keep,evidence)
    labels = ids[:,8:].masked_fill(~keep,-100)
    ce = token_loss(model,h.unsqueeze(2),labels)
    policy = stages.policy_loss(trace,ce.detach(),keep,model.design)
    trace.stats["policy"] = policy.detach()
    return ce.sum()/keep.sum()+policy+trace.rate_penalty,ce.detach(),trace.stats
