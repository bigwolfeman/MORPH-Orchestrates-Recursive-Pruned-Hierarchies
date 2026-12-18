"""A four-token early action that can postpone, but never erase, a public write."""
import torch
from torch import nn
from torch.nn import functional as F

from unpack import check, conditions, token_loss, unpack
from span_cache import SpanMouth
from .paired import PairHistory


class Trigger(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.eps = cfg.layer_eps
        self.net = nn.Sequential(nn.Linear(width, cfg.width), nn.SiLU(), nn.Linear(cfg.width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, cfg.last_bias)

    def forward(self, first, u):
        with torch.autocast(first.device.type, enabled=False):
            def norm(x):
                return F.layer_norm(x.detach().float(), (x.size(-1),), eps=self.eps)
            return self.net(torch.cat((norm(first), norm(u)), -1)).squeeze(-1)


def attach(model, cfg, key):
    d = cfg.deferred
    check(d.input_tokens == d.horizon == 4 and d.full_updates == 6 and d.outputs == 8
          and d.final_settlement and d.policy_features_detached and d.policy_activation == "silu"
          and d.record == "projection_before_prelude" and d.condition == "first_projected"
          and d.threshold == 0. and d.hold_weight == 0.5, "wrong deferred recipe")
    model.deferred = d
    if cfg.variants[key].policy == "regret":
        width = model.mouth.place_embedding.shape[-1]+model.backbone.width
        model.trigger = Trigger(width, d).to(model.embed.weight.device)
    else:
        check(cfg.variants[key].policy == "hold", "bad policy")
        model.trigger = None
    return model


def rating(model, first, words):
    # Use the public projection only. Neither the prelude nor a cyclic step
    # is needed to make this decision. No parameter gradient crosses the head.
    u = model.chunk_vectors(words)
    return model.trigger(first, u)


def packed(model, ids):
    cond = conditions(model, ids, "refresh")
    first, second = cond.unbind(2)
    y = ids[:, 8:].reshape(len(ids), -1, 8)
    if model.trigger is None:
        choose = torch.zeros_like(y[:, :, 0], dtype=torch.bool)
    else:
        choose = rating(model, first, y[:, :, :4]) > model.deferred.threshold
    picked = torch.where(choose[..., None], second, first)
    return unpack(model.mouth, first, picked, y), choose


def objective(model, ids, keep):
    cond = conditions(model, ids, "refresh")
    first, second = cond.unbind(2)
    y = ids[:, 8:].reshape_as(keep)
    def costs(late):
        return token_loss(model, unpack(model.mouth, first, late, y), y)*keep
    held = costs(first)
    if model.trigger is None:
        return held.sum()/keep.sum(), None, held.detach(), held.new_zeros(4)
    fresh = costs(second)
    d = model.deferred
    ce = d.hold_weight*held+(1-d.hold_weight)*fresh
    logits = rating(model, first, y[:, :, :4])
    # Classification regret is the exact difference in action costs given
    # the observed continuation. Incomplete returns never train the router.
    valid = keep.all(-1)
    with torch.autocast(ids.device.type, enabled=False):
        gain = (held.detach()-fresh.detach())[:, :, 4:].float().mean(-1)
        net = gain-d.price
        target = net.gt(0)
        loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        regret = (loss*net.abs()*valid).sum()/valid.sum().clamp_min(1)
    choose = logits.detach() > d.threshold
    counts = torch.stack([valid.sum(), (choose & valid).sum(), (target & valid).sum(),
                          (gain*choose*valid).sum()])
    return ce.sum()/keep.sum(), d.policy_weight*regret, ce.detach(), counts.detach()


class DeferredGenerator:
    def __init__(self, model, batch, prefix, outputs, wavefront):
        check(prefix%8 == outputs%8 == 0 and prefix >= 136 and outputs >= 8 and batch == 1,
              "expected a single complete request")
        self.model, self.prefix, self.outputs = model, prefix, outputs
        self.bb = PairHistory(model, batch, (prefix+outputs)//4-1, "refresh")
        self.mouth = SpanMouth(model.mouth)
        self.wavefront = wavefront

    def cache_bytes(self):
        return self.bb.cache_bytes()+self.mouth.cache_bytes()

    def generate(self, ids, *, forced=None, rng=None, record=False, mark=None):
        check(not torch.is_grad_enabled() and not self.model.training, "requires eval")
        check(ids.shape == (1,self.prefix) and (forced is None) != (rng is None), "invalid input")
        check(forced is None or forced.shape == (1, self.outputs), "invalid forced IDs")
        self.decisions = []
        self.pairs = self.calls = 0
        table = self.model.embed.weight[:self.model.cfg.vocab_size]
        if torch.is_autocast_enabled(ids.device.type):
            table = table.to(torch.bfloat16)
        generated = ids.new_empty((1,self.outputs))
        logits, latents = [], []
        pending = False
        for start in range(0, self.outputs, 8):
            if start == 0:
                cond = self.bb.start(ids)
                if mark is not None:
                    mark("prefill")
            elif pending:
                cond = self.bb.consume_pair(generated[:, start-8:start])
                self.pairs += 1
                self.calls += self.bb.passes+1
            else:
                cond = self.bb.consume(generated[:, start-4:start])
                self.calls += self.bb.passes
            if record:
                latents.append(cond)
            for j in range(8):
                if j == 4:
                    observed = generated[:, start:start+4]
                    choose = self.model.trigger is not None and bool(
                        rating(self.model, cond[:, None], observed[:, None])[0,0] > self.model.deferred.threshold)
                    self.decisions.append(choose)
                    pending = self.wavefront and not choose
                    if not pending:
                        revised = self.bb.consume(observed)
                        self.calls += self.bb.passes
                        if choose:
                            cond = revised
                    if record:
                        latents.append(cond)
                h = (self.mouth.begin(cond, ids[:, :0]) if not j else
                     self.mouth.advance_with(generated[:, start+j-1], cond))
                score = (h @ table.T).float()
                if record:
                    logits.append(score)
                word = (torch.multinomial(score.softmax(-1), 1, generator=rng)[:, 0]
                        if forced is None else forced[:, start+j])
                generated[:, start+j].copy_(word)
                if start+j == 0 and mark is not None:
                    mark("first")
        if pending:
            # Same terminal cache as serial, including the last unused midpoint.
            self.bb.consume(generated[:, -8:-4])
            self.calls += self.bb.passes
        check(self.bb.length == self.bb.capacity, "incomplete publication")
        if record:
            return generated, torch.stack(logits, 1), torch.stack(latents, 1)
        return generated
