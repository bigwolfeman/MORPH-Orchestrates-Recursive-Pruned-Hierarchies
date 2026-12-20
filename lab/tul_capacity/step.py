"""Training forwards and independent controls for the capacity comparison."""
import hashlib
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from lab.tul_stages import model as stages, train as parent
from lab.tul_stages.ragged import decode
from lxtul import ce
from lxtul.pcalm import ar_train
from unpack import check, token_loss
from . import data, fork


class Batch(NamedTuple):
    ids: torch.Tensor
    valid: torch.Tensor
    score: torch.Tensor
    web: torch.Tensor
    tape: torch.Tensor


def batch(recipe, stream, index):
    """Draw on the same canonical grid before moving synthetic pads."""
    raw = data.layout(*(x[index] for x in stream), recipe.training.length)
    device = recipe.device
    ids = torch.tensor(raw.tokens, device=device, dtype=torch.long)
    order = torch.tensor(raw.order, device=device)
    rng = torch.Generator(device=device).manual_seed(recipe.policy.seed + fork.START + index)
    u = torch.rand(2, 4096, 2, device=device, generator=rng)
    tape = u.reshape(*ids.shape, 2).gather(1, order[..., None].expand(-1, -1, 2))
    mask = [torch.tensor(x, device=device) for x in (raw.valid, raw.scored, raw.web)]
    return Batch(ids, *mask, tape)


def forward(key, m, batch, meter=None):
    """The input-validity and target masks intentionally differ at 4K.

    Keep the full causal forward on all real inputs. Only the score mask
    suppresses the eight target positions at each additional quarter.
    """
    x, valid, scored, _, draws = batch
    labels = x[:, 8:].masked_fill(~scored, -100)
    if key == "flat14":
        if meter is not None:
            meter.mark("flat_transformer")
        h = ar_train.hidden(m, x)[:, 7:-1]
        if meter is not None:
            meter.mark("vocabulary")
        vocab = m.config.vocab_size
        costs = ce.linear_ce_tokens(h.flatten(0, 1), m.transformer.wte.weight[:vocab+1],
                                    labels.flatten(), 1., vocab).reshape_as(labels)
        return costs.sum()/scored.sum(), costs.detach(), None
    check(key == "twice_learned", "unknown model")
    if meter is not None:
        meter.mark("routing")
    trace = stages.plan(m, x, draws, keep=valid)
    if meter is not None:
        meter.mark("record_projection")
    records = stages.records(m, trace)

    def detail(states, source):
        if meter is not None:
            meter.mark("token_detail")
        padded = F.pad(source, (0, 0, 0, -source.size(1) % 4))
        result = stages.detail_read(m.detail, states, *m.detail.project(padded), trace.ends)
        if meter is not None:
            meter.mark("blind_coda")
        return result

    detail.kind = m.detail.kind
    if meter is not None:
        meter.mark("cyclic")
    states = m.backbone(records, detail_input=(detail, trace.embeddings))
    if meter is not None:
        meter.mark("decoder")
    base = m.mouth.cond(states)
    gain, _ = m.correction(trace.upper, full=trace.upper_full, valid=trace.local_ends > 0)
    h, padding = decode(m.mouth, x, valid, base, gain, trace.full, trace.local,
                        trace.ends, m.design.min_mouth_bucket)
    if meter is not None:
        meter.mark("vocabulary")
    costs = token_loss(m, h.unsqueeze(2), labels)
    if meter is not None:
        meter.mark("policy")
    policy = stages.policy_loss(trace, costs.detach(), scored, m.design)
    trace.stats.update(policy=policy.detach(), padded_mouth=padding,
                       n_scored=scored.sum(), n_unscored_context=(valid & ~scored).sum())
    return costs.sum()/scored.sum() + policy + trace.rate_penalty, costs.detach(), trace


def _gradients(m):
    """Digest every gradient, including the identity of tensors with no gradient."""
    digest = hashlib.sha256()
    count = 0
    for name, param in m.named_parameters():
        digest.update(name.encode())
        if param.grad is None:
            digest.update(b"none")
        else:
            grad = param.grad.detach().contiguous()
            digest.update(str((grad.dtype, tuple(grad.shape))).encode())
            digest.update(grad.reshape(-1).view(torch.uint8).cpu().numpy())
            count += 1
    check(count > 0, "empty gradient reference")
    return digest.hexdigest(), count


@torch.no_grad()
def _prefix(m, key, b):
    if key == "flat14":
        return ar_train.hidden(m, b.ids)[:, 7:-1], ()
    h, trace = stages.hidden(m, b.ids, b.tape, keep=b.valid, return_plan=True)
    return h, (trace.local, trace.full)


def extension_gate(m, key, length, sample):
    """Compare one loaded parent before and after extension in the same allocation."""
    b = Batch(*(v[:2] for v in sample))
    check(b.ids.shape == (2,1024) and torch.equal(b.valid, b.score), "wrong reference rows")
    m.train()
    with torch.compiler.set_stance("force_eager"):
        h, actions = _prefix(m, key, b)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            expected = None if key == "flat14" else stages.plan(m, b.ids, b.tape, keep=b.valid)
        m.zero_grad(set_to_none=True)
        loss, costs, _ = parent.forward(key, m, b.ids, b.tape, b.valid)
        loss.backward()
        original = _gradients(m)
        m.zero_grad(set_to_none=True)
        fork.extend(m, key, length)
        h2, actual = _prefix(m, key, b)
        for a, v in zip(actions, actual, strict=True):
            check(torch.equal(a, v), "fp32 prefix actions differ")
        with torch.no_grad():
            table = (m.transformer.wte.weight[:m.config.vocab_size] if key == "flat14" else
                     m.embed.weight[:m.cfg.vocab_size])
            error, changed = 0., 0
            for a, v in zip(h.flatten(0,1).split(128), h2.flatten(0,1).split(128), strict=True):
                left, right = a @ table.T, v @ table.T
                delta = float((left-right).abs().max())
                check(math.isfinite(delta), "nonfinite prefix logits")
                error = max(error, delta)
                changed += int((left.argmax(-1) != right.argmax(-1)).sum())
        check(error < 0.001 and changed == 0, "shared prefix logits differ")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            new, other, trace = forward(key, m, b)
        new.backward()
        check(_gradients(m) == original and torch.equal(loss, new) and torch.equal(costs, other),
              "native and capacity gradients or losses differ on shared prefix")
        if trace is not None:
            check(torch.equal(expected.full, trace.full) and torch.equal(expected.local, trace.local),
                  "bf16 prefix actions differ")
        m.zero_grad(set_to_none=True)
    return dict(tokens=int(b.score.sum()), greedy_changes=changed, max_error=error,
                gradients=original[1], gradient_sha=original[0], loss=float(new.detach()),
                matched_actions=bool(actions) if actions else None)
