"""Token-space compression before cyclic computation and a persistent read before coda."""
import torch
import torch.nn.functional as F
from torch import nn

from event_policy import segments, detail_read
from unpack import conditions, unpack, token_loss, check
from .encoder import ContextEncoder, _scan
from .associative import RavenStore
from .duplex import DuplexStore


class ContinuousStore(nn.Module):
    """One full-width vector, updated after each completed revision."""
    def __init__(self, dim, update_bias):
        super().__init__()
        self.input = nn.Linear(dim, 2*dim)
        nn.init.constant_(self.input.bias[dim:], update_bias)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, x, state=None):
        value, gate = self.input(x).float().chunk(2, -1)
        update = gate.sigmoid()
        if state is None:
            state = torch.zeros_like(value[:, 0])
        history = _scan(1-update, update*value.tanh(), state)
        return self.output(history.to(x.dtype)), history[:, -1].clone()


def attach(model, cfg, key):
    d = cfg.design
    v = cfg.variants[key]
    width = model.embed.weight.shape[1]
    check(d.input_width == width and d.condition_steps == 8 and d.word_bins == 4
          and d.route_start == 2 and d.route_stop == 6 and d.return_tokens == 14
          and d.first_block_fixed and d.zero_boundary_init and d.carry and
          d.store_location == "post_cyclic_before_detail" and d.store_input == "completed_six_pass"
          and d.baseline == "leave_one_row_out", "unsupported experiment contract")
    model.variant, model.design = v, d
    model.encoder = ContextEncoder(width, d.hidden, update_bias=d.update_bias,
                                   residual_scale=d.residual_scale, eps=d.eps)
    nn.init.zeros_(model.encoder.boundary.weight)
    model.encoder.boundary.requires_grad_(v.routing == "learned")
    mass = torch.tensor(list(d.split_prior), dtype=torch.float32)
    check(mass.shape == (5,) and (mass > 0).all() and abs(mass.sum().item()-1) < 1e-6,
          "split prior must be a probability distribution")
    later = mass.flip(0).cumsum(0).flip(0)[1:]
    model.register_buffer("base_logit", (mass[:-1]/later).log())
    if v.store == "raven":
        model.store = RavenStore(width, d.store_heads, v.slots, d.topk, d.alpha,
                                 chunk_size=d.chunk_size, prune_interval=d.prune_interval if v.prune else 0,
                                 prune_count=d.prune_count if v.prune else 0)
    elif v.store == "duplex":
        model.store = DuplexStore(width, d.store_heads, position=v.position, groups=d.groups,
                                  theta=d.theta, stream_scale=d.stream_scale)
    elif v.store == "continuous":
        model.store = ContinuousStore(width, d.update_bias)
    elif v.store != "none":
        raise ValueError(v.store)
    if v.store != "none":
        model.store_gain = nn.Parameter(torch.tensor(d.store_scale))
    return model.to(model.embed.weight.device)


def choose_split(model, logits, draws):
    # At offset j only the first j committed tokens can change its hazard.
    mode = model.variant.routing
    if mode in ("fixed", "economical"):
        return (torch.full_like(logits[..., 0], 4 if mode == "fixed" else 8, dtype=torch.long),
                torch.zeros_like(logits[..., 0]))
    check(mode in ("learned", "random") and logits.shape == draws.shape, "unknown split rule")
    limit = model.design.logit_bound
    shift = limit*torch.tanh(logits[..., :4]/limit) if mode == "learned" else torch.zeros_like(logits[..., :4])
    odds = model.base_logit + shift
    accept = draws[..., :4] < odds.sigmoid()
    # Number of failed decisions before first acceptance. The fifth is forced.
    failures = (~accept).long().cumprod(-1)
    stop = failures.sum(-1)+2
    reached = F.pad(failures[..., :-1], (1, 0), value=1)
    logp = (F.logsigmoid(torch.where(accept, odds, -odds))*reached).sum(-1)
    return stop, logp


def split_points(model, logits, draws):
    split, logp = choose_split(model, logits.unflatten(1, (-1, 8))[:, :, 1:6], draws)
    return F.pad(split[:, 1:], (1, 0), value=8 if model.variant.routing == "economical" else 4), F.pad(logp[:, 1:], (1, 0))


def record_ends(model, split):
    """Exclusive observed token counts. There is no use for a read at the end."""
    span = 8*torch.arange(split.size(1), device=split.device)[None, :]
    if model.variant.routing == "economical":
        return (span+split)[:, :-1]
    return torch.stack((span+split, (span+8).expand_as(split)), -1).flatten(1)[:, :-1]


def encode_records(model, context, ends):
    return model.chunk_in(segments(context, ends))


def apply_store(model, u, z, state=None):
    if model.variant.store == "none":
        return z, None
    norm = lambda a: F.layer_norm(a, (a.size(-1),), eps=model.design.eps)
    if model.variant.store == "duplex":
        delta, new_state = model.store(norm(u), norm(z), state)
    else:
        delta, new_state = model.store(norm(z), state)
    scale = (z.float().square().mean(-1, keepdim=True)+model.design.eps).sqrt()
    return z+(model.store_gain*scale*delta.float()).to(z.dtype), new_state


def read_conditions(model, ids, draws):
    emb = model.embed(ids)
    context, logits, _ = model.encoder(emb)
    split, logp = split_points(model, logits, draws)
    ends = record_ends(model, split)
    u = encode_records(model, context, ends)
    def retrieve(z, source):
        z, _ = apply_store(model, u, z)
        k, v = model.detail.project(source)
        return detail_read(model.detail, z, k, v, ends)
    # The stock cyclic implementation owns prelude, six versioned passes, and coda.
    retrieve.kind = model.detail.kind
    h = model.backbone(u, detail_input=(retrieve, emb))
    if model.variant.routing == "economical":
        cond = model.mouth.cond(h).unsqueeze(2).expand(-1, -1, 2, -1)
    else:
        cond = model.mouth.cond(h[:, 1:]).unflatten(1, (-1, 2))
    return cond, split[:, 1:], logp[:, 1:]


def decode(model, ids, cond, split):
    mouth = model.mouth
    b, c, _, d = cond.shape
    y = ids[:, 8:].reshape(b*c, 8)
    seq = torch.cat((mouth.start_embedding.expand(b*c, 1, -1),
                     mouth.in_proj(mouth.embed(y[:, :-1]))), 1)
    first, second = cond.unbind(2)
    early = torch.arange(8, device=ids.device) < split[..., None]
    condition = torch.where(early[..., None], first[:, :, None], second[:, :, None])
    x = condition.reshape(b*c, 8, d) + mouth.place_embedding.repeat(2, 1) + seq
    for block in mouth.blocks:
        x = block(x)
    return mouth.out_proj(mouth.ln_f(x)).reshape(b, c, 8, -1)


def hidden(model, ids, draws):
    if not hasattr(model, "variant"):
        cond = conditions(model, ids, "refresh")
        return unpack(model.mouth, cond[:, :, 0], cond[:, :, 1], ids[:, 8:].reshape(len(ids), -1, 8))
    cond, split, _ = read_conditions(model, ids, draws)
    return decode(model, ids, cond, split)


def objective(model, ids, draws, keep):
    cond, split, logp = read_conditions(model, ids, draws)
    h = decode(model, ids, cond, split)
    ce = token_loss(model, h, ids[:, 8:].reshape_as(keep))*keep
    loss = ce.sum()/keep.sum()
    if model.variant.routing == "learned":
        # All candidate actions share a fixed reward window beginning at the first
        # possible consequence. No action-dependent cropping. Other rows serve
        # as the baseline; their independent policy draws never see this action.
        span = lambda x: F.pad(x, (0, 8)).unfold(1, 16, 8)[:, :, 2:].sum(-1)
        count = span(keep.flatten(1))
        valid = count > 0
        avg = span(ce.detach().flatten(1))/count.clamp_min(1)
        other = valid.sum(0)-valid.long()
        baseline = (avg.sum(0)-avg)/other.clamp_min(1)
        policy = ((avg-baseline)*logp*valid).sum()/valid.sum().clamp_min(1)
        loss = loss+model.design.policy_weight*policy
    return loss, ce.detach(), split.detach()
