"""Four expiring detail reads. No per-word access to the public history."""
import torch
from torch import nn
from torch.nn import functional as F

from lab.tul_stages import model as stages
from unpack import check, token_loss

POSITION, COMMITMENT = ARMS = ("position_read", "commitment_read")


class Readout(nn.Module):
    def __init__(self, m, key, cfg):
        super().__init__()
        check(key in ARMS and m.variant.local == m.variant.upper == "fixed"
              and m.detail.kind == "full" and cfg.candidates == 4 and cfg.key_dim == m.detail.head_dim
              and cfg.input_dim == m.embed.weight.size(1) and cfg.mouth_dim == m.mouth.place_embedding.size(-1)
              and len(m.mouth.blocks) == 2 and m.mouth.context == 0
              and not cfg.bias and cfg.residual_scale > 0 and cfg.eps > 0
              and cfg.injection == "after_first_mouth_block"
              and cfg.query_source == "final_cyclic_state"
              and cfg.modulation == "sigmoid_completed_thought"
              and cfg.selection == "softmax_silu_position"
              and cfg.source[POSITION] == "initial_condition"
              and cfg.source[COMMITMENT] == "shifted_first_block_after_first_word",
              "invalid readout contract")
        self.key, self.count = key, cfg.candidates
        self.scale, self.eps = cfg.residual_scale, cfg.eps
        self.query = nn.Linear(cfg.input_dim, cfg.candidates * cfg.key_dim, bias=False)
        self.prepare = nn.Linear(cfg.key_dim, cfg.width, bias=False)
        self.modulate = nn.Linear(cfg.input_dim, cfg.width, bias=False)
        self.output = nn.Linear(cfg.width, cfg.mouth_dim, bias=False)
        self.select_in = nn.Linear(cfg.mouth_dim, cfg.selector_width, bias=False)
        self.select_out = nn.Linear(cfg.selector_width, cfg.candidates, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(4, cfg.selector_width))
        nn.init.normal_(self.position_embedding, std=cfg.position_std)
        # Same operation in both arms. Only this switch differs. It belongs
        # to the variant recipe and must never be copied from a partner.
        self.register_buffer("use_shift", torch.tensor([False]+[key == COMMITMENT]*3), persistent=False)
        self.register_buffer("places", torch.arange(4), persistent=False)

    def read(self, reader, x, keys, values, ends):
        """One joint attention over the original visible history, including its null slot."""
        b,c,d = x.shape
        encoded = F.layer_norm(x, (d,), eps=reader.eps)
        old = reader.query(encoded).view(b,c,reader.heads,reader.head_dim)
        new = self.query(encoded).view(b,c,self.count,reader.head_dim)
        queries = torch.cat((old,new), dim=2).flatten(1,2)
        logits = torch.bmm(queries, keys.transpose(1,2)).view(b,c,-1,keys.size(1))
        allowed = torch.arange(keys.size(1),device=x.device) < ends[:, :, None]
        logits.masked_fill_(~allowed[:, :, None], -torch.inf)
        null = F.linear(queries, reader.null_key[None]).view(b,c,-1,1)
        scores = torch.cat((null,logits), dim=-1) * reader.head_dim**-0.5
        weights = scores.softmax(-1, dtype=torch.float32)[...,1:].to(values.dtype)
        reads = torch.bmm(weights.flatten(1,2),values).view(b,c,-1,reader.head_dim)
        ordinary, extra = reads.split((reader.heads,self.count),dim=2)
        original = x + (reader.gate * reader.out(ordinary.flatten(2))).to(x.dtype)
        return original, extra

    def candidates(self, finished, reads):
        """Prepare the four decoder-sized residuals before emitting a word."""
        z = F.layer_norm(finished, (finished.size(-1),), eps=self.eps)
        gate = self.modulate(z).sigmoid().unsqueeze(-2)
        return self.scale * self.output(self.prepare(reads).tanh() * gate)

    def select(self, base, first_block, prepared, places):
        """Select one mixture per output. No vocabulary lookup or history pointer here."""
        source = torch.where(self.use_shift[places, None], first_block, base.unsqueeze(-2))
        normed = F.layer_norm(source.float(), (source.size(-1),), eps=self.eps)
        scores = self.select_out(F.silu(self.select_in(normed) + self.position_embedding[places]))
        weights = scores.softmax(-1, dtype=torch.float32)
        residual = weights.to(prepared.dtype) @ prepared
        return first_block + residual.to(first_block.dtype), weights


def counts(cfg):
    """Extra dense multiply-accumulates, excluding nonlinearities and normalizations."""
    n,k,w,d,h,s = (cfg.candidates,cfg.key_dim,cfg.width,cfg.input_dim,cfg.mouth_dim,cfg.selector_width)
    return dict(parameters=n*k*d + k*w + d*w + w*h + h*s + s*n + 4*s,
                revision_dense_macs=d*n*k + n*k*w + d*w + n*w*h,
                revision_null_macs=n*k, history_macs_per_key=2*n*k,
                selector_macs_per_token=h*s + s*n + n*h,
                candidate_elements_per_active_revision=n*h)


def attach(m, key, cfg):
    check(not hasattr(m, "readout"), "duplicate readout")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        m.readout = Readout(m, key, cfg).to(m.embed.weight.device)
    check(sum(p.numel() for p in m.readout.parameters()) == counts(cfg)["parameters"],
          "readout size calculation disagrees with weights")
    return m


def build(recipe, key):
    m = stages.build(recipe, "fixed_pair")
    d = recipe.readout
    check(sum(p.numel() for p in m.parameters()) == d.parent_params and
          counts(d)["parameters"] == d.added_params, "unexpected Fixed Pair or readout size")
    attach(m, key, d)
    check(sum(p.numel() for p in m.parameters()) == d.total_params, "parameter budget mismatch")
    return m


def conditions(m, trace):
    extra = []
    def retrieve(states, source):
        padded = F.pad(source, (0,0,0,-source.size(1)%4))
        ordinary, reads = m.readout.read(m.detail,states,*m.detail.project(padded),trace.ends)
        extra.append(reads)
        return ordinary
    retrieve.kind = m.detail.kind
    finished = m.backbone(stages.records(m,trace), detail_input=(retrieve,trace.embeddings))
    check(len(extra) == 1, "expected exactly one joint detail lookup")
    base = m.mouth.cond(finished)
    prepared = m.readout.candidates(finished,extra[0])
    gain, _ = m.correction(trace.upper, full=trace.upper_full, valid=trace.local_ends>0)
    return base, prepared, gain


def decode(m, ids, keep, base, prepared, gain):
    """The mouth always starts after word 8, then repeats in spans of four.

    Each full slot serves exactly one four-word span. Positions 2 and 3
    (zero-based) receive the original correction after its midpoint. Never
    use a previous span's token as the start input.
    """
    b,n = keep.shape
    count = (n+3)//4
    mouth = m.mouth
    # The data may be padded beyond the longest real row in this batch.
    # The missing spans are never selected at a scored output.
    def extend(x, offset=0):
        extra = count - x.size(1)
        if extra > 0:
            check(not keep[:, 4*x.size(1)+offset:].any(), "missing a real completed thought")
            return torch.cat((x,x.new_zeros(b,extra,*x.shape[2:])),1)
        return x[:, :count]
    initial = extend(base[:,1:]).flatten(0,1)
    candidates = extend(prepared[:,1:]).flatten(0,1)
    mid = extend(gain[:,4::2], offset=2).flatten(0,1)
    corrected = initial * (1 + mid)
    cond = torch.stack((initial,initial,corrected,corrected),1)
    spans = F.pad(ids[:,8:], (0,4*count-n)).reshape(b*count,4)
    valid = F.pad(keep, (0,4*count-n)).reshape(b*count,4,1)
    shifted = mouth.in_proj(mouth.embed(spans[:, :3]))
    start = mouth.start_embedding.expand(b*count,1,-1)
    inputs = cond + mouth.place_embedding + torch.cat((start,shifted),1)
    first = mouth.blocks[0](inputs.masked_fill(~valid,0))
    injected, weights = m.readout.select(initial,first,candidates,m.readout.places)
    output = mouth.blocks[1](injected)
    h = mouth.out_proj(mouth.ln_f(output)).masked_fill(~valid,0)
    return h.reshape(b,4*count,-1)[:, :n], weights.reshape(b,4*count,-1)[:, :n], b*count*4-keep.sum()


def hidden(m, ids, draws, keep, *, capture=None):
    trace = stages.plan(m,ids,draws,keep=keep)
    base, prepared, gain = conditions(m,trace)
    h, weights, padding = decode(m,ids,keep,base,prepared,gain)
    trace.stats["padded_mouth"] = padding
    if capture is not None:
        capture.update(candidates=prepared, weights=weights, base=base)
    return h, trace


def objective(m, ids, draws, keep):
    h, trace = hidden(m,ids,draws,keep)
    labels = ids[:,8:].masked_fill(~keep,-100)
    losses = token_loss(m,h.unsqueeze(2),labels)
    # Both boundary processes are fixed. Their log probabilities and
    # rate deviations are identically zero for the registered seed rates.
    policy = stages.policy_loss(trace,losses.detach(),keep,m.design)
    trace.stats["policy"] = policy.detach()
    return losses.sum()/keep.sum() + policy + trace.rate_penalty, losses.detach(), trace.stats
