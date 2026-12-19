"""Pack variable token ranges for the original cyclic backbone and GDN2 mouth."""
import torch
from torch.nn import functional as F


def take(x, indices):
    """Select rows on axis 1, with an independent index table per sequence."""
    return x.gather(1, indices[..., None].expand(-1, -1, x.size(-1)))


def pack_ends(mask, multiple, invalid=None):
    """Ordered exclusive ends. Reserve whole buckets and never cut an event."""
    counts = mask.long().sum(1)
    if invalid is None:
        maximum = int(counts.max())
    else:
        maximum, bad = torch.stack((counts.max(), invalid.long())).tolist()
        if bad:
            raise ValueError("mask must be a valid contiguous prefix with the exact seed schedule")
    width = ((maximum + multiple - 1) // multiple) * multiple
    t = mask.size(1)
    pos = torch.arange(1, t+1, device=mask.device)
    packed = torch.where(mask, pos, t+1).sort(dim=1).values[:, :width]
    padded = F.pad(packed.masked_fill(packed > t, 0), (0, max(0, width-t)))
    return padded, counts


def segment_means(x, ends, bins=1):
    """One or more ordered means per closed range, including short ranges.

    At four bins the interval of length four is the original four-token
    projection, without prefix-sum cancellation. A short group repeats
    individual tokens as in the prior ordered projection.
    """
    valid = ends > 0
    start = F.pad(ends[:, :-1], (1, 0)).masked_fill(~valid, 0)
    if bins == 1:
        lo, hi = start, ends
    else:
        steps = torch.arange(bins+1, device=x.device)
        edges = start[..., None] + (ends-start)[..., None] * steps // bins
        lo, hi = edges[:, :, :-1].flatten(1), edges[:, :, 1:].flatten(1)
    hi = torch.maximum(hi, lo+1)
    prefix = F.pad(x.float().cumsum(1), (0, 0, 1, 0))
    means = (take(prefix, hi) - take(prefix, lo)) / (hi-lo)[..., None]
    values = torch.where((hi == lo+1)[..., None], take(x, lo), means).to(x.dtype)
    return values.view(len(x), ends.size(1), -1).masked_fill(~valid[..., None], 0)


def decode(mouth, ids, keep, base, gain, full, local, ends, minimum):
    """Apply one causal mouth per full close, bucketed by actual interval width.

    There are no decoder rows for the seed's first full close or a terminal
    close with no following word. A short interval cannot read its bucket
    padding. Gather an inverse permutation only for valid scored tokens.
    """
    b, n = keep.shape
    device = ids.device
    t = torch.arange(8, 8+n, device=device)
    slot = full.long().cumsum(1)[:, 7:-1] - 1
    group = local.long().cumsum(1)[:, 7:-1] - 1
    start = ends.gather(1, slot)
    age = t - start
    condition = take(base, slot) * (1 + take(gain, group))
    inputs = mouth.in_proj(mouth.embed(ids[:, 7:-1]))
    seq = torch.where((age == 0)[..., None], mouth.start_embedding, inputs)
    values = (condition + mouth.place_embedding[age % 4] + seq).flatten(0, 1)

    lengths = keep.long().sum(1, keepdim=True) + 8
    edge = torch.where(ends > 0, ends, lengths)
    widths = torch.cat((edge[:, 1:], lengths), 1) - edge
    widths = widths.masked_fill(ends < 8, 0).flatten()
    # A single small host transfer sizes every GDN2 bucket. Upper bound
    # is derived from T, including the case of no post-seed closes.
    sizes = [minimum]
    while sizes[-1] < n:
        sizes.append(sizes[-1] * 2)
    limits = torch.tensor([0, *sizes], device=device, dtype=torch.long)
    bins = torch.bucketize(widths, limits)
    order = bins.argsort()
    counts = torch.zeros_like(limits).scatter_add_(0, bins, torch.ones_like(bins)).tolist()

    src = (ends - 8 + n * torch.arange(b, device=device)[:, None]).flatten()
    # ranks are relative to the concatenation of all padded mouth outputs
    offsets = (limits[bins[order]].cumsum(0) - limits[bins[order]])
    inverse = torch.zeros_like(order).scatter_(0, order, offsets).view_as(ends)
    packed = []
    i = counts[0]
    for capacity, count in zip(sizes, counts[1:], strict=True):
        if not count:
            continue
        active = order[i:i+count]
        i += count
        step = torch.arange(capacity, device=device)
        valid = step < widths[active, None]
        index = (src[active, None] + step).masked_fill(~valid, 0)
        h = values[index].masked_fill(~valid[..., None], 0)
        for block in mouth.blocks:
            h = block(h)
        packed.append(h.flatten(0, 1))
    if not packed:
        raise ValueError("no scored tokens in minibatch")
    result = torch.cat(packed, 0)
    restore = (inverse.gather(1, slot) + age).masked_fill(~keep, 0)
    restored = result[restore]
    hidden = mouth.out_proj(mouth.ln_f(restored)).masked_fill(~keep[..., None], 0)
    return hidden, result.size(0) - keep.sum()
