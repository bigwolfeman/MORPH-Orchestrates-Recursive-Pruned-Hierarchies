"""Batch-one causal decoding with separate word, group and cyclic cursors."""
import torch
from torch.nn import functional as F

from .model import probability, ragged, ref
from lxtul.pcalm.cached_detail import DetailCache
from lxtul.pcalm.cached_feedback import FeedbackCache
from lxtul.pcalm.cached_mouth import MouthCache
from placement import detail_read


class _History(FeedbackCache):
    """Use ordinary six-pass publication, with token detail at the true end."""

    def __init__(self, model, capacity, tokens):
        # Even a short prompt uses the same cyclic workspace as a longer
        # request. The active prefix alone determines the visible versions.
        super().__init__(model.backbone, 1, max(17, capacity), passes=6, groups=16)
        self.model = model
        self.detail = DetailCache(model, 1, (tokens + 3) // 4)

    def reset(self):
        super().reset()
        if self.detail is not None:
            self.detail.reset()
        self.end = 0

    def publish(self, records, observed):
        end = observed.size(1)
        ref.check(self.end < end <= self.detail.capacity, "out-of-order publication")
        self.end = end
        detail = self.detail
        aligned = end - end % 4
        if aligned > detail.length:
            detail.consume(observed[:, detail.length:aligned])
        if aligned != end:
            # Project a scratch group. No padded key or value is read.
            # The aligned tail advances only once this group is complete.
            partial = F.pad(observed[:, aligned:], (0, 4 - (end - aligned)))
            k, v, _ = detail.reader.project_block(detail.embed(partial), detail.tail)
            for side, values in enumerate((k, v)):
                detail.storage[side, :, aligned:end].copy_(values[:, :end-aligned])
        return self.append(records) if self.length else self.prefill(records)

    def _finish(self, states, start):
        # The decoder resets at a full close. Only the most recent prompt
        # condition is needed, even when prefill published many versions.
        keys, values = self.detail.storage[:, :, :self.end].unbind(0)
        end = self._pos.new_full((1, 1), self.end)
        x = detail_read(self.detail.reader, states[:, -1:], keys, values, end)
        x = self.backbone.ln_f(self._blind(x, self._coda))
        return self.model.mouth.cond(x[:, 0])


class _Mouth(MouthCache):
    def advance_with(self, token, condition):
        ref.check(self._place >= 0, "missing initial decoder condition")
        self._place += 1
        m = self.mouth
        state = condition + m.place_embedding[self._place % 4] + m.in_proj(m.embed(token))
        return self._apply(state[:, None], first=False)


class StageDecoder:
    """Prefill full records in parallel, then consume each new word exactly once.

    The first eight words always supply two full records. From there a row
    may close both stages on every token, or never close either stage again.
    Keep the pending span and any partially closed group across decode calls.
    """

    def __init__(self, model, prefix, outputs):
        ref.check(prefix >= 8 and outputs > 0 and not model.training, "invalid stage request")
        self.model, self.prefix, self.outputs = model, prefix, outputs
        self.total = prefix + outputs
        self.limit = model.design.logit_bound
        self.learn_local = model.variant.local == "learned"
        self.learn_full = model.variant.upper == "learned"
        self.bb = _History(model, self.total - 6, self.total)
        self.mouth = _Mouth(model.mouth)
        weight = model.embed.weight
        self.ids = torch.empty((1, self.total), device=weight.device, dtype=torch.long)
        self.pending = weight.new_empty((1, self.total - 8, weight.size(1)))
        self.local = self.ids.new_empty(1, self.total, dtype=torch.bool)
        self.full = torch.empty_like(self.local)
        self.lower_state = self.upper_state = self.modulation = None
        self.base = self.condition = None
        self.cursor = self.last_local = self.local_count = self.last_full_rank = 0

    @property
    def length(self):
        return self.bb.length

    @property
    def open_tokens(self):
        return self.cursor - self.last_local

    @property
    def open_groups(self):
        return self.local_count - self.last_full_rank

    def cache_bytes(self):
        """Charge the allocated worst-case pending span and action trace."""
        buffers = (self.ids, self.pending, self.local, self.full, self.lower_state,
                   self.upper_state, self.modulation, self.base, self.condition)
        unique = {t.data_ptr(): t.nbytes for t in buffers if t is not None}
        return sum(unique.values()) + self.bb.cache_bytes() + self.mouth.cache_bytes()

    def _correct(self, group):
        gain, self.modulation = self.model.correction.step(group, self.modulation)
        self.condition = self.base * (1 + gain)

    def _full(self, u, end):
        self.base = self.bb.publish(u, self.ids[:, :end])
        self.condition = self.base
        self.modulation = None
        self.mouth.reset()

    def _predict(self, position):
        if position == self.bb.end:
            return self.mouth.begin(self.condition, self.ids[:, :0])
        return self.mouth.advance_with(self.ids[:, position - 1], self.condition)

    def prefill(self, ids, draws):
        """Encode only the observed prefix, including unclosed groups."""
        p, m = self.prefix, self.model
        ref.check(not torch.is_grad_enabled() and not m.training, "inference only")
        ref.check(ids.shape == (1, p) and ids.dtype == torch.long and ids.device == self.ids.device,
                  "bad prompt")
        ref.check(draws.shape == (1, p, 2) and draws.is_floating_point()
                  and draws.device == ids.device, "bad prompt draws")
        self.bb.reset()
        self.ids[:, :p].copy_(ids)
        self.local.zero_()
        self.full.zero_()
        context, score, self.lower_state = m.lower(m.embed(ids))
        count = torch.arange(1, p + 1, device=ids.device)[None]
        local = count % 2 == 0
        if self.learn_local:
            local = torch.where(count <= 8, local, draws[:, :, 0] < probability(score, self.limit))
        self.local[:, :p].copy_(local)
        ends = torch.nonzero(local[0]).T.contiguous() + 1
        means = ragged.segment_means(context, ends)
        upper, score, self.upper_state = m.upper(means)
        self.local_count = ends.size(1)
        high = torch.arange(1, self.local_count + 1, device=ids.device)[None] % 2 == 0
        if self.learn_full:
            uniform = draws[:, :, 1].gather(1, ends-1)
            high = torch.where(ends <= 8, high, uniform < probability(score, self.limit))
        self.full.scatter_(1, ends-1, high)
        ranks = torch.nonzero(high[0]).T.contiguous()
        submitted = ends.gather(1, ranks)
        # A trailing unclosed local group has no upper-layer residual yet.
        index = local.long().cumsum(1) - local.long()
        vectors = context + ragged.take(F.pad(upper - means, (0, 0, 0, 1)), index)
        u = m.chunk_in(ragged.segment_means(vectors, submitted, bins=4))
        last, self.last_full_rank = torch.stack((submitted[0, -1], ranks[0, -1]+1)).tolist()
        self.pending[:, :p-last].copy_(vectors[:, last:])
        self._full(u, last)

        # Reconstruct the surviving mouth history. Applying each correction
        # *after* its closing token keeps later words out of earlier states.
        rank = self.last_full_rank
        self.last_local = last
        for j, closed in enumerate(local[0, last:].tolist(), last):
            self._predict(j)
            if closed:
                self._correct(upper[:, rank])
                self.last_local = j + 1
                rank += 1
        ref.check(rank == self.local_count, "incomplete prompt history")
        self.cursor = p

    def _observe(self, draw):
        m, end = self.model, self.cursor
        context, score, self.lower_state = m.lower.step(m.embed(self.ids[:, end-1]), self.lower_state)
        n = end - self.bb.end
        self.pending[:, n-1].copy_(context)
        low = (bool(draw[0] < probability(score[0], self.limit))
               if self.learn_local else end % 2 == 0)
        if not low:
            return
        self.local[0, end-1] = True
        self.local_count += 1
        group = self.pending[:, self.last_local-self.bb.end:n]
        self.last_local = end
        mean = group.float().mean(1).to(context.dtype)
        upper, score, self.upper_state = m.upper.step(mean, self.upper_state)
        group.add_((upper - mean)[:, None])
        high = (bool(draw[1] < probability(score[0], self.limit))
                if self.learn_full else self.local_count % 2 == 0)
        if high:
            self.full[0, end-1] = True
            self.last_full_rank = self.local_count
            bins = ragged.segment_means(self.pending[:, :n], self.ids.new_full((1, 1), n), bins=4)
            self._full(m.chunk_in(bins), end)
        else:
            self._correct(upper)

    def _decode(self, draws, forced, rng, mark, record, table):
        """Consume a contiguous slice of the requested continuation."""
        start = self.cursor
        stop = start + draws.size(1)
        ref.check(self.prefix <= start < stop <= self.total, "decoder cursor exceeds capacity")
        logits = []
        for t in range(start, stop):
            hidden = self._predict(t)
            scores = (hidden @ table.T).float()
            if record:
                logits.append(scores)
            word = (torch.multinomial(scores.softmax(-1), 1, generator=rng)[:, 0]
                    if forced is None else forced[:, t-start])
            self.ids[:, t].copy_(word)
            if t == self.prefix and mark is not None:
                mark("first")
            self.cursor = t + 1
            # Charge every actual close, even on the last emitted word.
            self._observe(draws[0, t-start])
        if record:
            return torch.stack(logits, dim=1)

    def generate(self, ids, *, draws, forced=None, rng=None, mark=None, record=False):
        ref.check(draws.shape == (1, self.total, 2), "wrong action draw layout")
        ref.check((forced is None) != (rng is None), "need forced IDs or sampling generator")
        if forced is not None:
            ref.check(forced.shape == (1, self.outputs) and forced.dtype == torch.long
                      and forced.device == ids.device, "wrong continuation")
        table = self.model.embed.weight[:self.model.cfg.vocab_size]
        if torch.is_autocast_enabled(ids.device.type):
            table = table.to(torch.bfloat16)
        self.prefill(ids, draws[:, :self.prefix])
        if mark is not None:
            mark("prefill")
        logits = self._decode(draws[:, self.prefix:], forced, rng, mark, record, table)
        emitted = self.ids[:, self.prefix:].clone()
        if record:
            return emitted, logits, self.local.clone(), self.full.clone()
        return emitted
