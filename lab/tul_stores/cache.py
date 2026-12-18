"""Incremental decoding with one active cyclic column per completed record.

Requires the pinned Parcae and experiment imports used by the training model.
"""
import torch
from torch.nn import functional as F

from lab.tul_stores.model import apply_store, choose_split, encode_records, split_points
from lxtul.pcalm.cached_detail import DetailCache
from lxtul.pcalm.cached_feedback import FeedbackCache
from placement import detail_read
from span_cache import SpanMouth
from unpack import check


def _bytes(state):
    if isinstance(state, torch.Tensor):
        return state.nbytes
    if isinstance(state, tuple):
        return sum(_bytes(field) for field in state)
    if state is None or isinstance(state, int):
        return 0
    raise TypeError(f"Unknown cache state {type(state)}")


class _History(FeedbackCache):
    """Keep cyclic position in record units and detail position in token units."""

    def __init__(self, model, capacity, total):
        super().__init__(model.backbone, 1, capacity, passes=6, groups=16)
        check(model.backbone._plan() == (16, 6, 6) and model.reader is None
              and model.detail.kind == "full" and model.mouth.context == 0,
              "expected blind cyclic model with full token detail")
        self.model = model
        self.detail = DetailCache(model, 1, total // 4)

    def reset(self):
        super().reset()
        if self.detail is not None:
            self.detail.reset()
        self.store_state = None

    def cache_bytes(self):
        return super().cache_bytes() + self.detail.cache_bytes() + _bytes(self.store_state)

    def publish(self, u, observed):
        # FeedbackCache.prefill and .append both call _finish with fresh
        # post-cyclic states and retain exactly the trained versions 0..6.
        self._inputs, self._observed = u, observed
        try:
            return self.append(u) if self.length else self.prefill(u)
        finally:
            self._inputs = self._observed = None

    def _finish(self, states, start):
        # Prefill updates the store on every record, but only the final
        # prompt record is read out to initialize the decoder.
        updated, self.store_state = apply_store(self.model, self._inputs, states, self.store_state)
        tokens = self._observed
        end = tokens.size(1)
        d = self.detail
        aligned = end - end % 4
        if aligned > d.length:
            d.consume(tokens[:, d.length:aligned])
        if end > aligned:
            # HistoryDetail projects whole groups of four. Only the valid
            # prefix of a partial group is visible. Retain the previous
            # aligned tail so the next complete projection can replace it.
            partial = F.pad(tokens[:, aligned:], (0, 4 - (end - aligned)))
            keys, values, _ = d.reader.project_block(d.embed(partial), d.tail)
            for side, projection in enumerate((keys, values)):
                d.storage[side, :, aligned:end].copy_(projection[:, :end - aligned])
        x = detail_read(d.reader, updated[:, -1:], d.storage[0, :, :end],
                        d.storage[1, :, :end], tokens.new_full((1, 1), end))
        return self.model.mouth.cond(self.backbone.ln_f(self._blind(x, self._coda))[:, 0])


class StoreGenerator:
    """Single-request sampler. End positions count observed tokens exclusively."""

    def __init__(self, model, batch, prefix, outputs):
        check(batch == 1 and prefix >= 136 and outputs >= 8 and prefix % 8 == outputs % 8 == 0,
              "expected one aligned prompt and aligned continuation")
        self.model, self.prefix, self.outputs, self.batch = model, prefix, outputs, batch
        self.routing = model.variant.routing
        check(self.routing in ("fixed", "random", "learned", "economical"), "unknown routing")
        self.stride = 8 if self.routing == "economical" else 4
        total = prefix + outputs
        self.bb = _History(model, total // self.stride - 1, total)
        self.mouth = SpanMouth(model.mouth)
        self.encoder_state = self._prompt_ends = None
        self._new_ends = []

    @property
    def ends(self):
        """Collect the trace outside the timing path, without a prefill device sync."""
        if self._prompt_ends is None:
            return []
        return self._prompt_ends[0].tolist() + self._new_ends

    def cache_bytes(self):
        """Persistent request tensors. Exclude model, caller, output and routing diagnostics."""
        return self.bb.cache_bytes() + self.mouth.cache_bytes() + _bytes(self.encoder_state)

    def _prefill(self, ids, draws):
        self.bb.reset()
        self._new_ends.clear()
        context, logits, self.encoder_state = self.model.encoder(self.model.embed(ids))
        close = torch.arange(8, self.prefix + 1, 8, device=ids.device)[None]
        if self.stride == 4:
            split, _ = split_points(self.model, logits, draws[:, :self.prefix // 8])
            close = torch.stack((close - 8 + split, close), dim=-1).flatten(1)
        self._prompt_ends = close
        return self.bb.publish(encode_records(self.model, context, close), ids)

    def _observe(self, tokens):
        context, scores, self.encoder_state = self.model.encoder(
            self.model.embed(tokens), self.encoder_state
        )
        return context, scores

    def _publish(self, tokens, end, context):
        self._new_ends.append(end)
        last = tokens.new_full((1, 1), context.size(1))
        return self.bb.publish(encode_records(self.model, context, last), tokens[:, :end])

    def generate(self, ids, *, forced=None, rng=None, mark=None, record=False, draws):
        check(not torch.is_grad_enabled() and not self.model.training, "inference only")
        check(ids.shape == (1, self.prefix) and ids.dtype == torch.long, "bad prompt")
        check((forced is None) != (rng is None), "provide forced tokens or sampling generator")
        total = self.prefix + self.outputs
        check(draws.shape == (1, total // 8, 5) and draws.device == ids.device
              and draws.is_floating_point(), "bad routing draws")
        if forced is not None:
            check(forced.shape == (1, self.outputs) and forced.dtype == torch.long
                  and forced.device == ids.device, "bad continuation")
        tokens = ids.new_empty((1, total))
        tokens[:, :self.prefix].copy_(ids)
        table = self.model.embed.weight[:self.model.cfg.vocab_size]
        if torch.is_autocast_enabled(ids.device.type):
            table = table.to(torch.bfloat16)
        logits, latents = [], []
        cond = self._prefill(ids, draws)
        if mark is not None:
            mark("prefill")

        for start in range(self.prefix, total, 8):
            if record:
                latents.append(cond)
            # Until a close, only the already committed prefix can be fed
            # to the encoder. After a close we can batch the remaining
            # observations at the end of the eight-token block.
            split = None
            pending = []
            if self.routing in ("learned", "random"):
                scores = draws.new_zeros((1, 1, 5), dtype=torch.float32)
                block_draws = draws[:, start // 8:start // 8 + 1]
            for j in range(8):
                t = start + j
                if self.routing == "fixed" and j == 4:
                    split = j
                    context, _ = self._observe(tokens[:, start:t])
                elif self.routing in ("learned", "random") and split is None and 2 <= j <= 6:
                    context, raw = self._observe(tokens[:, (start if j == 2 else t - 1):t])
                    pending.append(context)
                    scores[:, 0, j - 2] = raw[:, -1]
                    # Later entries remain unspecified until observed. Only
                    # the event "first accepted index equals j" is used.
                    proposed, _ = choose_split(self.model, scores, block_draws)
                    if bool(proposed[0, 0] == j):
                        split = j
                        context = torch.cat(pending, dim=1)
                if split == j:
                    cond = self._publish(tokens, t, context)
                    if record:
                        latents.append(cond)
                hidden = (self.mouth.begin(cond, ids[:, :0]) if j == 0
                          else self.mouth.advance_with(tokens[:, t - 1], cond))
                scores_t = (hidden @ table.T).float()
                if record:
                    logits.append(scores_t)
                output = (torch.multinomial(scores_t.softmax(-1), 1, generator=rng)[:, 0]
                          if forced is None else forced[:, t - self.prefix])
                tokens[:, t].copy_(output)
                if t == self.prefix and mark is not None:
                    mark("first")
            check(split is not None or self.stride == 8, "missing interior boundary")
            if start + 8 < total:
                context, _ = self._observe(tokens[:, start + (split or 0):start + 8])
                cond = self._publish(tokens, start + 8, context)

        check(self.bb.length == self.bb.capacity, "wrong number of active records")
        emitted = tokens[:, self.prefix:]
        if record:
            return emitted, torch.stack(logits, 1), torch.stack(latents, 1)
        return emitted
