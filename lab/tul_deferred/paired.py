"""Paired all-active WhiteMatter appends on the pinned Parcae cache."""
import torch

from span_cache import SpanBackbone
from unpack import check


class PairHistory(SpanBackbone):
    """Delay two consecutive four-token records until both are observable.

    The left record must start at an even ordinal. The right record then
    reads the left record's current pass, including across successive pairs
    that straddle a group wrap. There are six passes and seven dispatches.
    Regular consume() stays available for immediately refreshed records.
    """

    def __init__(self, model, batch, capacity, mode="refresh"):
        check(mode == "refresh" and model.backbone._plan() == (16, 6, 6),
              "paired execution requires all-active 16-group six-pass history")
        super().__init__(model, batch, capacity, mode)

    def consume_pair(self, ids):
        i, b = self.length, self.batch_size
        check(i >= self.groups and i % 2 == 0 and i + 2 <= self.capacity,
              "expected room for a pair at an even record index after prefill")
        check(ids.shape == (b, 8) and ids.dtype == torch.long,
              "expected eight committed token IDs per row")
        # Project both token tails and run the blind prelude in one batch.
        h = self._encode(ids)
        cos, sin = self._cos[i:i+2], self._sin[i:i+2]
        columns = self._kv[..., i:i+2, :]
        key, value = self.backbone._entries(h, cos, sin)
        columns[0, 0].copy_(key)
        columns[1, 0].copy_(value)

        # _prefix prepares the live workspace for the left query. Each
        # completed pass can then advance independently to the right query
        # by refreshing only group i % 16, including position i itself.
        prefix = self._prefix(i)
        left = h[:, :1]
        zero = torch.zeros_like(left)
        x, key, value = self._step(zero, left, prefix[:, 0], self._allowed[:, :i],
                                   cos[:1], sin[:1])
        columns[0, 1, ..., :1, :].copy_(key)
        columns[1, 1, ..., :1, :].copy_(value)

        # Batch order [right(s), left(s+1)] is the order of adjacent
        # versions in the workspace, so no history-sized concat is needed.
        # The masked left self slot must contain finite data even on reuse.
        live = self._live[..., :i+1, :]
        live[..., i:i+1, :].zero_()
        group = slice(i % self.groups, i + 1, self.groups)
        mixed = torch.cat((zero, x), dim=0)
        inputs = torch.cat((h[:, 1:], left), dim=0)
        positions = self._pos[i:i+2].flip(0).repeat_interleave(b)
        allowed = self._pos[:i+1] < positions[:, None, None, None]
        angles = tuple(t.flip(0).repeat_interleave(b, dim=0)[:, None, None, :]
                       for t in (cos, sin))

        for s in range(1, self.passes):
            live[:, s-1, ..., group, :].copy_(self._kv[:, s, ..., group, :])
            memory = live[:, s-1:s+1].flatten(1, 2)
            mixed, key, value = self._step(mixed, inputs, memory, allowed, *angles)
            # Each diagonal consists of the right slot at version s and
            # the left slot one version later. Copy each projection once.
            for side, entries in enumerate((key, value)):
                right = columns[side, s, ..., 1:, :]
                stride = columns.stride(1) - columns.stride(-2)
                diagonal = right.as_strided((2, *right.shape), (stride, *right.stride()))
                diagonal.copy_(entries.unflatten(0, (2, b)))

        # After the final update, _live is exactly the prefix that ordinary
        # append would have left after the right record. A subsequent call
        # can be an immediate append, another pair, or a group wrap.
        live[:, -1, ..., group, :].copy_(self._kv[:, -1, ..., group, :])
        x, key, value = self._step(mixed[:b], h[:, 1:], live[:, -1],
                                   self._allowed[:, :i+1], cos[1:], sin[1:])
        columns[0, -1, ..., 1:, :].copy_(key)
        columns[1, -1, ..., 1:, :].copy_(value)
        self.length = i + 1
        return self._last(x)
