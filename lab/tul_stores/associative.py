"""Causal slot memory for TUL records.

Afzal et al., Raven, §4.1 equations 18–20 and appendix A.5.
See docs/references/memory/raven/raven.pdf. This implements the recurrent
mixer. The surrounding TUL layers own residuals, normalization and the MLP.
The optional least-read eviction experiment is our own extension.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from lab.tul_stores.encoder import _scan


class UsageState(NamedTuple):
    kv: Tensor
    usage: Tensor
    live: Tensor
    phase: int

    def cache_bytes(self) -> int:
        return self.kv.nbytes + self.usage.nbytes + self.live.nbytes


class RavenStore(nn.Module):
    """Map committed records to same-width reads from a bounded KV bank.

    At record t the output includes the current write. Only feed this output
    to predictions strictly after that record. Give each independent cyclic
    version its own state. Reuse returned states without modifying inputs.

    The batched path applies two local triangular contractions and propagates
    one KV state per chunk. Its additional workspace is O(chunk_size * slots)
    per head per position, independent of total history. Only selected slots
    change, but the reference read and training arithmetic cover every slot.
    """

    def __init__(
        self, dim: int, heads: int, slots: int, topk: int, alpha: float, *,
        chunk_size: int = 16, prune_interval: int = 0, prune_count: int = 0,
    ):
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError("heads must evenly divide a positive dim")
        if not 1 <= topk <= slots:
            raise ValueError("require 1 <= topk <= slots")
        if alpha <= 0 or not math.isfinite(alpha) or chunk_size <= 0:
            raise ValueError("alpha must be finite and positive and chunk_size must be positive")
        if (prune_interval, prune_count) != (0, 0) and not (
            prune_interval > 0 and 0 < prune_count < slots
        ):
            raise ValueError("eviction requires positive interval and 0 < prune_count < slots")
        self.dim = dim
        self.heads = heads
        self.slots = slots
        self.topk = topk
        self.width = dim // heads
        self.alpha = alpha
        self.chunk_size = chunk_size
        self.prune_interval = prune_interval
        self.prune_count = prune_count
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.route_decay = nn.Linear(dim, heads * (slots + 1), bias=False)
        self.log_scale = nn.Parameter(torch.zeros(heads))
        self.out = nn.Linear(dim, dim, bias=False)

    def _prepare(self, x: Tensor, state: Tensor | UsageState | None):
        shape = (x.shape[0], self.heads, self.slots, 2 * self.width)
        if state is None:
            kv = x.new_zeros(shape, dtype=torch.float32)
            if not self.prune_interval:
                return kv, None
            usage = x.new_zeros(shape[:-1], dtype=torch.float32)
            return kv, UsageState(kv, usage, torch.zeros_like(usage, dtype=torch.bool), 0)
        if isinstance(state, UsageState):
            if not self.prune_interval or not 0 <= state.phase < self.prune_interval:
                raise ValueError("unexpected usage state or invalid pruning phase")
            if (state.usage.shape != shape[:-1] or state.live.shape != shape[:-1]
                    or state.live.dtype != torch.bool or state.usage.dtype != torch.float32
                    or state.usage.device != x.device or state.live.device != x.device):
                raise ValueError("invalid usage state")
            kv, tracker = state.kv, state
        else:
            if self.prune_interval:
                raise ValueError("expected UsageState including previous counts")
            kv, tracker = state, None
        if kv.shape != shape or kv.dtype != torch.float32 or kv.device != x.device:
            raise ValueError(f"expected fp32 KV {shape} on {x.device}")
        return kv, tracker

    def _project(self, x: Tensor):
        # Use the enclosing precision policy for the large projections.
        # Keep router logits, decay, recurrent states and their updates in fp32.
        h = self.heads
        qkv = self.qkv(x).unflatten(-1, (h, 3 * self.width)).transpose(1, 2)
        with torch.autocast(x.device.type, enabled=False):
            q, kv = qkv.float().split((self.width, 2 * self.width), dim=-1)
            raw = F.linear(x.float(), self.route_decay.weight.float())
            raw = raw.unflatten(-1, (h, self.slots + 1)).transpose(1, 2)
            scores, decay = raw.split((self.slots, 1), dim=-1)
            values, ix = scores.topk(self.topk, dim=-1, sorted=False)
            # softmax(log sigmoid) is normalized sigmoid and remains finite
            # for very negative logits. At topk=1 routing is nondifferentiable.
            mass = F.logsigmoid(values).softmax(-1) / self.alpha
            r = torch.zeros_like(scores).scatter(-1, ix, mass)
            a = -F.softplus(decay) * self.log_scale.float().exp()[None, :, None, None]
            return q, kv, a * r

    def _block(self, q: Tensor, kv: Tensor, g: Tensor, prev: Tensor):
        # g = log retention. Only compute the influence of i on j for i <= j.
        # exp(log retain through j - log retain through i) never overflows.
        if q.shape[-2] == 1:
            bank = torch.lerp(prev, kv, -g.transpose(-2, -1).expm1())
            keys, vals = bank.chunk(2, dim=-1)
            read = (q @ keys.transpose(-2, -1)).softmax(-1)
            return read @ vals, bank, read

        # Solve all chunks at once. Only their terminal affine maps need
        # a prefix scan. Zero log retention makes padded transitions identities.
        total = q.shape[-2]
        n = min(total, self.chunk_size)
        padding = (-total) % n

        def partition(x):
            if padding:
                x = F.pad(x, (0, 0, 0, padding))
            return x.unflatten(-2, (-1, n)).transpose(1, 2)

        def merge(x):
            return x.transpose(1, 2).flatten(2, 3)[:, :, :total]

        q, kv, g = partition(q), partition(kv), partition(g)
        keys, vals = kv.chunk(2, dim=-1)
        log_prefix = g.cumsum(-2)
        retain = log_prefix.exp()
        diff = log_prefix.unsqueeze(-2) - log_prefix.unsqueeze(-3)
        t = torch.arange(n, device=q.device)
        future = t[:, None] < t[None, :]
        weights = diff.masked_fill(future[..., None], -torch.inf).exp() * (-g.expm1()).unsqueeze(-3)
        writes = weights[..., -1, :, :].transpose(-2, -1) @ kv
        terminal = _scan(retain[..., -1, :, None], writes, prev)
        entering = torch.cat((prev[:, None], terminal[:, :-1]), dim=1)
        old_k, old_v = entering.chunk(2, dim=-1)
        # First contraction gives key logits per slot. The second sends
        # attention mass back to local values and the entering slot values.
        local = ((q @ keys.transpose(-2, -1)).unsqueeze(-1) * weights).sum(-2)
        read = ((q @ old_k.transpose(-2, -1)) * retain + local).softmax(-1)
        sources = (read.unsqueeze(-2) * weights).sum(-1)
        y = (read * retain) @ old_v + sources @ vals
        return merge(y), terminal[:, -1].clone(), merge(read)

    def _prune(self, state: UsageState, bank: Tensor, g: Tensor, read: Tensor):
        # Prune only after the last output of a complete interval. The selected
        # indices are discrete. Kept state values still receive gradients.
        phase = state.phase + read.shape[-2]
        with torch.no_grad():
            valid = state.live.unsqueeze(-2) | (g < 0).int().cumsum(-2).bool()
            live = valid[..., -1, :]
            usage = state.usage + (read * valid).sum(-2)
        if phase == self.prune_interval:
            rank = usage.masked_fill(~live, torch.inf).argsort(dim=-1, stable=True)
            remove = torch.zeros_like(live).scatter(-1, rank[..., :self.prune_count], True)
            live = live & ~remove
            bank = bank.masked_fill(remove.unsqueeze(-1), 0)
            usage = torch.zeros_like(usage)
            phase = 0
        return UsageState(bank, usage, live, phase)

    def forward(self, x: Tensor, state: Tensor | UsageState | None = None):
        """Consume [batch, records, dim]. Return reads of the same shape and final state."""
        if x.ndim != 3 or x.shape[-1] != self.dim or not x.shape[1]:
            raise ValueError("expected a nonempty [batch, records, dim] sequence")
        prev, tracker = self._prepare(x, state)
        q, kv, g = self._project(x)
        parts = []
        i = 0
        with torch.autocast(x.device.type, enabled=False):
            while i < x.shape[1]:
                count = x.shape[1]
                if tracker is not None:
                    count = min(count, self.prune_interval - tracker.phase)
                j = min(i + count, x.shape[1])
                y, prev, read = self._block(q[:, :, i:j], kv[:, :, i:j], g[:, :, i:j], prev)
                if tracker is not None:
                    tracker = self._prune(tracker, prev, g[:, :, i:j], read)
                    prev = tracker.kv
                parts.append(y)
                i = j
            reads = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
            reads = reads.transpose(1, 2).flatten(-2)
        return self.out(reads.to(x.dtype)), (prev if tracker is None else tracker)

    def step(self, x: Tensor, state: Tensor | UsageState | None = None):
        """Consume one committed record per row, [batch, dim]."""
        if x.ndim != 2:
            raise ValueError("expected [batch, dim]")
        y, next_state = self(x.unsqueeze(1), state)
        return y.squeeze(1), next_state
