"""Post-loop reader for two event streams, each ordered by its own clock.

The stream mask follows Multi-Stream LLMs, arXiv:2605.12460, with the
strictly earlier rule applied to *both* lanes, like Parcae's blind core.
Shared RoPE is the paper's default. Axial RoPE is a matched alternative.
An event here is a committed record, not a token the decoder is predicting.

    read = DuplexStore(dim=256, heads=4, position="axial")
    delta, cache = read(records, versions)
    following_delta, cache = read.step(record, version_row, cache)

The caller adds or gates the returned retrieval. The module never advances
the cyclic core or replaces its KV cache. For a table of versions the
reader uses exactly the pair needed at the last pass. For a table of
completed thoughts there are no intermediate versions to recover.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DuplexState(NamedTuple):
    key: Tensor          # [B,H,N * fields,head_dim]
    value: Tensor
    positions: Tensor    # [B,N,2] stream ranks, -1 means absent
    counts: Tensor       # [B,2] next stream ranks
    versions: int        # 1 = completed only, otherwise prelude and passes

    def cache_bytes(self) -> int:
        return self.key.nbytes + self.value.nbytes + self.positions.nbytes + self.counts.nbytes


class DuplexStore(nn.Module):
    """Read prior contextual records and latent revisions with one joint softmax.

    Inputs are [batch, events, dim]. An optional version axis in thought
    gives [batch, events, passes + 1, dim], starting with the prelude. The
    optional Boolean present tensor [batch, events, 2] enables gaps in either
    stream. A missing lane neither writes, queries, nor advances its clock.
    All KVs are append-only. Returning a new state preserves differentiability
    across calls and lets independent continuations share a prompt.
    """

    def __init__(self, dim: int, heads: int, *, position: str = "shared",
                 groups: int = 16, theta: float = 10000., stream_scale: float = 0.5):
        super().__init__()
        if min(dim, heads, groups) < 1 or dim % (4 * heads):
            raise ValueError("expected positive sizes and a head dimension divisible by four")
        if (position not in ("shared", "axial") or theta <= 1 or stream_scale <= 0
                or not math.isfinite(theta) or not math.isfinite(stream_scale)):
            raise ValueError("invalid duplex rotary settings")
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.position, self.groups = position, groups
        self.theta, self.stream_scale = theta, stream_scale
        self.stream = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.stream, std=dim**-0.5)
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.merge = nn.Linear(2 * dim, dim, bias=False)

    def _angles(self, ranks: Tensor) -> tuple[Tensor, Tensor]:
        pairs = self.head_dim // (4 if self.position == "axial" else 2)
        freqs = self.theta ** (-torch.arange(pairs, device=ranks.device, dtype=torch.float32) / pairs)
        angle = ranks[..., None].float() * freqs
        if self.position == "axial":
            # Only the stream axis changes when two lanes share a clock.
            lane = torch.arange(2, device=ranks.device, dtype=torch.float32)
            phase = self.stream_scale * lane[:, None] * freqs
            angle = torch.cat((angle, phase.expand_as(angle)), dim=-1)
        return angle.cos(), angle.sin()

    @staticmethod
    def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        # [B,N,lanes,H,head_dim]. Use FP32 angular arithmetic under autocast.
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).to(x.dtype)

    def _mask(self, pos: Tensor, n: int, versioned: bool) -> Tensor:
        # Chronological order defines visibility. Stream rank only selects
        # the cyclic version. Same-tick cross reads would violate causality.
        size = pos.size(1)
        time = torch.arange(size, device=pos.device)
        earlier = time[None, :] < time[-n:, None]
        present = pos >= 0
        if versioned:
            # In pass S a previous group has already published S, other
            # groups still expose S-1. Both lanes read at the thought clock.
            # If no thought event occurs at time i, the reader occupies the
            # next available thought rank, without consuming that rank.
            rank = present[..., 1].long().cumsum(1) - present[..., 1].long()
            group = rank % self.groups
            fresh = group[:, None, :] < group[:, -n:, None]
            record, thought = (p[:, None, :] for p in present.unbind(-1))
            cols = torch.stack((record.expand_as(fresh), thought & ~fresh, thought & fresh), -1)
        else:
            cols = present[:, None]
        return (earlier[None, :, :, None] & cols).flatten(-2).repeat_interleave(2, dim=1)[:, None]

    def forward(self, x: Tensor, thought: Tensor, state: DuplexState | None = None, *,
                present: Tensor | None = None) -> tuple[Tensor, DuplexState]:
        if x.ndim != 3 or x.shape[-1] != self.dim or x.size(1) == 0 or not x.is_floating_point():
            raise ValueError("expected contextual records [B,N,dim] with N > 0")
        b, n, d = x.shape
        versioned = thought.ndim == 4
        versions = thought.size(2) if versioned else 1
        if (not thought.is_floating_point() or (versioned and versions < 2)
                or thought.shape != ((b, n, versions, d) if versioned else x.shape)):
            raise ValueError("expected matching thoughts or [B,N,passes+1,dim] versions")
        if state is not None and (state.versions != versions or state.key.size(0) != b or
                                  state.key.shape[1::2] != (self.heads, self.head_dim)):
            raise ValueError("incompatible duplex cache")
        if present is None:
            present = torch.ones((b, n, 2), dtype=torch.bool, device=x.device)
        elif present.shape != (b, n, 2) or present.dtype != torch.bool:
            raise ValueError("present must be Boolean [B,N,2]")
        counts = present.long().cumsum(1)
        if state is not None:
            counts = counts + state.counts[:, None]
        ranks = (counts - 1).masked_fill(~present, -1)
        cos, sin = self._angles(ranks)
        latest = thought[:, :, -1] if versioned else thought
        pair = torch.stack((x, latest), dim=2) + self.stream.to(x.dtype)
        query = self.q(pair).unflatten(-1, (self.heads, self.head_dim))
        query = self._rotate(query, cos, sin).flatten(1, 2).transpose(1, 2)
        if versioned:
            previous = thought[:, :, -2] + self.stream[1].to(thought.dtype)
            pair = torch.stack((pair[:, :, 0], previous, pair[:, :, 1]), dim=2)
            cos = torch.cat((cos, cos[:, :, 1:]), dim=2)
            sin = torch.cat((sin, sin[:, :, 1:]), dim=2)
        key, value = self.kv(pair).unflatten(-1, (2, self.heads, self.head_dim)).unbind(-3)
        key = self._rotate(key, cos, sin).flatten(1, 2).transpose(1, 2)
        # The value view would pin the unrotated keys in the incremental cache.
        value = value.flatten(1, 2).transpose(1, 2).contiguous()
        if state is not None:
            if state.key.dtype != key.dtype:
                raise ValueError("duplex cache and current projection precision differ")
            key = torch.cat((state.key, key), dim=2)
            value = torch.cat((state.value, value), dim=2)
            ranks = torch.cat((state.positions, ranks), dim=1)
        mask = self._mask(ranks, n, versioned)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        reads = attended.transpose(1, 2).reshape(b, n, 2, d)
        result = self.merge(reads.masked_fill(~present[..., None], 0).flatten(-2))
        cache = DuplexState(key, value, ranks, counts[:, -1].clone(), versions)
        return result, cache

    def step(self, x: Tensor, thought: Tensor, state: DuplexState | None = None, *,
             present: Tensor | None = None) -> tuple[Tensor, DuplexState]:
        """Consume one tick [B,D], with optional [B,passes+1,D] thought."""
        mask = None if present is None else present[:, None]
        out, state = self(x[:, None], thought[:, None], state, present=mask)
        return out[:, 0], state
