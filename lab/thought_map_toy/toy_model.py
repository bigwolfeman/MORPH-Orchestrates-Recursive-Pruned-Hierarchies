"""Tiny model for the thought-map register toy. Same map math as lxtul/thought_map.py (Parcae testbed).

Arms (`cfg.arm`):
    thought_map          block-local prelude + thought map + Hillis-Steele join + map pointer head (+ plain pointer)
    join_off             G_r = A_r at every pass
    no_map               plain pointer head only (block-local prelude)
    open_view            plain pointer head only, full-causal prelude with `open_layers` layers
    oracle_keys          wiring check: keys from a fixed orthonormal table, gates 1 on program clause-final tokens
    oracle_keys_join_off the same with the join off (must NOT reach 1.0)

Shapes: tokens [B, nb, L]; the question block is the last block, blocks 0..nb-2 get a span map (M = nb-1 maps).
The map arms never let a state cross a block except through G.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from toy_data import BLOCK, CLAUSE_LEN, CLAUSES, Vocab

_EPS = 1e-6
ARMS = ("thought_map", "join_off", "no_map", "open_view", "oracle_keys", "oracle_keys_join_off")


def _l2(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + _EPS)


def _rms(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS)


def _fp32(x: Tensor):
    return torch.autocast(device_type=x.device.type, enabled=False)


def resolve_arm(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    return dict(
        oracle=arm.startswith("oracle"),
        join=arm in ("thought_map", "oracle_keys"),
        map_head=arm in ("thought_map", "join_off", "oracle_keys", "oracle_keys_join_off"),
        open_view=arm == "open_view",
    )


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, ff_mult * d, bias=False), nn.Linear(ff_mult * d, d, bias=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class ThoughtMap(nn.Module):
    """Token writes -> block maps A_r -> Hillis-Steele join. fp32."""

    def __init__(self, d: int, k: int, gate_bias_init: float):
        super().__init__()
        self.k = k
        self.key_a, self.key_s = nn.Linear(d, k, bias=False), nn.Linear(d, k, bias=False)
        for m in (self.key_a, self.key_s):
            nn.init.normal_(m.weight, std=0.02)
        self.gate_head = nn.Linear(d, 1)
        with torch.no_grad():
            self.gate_head.weight.zero_()
            self.gate_head.bias.fill_(float(gate_bias_init))

    def keys(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x [..., d] -> a, s (L2, [..., k]) and gate b [...] fp32."""
        with _fp32(x):
            x = x.float()
            return _l2(self.key_a(x)), _l2(self.key_s(x)), torch.sigmoid(self.gate_head(x))[..., 0]

    @staticmethod
    def factors(a: Tensor, s: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """C_t = I + u v^T with u = b (s - a), v = a."""
        return b[..., None] * (s - a), a

    @staticmethod
    def product_tree(u: Tensor, v: Tensor) -> Tensor:
        """Ordered product prod_c (I + u_c v_c^T), c = 0 on the LEFT. u, v [..., C, k] -> [..., k, k]. A zero u is I.
        Level 1 pairs straight from the rank-1 factors; later levels are batched [k, k] matmuls."""
        with _fp32(u):
            C = u.shape[-2]
            C2 = max(2, 1 << (C - 1).bit_length())
            if C2 != C:
                u, v = F.pad(u, (0, 0, 0, C2 - C)), F.pad(v, (0, 0, 0, C2 - C))
            u1, u2, v1, v2 = u[..., 0::2, :], u[..., 1::2, :], v[..., 0::2, :], v[..., 1::2, :]
            c = (v1 * u2).sum(-1, keepdim=True)
            U = torch.stack([u1, u2], -1)                                   # [..., C/2, k, 2]
            W = torch.stack([v1 + c * v2, v2], -2)                          # [..., C/2, 2, k]
            # (I + u1 v1^T)(I + u2 v2^T) = I + u1 (v1 + (v1.u2) v2)^T + u2 v2^T
            X = torch.eye(u.shape[-1], device=u.device, dtype=u.dtype) + U @ W
            while X.shape[-3] > 1:
                X = X[..., 0::2, :, :] @ X[..., 1::2, :, :]
            return X[..., 0, :, :]

    @staticmethod
    def join(G: Tensor, d: int) -> Tensor:
        """One doubling: G_r <- G_{r-d} @ G_r (G_r unchanged when r < d). Synchronous. G [B, M, k, k]."""
        M = G.shape[1]
        if d >= M:
            return G
        with _fp32(G):
            # slots r < d keep G_r (G_{r-d} is the identity there); slots r >= d get G_{r-d} @ G_r
            return torch.cat([G[:, :d], G[:, : M - d] @ G[:, d:]], 1)


class MapPointerHead(nn.Module):
    """`tmap_heads` heads: u = G l2(W_q h); logit_j = scale * rms(W_o u) . rms(W_k x_j)."""

    def __init__(self, d: int, heads: int, k: int, dh: int):
        super().__init__()
        self.hm, self.k, self.dh = heads, k, dh
        self.q = nn.Linear(d, heads * k, bias=False)
        self.kproj = nn.Linear(d, heads * dh, bias=False)
        for m in (self.q, self.kproj):
            nn.init.normal_(m.weight, std=0.02)
        self.o = nn.Parameter(torch.randn(heads, dh, k) * 0.02)
        self.log_scale = nn.Parameter(torch.full((heads,), math.log(math.sqrt(dh))))

    def logits(self, h: Tensor, G: Tensor, xk: Tensor) -> Tensor:
        """h [B,d] answer state, G [B,k,k], xk [B,N,d] -> [B, Hm, N] fp32."""
        B, N, _ = xk.shape
        with _fp32(h):
            q = _l2(self.q(h.float()).view(B, self.hm, self.k))
            u = torch.einsum("bij,bhj->bhi", G, q)
            o = _rms(torch.einsum("hdk,bhk->bhd", self.o.float(), u))
            kk = _rms(self.kproj(xk.float()).view(B, N, self.hm, self.dh))
            scale = self.log_scale.exp() / math.sqrt(self.dh)
            return torch.einsum("bhd,bnhd->bhn", o, kk) * scale[None, :, None]


class PlainPointerHead(nn.Module):
    def __init__(self, d: int, dh: int):
        super().__init__()
        self.dh = dh
        self.q, self.k = nn.Linear(d, dh, bias=False), nn.Linear(d, dh, bias=False)
        for m in (self.q, self.k):
            nn.init.normal_(m.weight, std=0.02)
        self.log_scale = nn.Parameter(torch.tensor(math.log(math.sqrt(dh))))

    def logits(self, h: Tensor, xk: Tensor) -> Tensor:
        with _fp32(h):
            q, k = _rms(self.q(h.float())), _rms(self.k(xk.float()))
            return torch.einsum("bd,bnd->bn", q, k) * (self.log_scale.exp() / math.sqrt(self.dh))


class ThoughtMapToy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        self.arm = resolve_arm(cfg.arm)
        self.v = Vocab(int(cfg.data.n_names), int(cfg.data.n_values))
        self.k = self.v.n_names if self.arm["oracle"] else int(m.tmap_dim)   # an orthonormal name table needs k >= names
        d = int(m.d_model)
        self.passes_max = int(cfg.max_passes)
        if self.arm["oracle"]:
            g = torch.Generator().manual_seed(int(m.oracle_seed))
            Q, _ = torch.linalg.qr(torch.randn(self.v.n_names, self.k, generator=g))
            self.register_buffer("table", Q, persistent=False)             # [names, k], orthonormal rows
            self.oracle_scale = float(m.oracle_scale)
            return
        self.emb = nn.Embedding(self.v.size, d)
        self.pos = nn.Embedding(BLOCK, d)
        n_layers = int(m.open_layers) if self.arm["open_view"] else int(m.prelude_layers)
        if self.arm["open_view"]:
            self.blk = nn.Embedding(int(m.max_blocks), d)
        self.layers = nn.ModuleList(Layer(d, int(m.n_heads), int(m.ff_mult)) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.plain = PlainPointerHead(d, int(m.head_dim))
        if self.arm["map_head"]:
            self.tmap = ThoughtMap(d, self.k, float(m.gate_bias_init))
            self.head = MapPointerHead(d, int(m.tmap_heads), self.k, int(m.head_dim))
            hm = int(m.tmap_heads)
            self.mix = nn.Linear(d, 1 + hm)                                 # softmax gate over (plain, map heads)
            with torch.no_grad():
                self.mix.weight.zero_()
                self.mix.bias.copy_(torch.tensor([float(m.plain_gate_bias)] + [float(m.map_gate_bias)] * hm))

    # ---------------------------------------------------------------- prelude
    def encode(self, tok: Tensor) -> Tensor:
        """tok [B, nb, L] -> states [B, nb, L, d]. Closed view: causal attention inside each block only."""
        B, nb, L = tok.shape
        x = self.emb(tok) + self.pos.weight[:L]
        valid = tok != self.v.PAD
        if self.arm["open_view"]:
            x = (x + self.blk.weight[:nb][None, :, None]).reshape(B, nb * L, -1)
            valid = valid.reshape(B, nb * L)
        else:
            x = x.reshape(B * nb, L, -1)
            valid = valid.reshape(B * nb, L)
        T = x.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        mask = ((causal[None] & valid[:, None, :]) | torch.eye(T, dtype=torch.bool, device=x.device))[:, None]
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x).reshape(B, nb, L, -1)

    # ---------------------------------------------------------------- maps
    def _oracle_factors(self, tok: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """a, s from the name table at program clause-final tokens (X = tok[t-3], Y = tok[t-1]), gate 1 there, else 0."""
        B, nb, L = tok.shape
        M = nb - 1
        pos = torch.arange(L, device=tok.device)
        final = (pos % CLAUSE_LEN == CLAUSE_LEN - 1)
        blk = torch.arange(M, device=tok.device)
        b = ((blk[:, None] >= 1) & (blk[:, None] <= nb - 3) & final[None]).float()[None].expand(B, -1, -1)
        xs = tok[:, :M].roll(3, -1).clamp(max=self.v.n_names - 1)           # name 3 tokens back
        ys = tok[:, :M].roll(1, -1).clamp(max=self.v.n_names - 1)
        return self.table[xs], self.table[ys], b

    def block_maps(self, a: Tensor, s: Tensor, b: Tensor) -> Tensor:
        u, v = ThoughtMap.factors(a, s, b)
        return ThoughtMap.product_tree(u, v)                               # [B, M, k, k]

    def _scan(self, A: Tensor, passes: Sequence[int]) -> dict[int, Tensor]:
        want, G, out = set(passes), A, {}
        for t in range(1, max(want) + 1):
            if t >= 2 and self.arm["join"]:
                G = ThoughtMap.join(G, 2 ** (t - 2))
            if t in want:
                out[t] = G
        return out

    # ---------------------------------------------------------------- read
    def _scatter(self, w: Tensor, tok_flat: Tensor) -> Tensor:
        """w [B, N] attention mass per earlier token j -> distribution over vocab: each j copies tok[j+1]."""
        nxt = torch.cat([tok_flat[:, 1:], tok_flat[:, :1]], 1)
        return torch.zeros(w.shape[0], self.v.size, device=w.device, dtype=w.dtype).scatter_add_(1, nxt, w)

    def _allow(self, tok_flat: Tensor, nb: int) -> Tensor:
        N = tok_flat.shape[1]
        return (torch.arange(N, device=tok_flat.device)[None] < (nb - 1) * BLOCK) & (tok_flat != self.v.PAD)

    def forward(self, tok: Tensor, passes: Sequence[int]) -> dict[int, Tensor]:
        """-> {pass count: probabilities over the vocabulary [B, V] fp32}."""
        B, nb, L = tok.shape
        tok_flat = tok.reshape(B, nb * L)
        allow = self._allow(tok_flat, nb)
        neg = -1e30                                   # finite in bf16 too (float32 min overflows a bf16 logit)
        if self.arm["oracle"]:
            a, s, b = self._oracle_factors(tok)
            Gs = self._scan(self.block_maps(a, s, b), passes)
            xq = tok[:, -1, -1]
            q = self.table[xq.clamp(max=self.v.n_names - 1)]
            prevname = tok_flat.roll(1, 1).clamp(max=self.v.n_names - 1)
            keymatch = self.table[prevname]                                  # [B, N, k]: key of the token BEFORE j
            ok = allow & (tok_flat == self.v.HAD)                            # j = the HAD token of an entry clause
            out = {}
            for t, G in Gs.items():
                u = torch.einsum("bij,bj->bi", G[:, -1], q)
                lg = (torch.einsum("bi,bni->bn", u, keymatch) * self.oracle_scale).masked_fill(~ok, neg)
                out[t] = self._scatter(torch.softmax(lg, -1), tok_flat)
            return out
        x = self.encode(tok)
        xk, h = x.reshape(B, nb * L, -1), x[:, -1, -1]
        plain = self.plain.logits(h, xk).masked_fill(~allow, neg)
        w_plain = torch.softmax(plain, -1)
        if not self.arm["map_head"]:
            p = self._scatter(w_plain, tok_flat)
            return {t: p for t in passes}
        a, s, b = self.tmap.keys(x[:, :-1])
        Gs = self._scan(self.block_maps(a, s, b), passes)
        with _fp32(h):
            alpha = torch.softmax(self.mix(h.float()), -1)                    # [B, 1 + Hm]
        out = {}
        for t, G in Gs.items():
            lg = self.head.logits(h, G[:, -1], xk).masked_fill(~allow[:, None], neg)
            w = alpha[:, :1] * w_plain + (alpha[:, 1:, None] * torch.softmax(lg, -1)).sum(1)
            out[t] = self._scatter(w, tok_flat)
        return out

    @staticmethod
    def nll(probs: Tensor, answer: Tensor) -> Tensor:
        return -torch.log(probs.gather(1, answer[:, None]).clamp_min(1e-9)).mean()

    # ---------------------------------------------------------------- diagnostics (map arms)
    @torch.no_grad()
    def diagnostics(self, tok: Tensor, prog: Tensor) -> dict:
        """Mean write gate on program clause-final tokens vs every other token of the map blocks, and the mean
        |off-diagonal inner product| of the 8 registers' write keys (mean a_t over a register's X clauses, L2)."""
        B, nb, L = tok.shape
        if not self.arm["map_head"] or self.arm["oracle"]:
            return {}
        x = self.encode(tok)
        a, _, b = self.tmap.keys(x[:, :-1])
        pos = torch.arange(L, device=tok.device)
        final = (pos % CLAUSE_LEN == CLAUSE_LEN - 1)[None, :].expand(nb - 1, -1).clone()
        final[0], final[nb - 2] = False, False                                # default and entry blocks are not program
        fin = final[None].expand(B, -1, -1)
        g_final, g_other = b[fin].mean().item(), b[~fin].mean().item()
        af = a[fin].view(B, (nb - 3) * CLAUSES, -1)                           # clause-final write keys, run order
        oh = F.one_hot(prog[..., 0], CLAUSES).float()                         # [B, C, 8]
        cnt = oh.sum(1)                                                       # [B, 8]
        mk = _l2(torch.einsum("bcr,bck->brk", oh, af))
        gram = torch.einsum("brk,bsk->brs", mk, mk).abs()
        pair = (cnt[:, :, None] > 0) & (cnt[:, None, :] > 0) & ~torch.eye(CLAUSES, dtype=torch.bool, device=tok.device)
        return dict(gate_clause=g_final, gate_other=g_other, key_overlap=(gram * pair).sum().item() / pair.sum().item())
