"""Tiny model for the thought-map register toy. Same map math as lxtul/thought_map.py (Parcae testbed).

Arms (`cfg.arm`):
    thought_map          block-local prelude + thought map + Hillis-Steele join + map pointer head (+ plain pointer)
    join_off             G_r = A_r at every pass
    no_map               plain pointer head only (block-local prelude)
    open_view            plain pointer head only, full-causal prelude with `open_layers` layers
    oracle_keys          wiring check: keys from a fixed orthonormal table, gates 1 on program clause-final tokens
    oracle_keys_join_off the same with the join off (must NOT reach 1.0)
    shared_fixed         ONE key projection; writes at clause-final tokens only (a = K(x[t-3]), s = K(x[t-1]), q = K(h))
    shared_fixed_join_off the same with the join off
    shared_learned       ONE key projection; two block-local causal attention heads fetch a_t, s_t on every token
    shared_learned_clause the same fetch heads, but only the clause-final tokens write (slots [B, M, 8] as shared_fixed)
    shared_fixed_all     no fetch heads; EVERY token writes with a_t = K(x[t-3]), s_t = K(x[t-1]); t < 3 of a block cannot write
    shared_learned_bias  shared_learned + a learned score fetch_bias[head, t - j] added to the fetch attention scores
    shared_own           ONE key projection; every token writes: s_t = key(x_t) (own key), a_t = ONE causal fetch head over j < t
    shared_own_bias      shared_own + a learned score fetch_bias[0, t - j] added to the fetch scores
    shared_own_bias_readfetch  shared_own_bias + a SECOND fetch head (rq, rk, read_bias [1, L]) for the read key: softmax over the
                         strictly earlier non-PAD question-block tokens, read key = l2(sum_j w_j key(x_j))
    shared_run           no fetch heads. ONE key; running key r_t = decay (1 - g_t) r_(t-1) + g_t key(x_t) (raw key, fp32, state 0 at the
                         block start, PAD leaves it unchanged); write at t: s = l2(key(x_t)), a = l2(r_(t-1)), gate b_t (token 0: 0);
                         read key = l2(r at the answer token, its own contribution included); decay 2^(-1/run_half_life)
    shared_run_spread    the same, one decay per key direction, half-lives log-spaced run_half_life_min .. run_half_life_max
    shared_run_size      shared_run with the write gate times tanh(|r_(t-1)|)
    simplex_fixed        shared_fixed with softmax keys and the column-stochastic write D = I - b diag(a) + b s a^T
    oracle_simplex       wiring check: one-hot name keys, gate 1 on program clause-final tokens, simplex maps

Round 7 (the three arms of `_SPREAD_ARMS` only): `forward_all` gives a distribution at EVERY position (block m >= 1 reads G_(m-1) with its own
read key); `data.n_questions=8`, `loss.vocab_head`, `loss.dense` (see CLAUDE.md).

Shapes: tokens [B, nb, L]; the question block is the last block, blocks 0..nb-2 get a span map (M = nb-1 maps).
The map arms never let a state cross a block except through G.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from toy_data import BLOCK, CLAUSE_LEN, CLAUSES, N_REG, Vocab

_EPS = 1e-6
ARMS = ("thought_map", "join_off", "no_map", "open_view", "oracle_keys", "oracle_keys_join_off",
        "shared_fixed", "shared_fixed_join_off", "shared_learned", "simplex_fixed", "oracle_simplex",
        "shared_learned_clause", "shared_fixed_all", "shared_learned_bias", "shared_own", "shared_own_bias",
        "shared_own_bias_readfetch", "shared_run", "shared_run_spread", "shared_run_size")
_OWN = ("shared_own", "shared_own_bias", "shared_own_bias_readfetch")
_RUN = ("shared_run", "shared_run_spread", "shared_run_size")
_LEARNED_FETCH = ("shared_learned", "shared_learned_clause", "shared_learned_bias") + _OWN
_PER_TOKEN = ("shared_learned", "shared_learned_bias", "shared_fixed_all") + _OWN + _RUN  # slots [B, M, L]; else clause slots [B, M, 8]
_NO_JOIN = ("join_off", "no_map", "open_view", "oracle_keys_join_off", "shared_fixed_join_off")


def _l2(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + _EPS)


def _rms(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS)


def _fp32(x: Tensor):
    return torch.autocast(device_type=x.device.type, enabled=False)


_SPREAD_ARMS = ("shared_own_bias", "shared_own_bias_readfetch", "shared_run")       # arms that take the round 6 switches


def excitation(keys: Tensor, valid: Tensor, gamma: float) -> Tensor:
    """F = logdet(I + gamma Sigma / e) / (m log(1 + gamma k / m)) of the RAW keys [..., k] over the samples with valid [...] True.
    Sigma = centered covariance, e = mean ||key||^2 / k (uncentered, per sample and per dimension), m = min(k, N - 1). fp32,
    masked sums. F = 1 for an isotropic zero-mean cloud, 0 for constant keys; a shared component lowers it (e is uncentered)."""
    with _fp32(keys):
        k = keys.shape[-1]
        x, w = keys.float().reshape(-1, k), valid.float().reshape(-1, 1)
        n = w.sum().clamp_min(2)                                        # one sample has no spread; keeps the maths finite
        xc = x - (x * w).sum(0) / n
        sigma = (xc * w).T @ xc / n
        e = ((x * x).sum(-1, keepdim=True) * w).sum() / (n * k)
        a = torch.eye(k, device=x.device) + gamma * sigma / e.clamp_min(1e-12)
        logdet = 2 * torch.linalg.cholesky(a).diagonal().log().sum()
        m = (n - 1).clamp(max=k)
        return logdet / (m * torch.log1p(gamma * k / m))


def gate_hinge(z: Tensor, valid: Tensor, b0: float) -> tuple[Tensor, Tensor, Tensor]:
    """relu(1 - std(z)) + relu(b0 - mean(z)) over the valid logits z [...] -> (hinge, std, mean)."""
    w = valid.float()
    n = w.sum().clamp_min(2)
    zm = (z.float() * w).sum() / n
    std = (((z.float() - zm) ** 2 * w).sum() / n + 1e-8).sqrt()
    return F.relu(1 - std) + F.relu(b0 - zm), std, zm


def resolve_arm(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    return dict(
        oracle=arm.startswith("oracle"),
        join=arm not in _NO_JOIN,
        map_head=arm not in ("no_map", "open_view"),
        open_view=arm == "open_view",
        shared=arm.startswith(("shared", "simplex")),                  # one key projection for write, source and read
        simplex=arm.endswith("simplex") or arm == "simplex_fixed",
        learned_fetch=arm in _LEARNED_FETCH,                           # has the two fetch attention heads
        clause_write=arm == "shared_learned_clause",                   # fetch heads, but only clause-final tokens write
        fixed_all=arm == "shared_fixed_all",                           # fixed offsets, every token writes
        fetch_bias=arm in ("shared_learned_bias", "shared_own_bias", "shared_own_bias_readfetch"),  # learned offset score on the fetch
        read_fetch=arm == "shared_own_bias_readfetch",                 # second fetch head gives the read key
        running=arm in _RUN,                                           # running-key state, no fetch heads
        spread=arm == "shared_run_spread",                             # one decay per key direction
        size_write=arm == "shared_run_size",                           # write gate x tanh(|r_(t-1)|)
        own=arm in _OWN,                                               # s_t = own key, ONE fetch head over j < t
        per_token=arm in _PER_TOKEN,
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


def simplex_maps(a: Tensor, s: Tensor, b: Tensor) -> Tensor:
    """Per-write column-stochastic D = I - b diag(a) + b s a^T (a write key, s source key: distributions over k codes,
    b gate). a, s [..., C, k], b [..., C] -> ordered product (c = 0 on the LEFT) [..., k, k]. C must be a power of 2."""
    with _fp32(a):
        k = a.shape[-1]
        bb = b[..., None, None]
        D = torch.eye(k, device=a.device, dtype=a.dtype) + bb * (s[..., :, None] * a[..., None, :]
                                                                - torch.diag_embed(a))
        while D.shape[-3] > 1:
            D = D[..., 0::2, :, :] @ D[..., 1::2, :, :]
        return D[..., 0, :, :]


def run_half_lives(m, k: int, spread: bool) -> list[float]:
    """One half-life for every key direction, or log-spaced from run_half_life_min to run_half_life_max over the k directions."""
    if not spread:
        return [float(m.run_half_life)] * k
    lo, hi = float(m.run_half_life_min), float(m.run_half_life_max)
    return [lo * (hi / lo) ** (i / max(k - 1, 1)) for i in range(k)]


def contribution_weights(g: Tensor, f: Tensor, t: int) -> Tensor:
    """g, f [..., L] (write gate, per-step keep factor) -> w [..., t + 1]: w_j = g_j prod_(j < i <= t) f_i, the scalar weight of
    token j in the state r_t (r_t = f_t r_(t-1) + g_t key_t)."""
    suffix = torch.cumprod(f[..., 1:t + 1].flip(-1), -1).flip(-1)                    # [..., t]: prod_(i > j) f_i for j < t
    return g[..., :t + 1] * torch.cat([suffix, torch.ones_like(g[..., :1])], -1)


class SharedMap(nn.Module):
    """ONE key projection for write key, source key and read key. fp32 map math.
    fixed fetch: writes only at clause-final tokens (a = key(x[t-3]), s = key(x[t-1]), gate from x[t]); slots [B, M, 8].
    learned fetch: every token t fetches a_t, s_t by two block-local causal attention heads over key(x_j), j <= t;
    gate from x[t] on every token; slots [B, M, L]. simplex: a key is softmax(key(x) / tau), else L2.
    clause_write (with learned): the same fetch, kept only at clause-final tokens; slots [B, M, 8].
    fixed_all: no fetch heads; every token writes with a_t = key(x[t-3]), s_t = key(x[t-1]), gate 0 for t < 3; slots [B, M, L].
    fetch_bias (with learned): scores += fetch_bias[head, t - j], zero start.
    running (`half_lives` given, one per key direction): no fetch heads; `running_state` gives r_t = decay (1 - g_t) r_(t-1) + g_t key(x_t)
    inside each block; write at t: s = l2(key(x_t)), a = l2(r_(t-1)), gate sigmoid(gate_head(x_t)) (0 at token 0; x tanh|r_(t-1)| if
    size_write); read key = l2(r at the answer token); slots [B, M, L].
    own (with learned): s_t = key(x_t); ONE fetch head (fq, fk: d -> fetch_dim) gives a_t over j STRICTLY < t; token 0 of a block
    has no such j (it may attend itself) and its gate is forced to 0; slots [B, M, L]; fetch_bias is [1, L]."""

    def __init__(self, d: int, k: int, gate_bias_init: float, learned: bool, simplex: bool, tau: float, fetch_dim: int,
                 clause_write: bool = False, fixed_all: bool = False, fetch_bias: bool = False, own: bool = False,
                 half_lives: Sequence[float] | None = None, run_gate_bias: float = -2.0, size_write: bool = False,
                 key_center: bool = False, center_momentum: float = 0.99):
        super().__init__()
        self.k, self.learned, self.simplex, self.tau, self.fd = k, learned, simplex, tau, fetch_dim
        self.clause_write, self.fixed_all, self.own = clause_write, fixed_all, own
        self.nh = 1 if own else 2                                                  # fetch heads
        self.key = nn.Linear(d, k, bias=False)
        nn.init.normal_(self.key.weight, std=0.02)
        if learned:
            self.fq, self.fk = nn.Linear(d, self.nh * fetch_dim, bias=False), nn.Linear(d, self.nh * fetch_dim, bias=False)
            for m in (self.fq, self.fk):
                nn.init.normal_(m.weight, std=0.02)
        if fetch_bias:
            self.fetch_bias = nn.Parameter(torch.zeros(self.nh, BLOCK))                 # [head, offset t - j]
        else:
            self.register_parameter("fetch_bias", None)
        self.gate_head = nn.Linear(d, 1)
        with torch.no_grad():
            self.gate_head.weight.zero_()
            self.gate_head.bias.fill_(float(gate_bias_init))
        self.running, self.size_write = half_lives is not None, size_write
        if self.running:                                                                # created last: old arms keep their init
            self.state_gate = nn.Linear(d, 1)
            with torch.no_grad():
                self.state_gate.weight.zero_()
                self.state_gate.bias.fill_(float(run_gate_bias))
            assert len(half_lives) == k
            self.register_buffer("decay", torch.tensor([2.0 ** (-1.0 / float(h)) for h in half_lives]), persistent=False)
        self.cells = False                                                              # round 9: `add_cells` turns the slot-cell read on
        self.key_center, self.center_momentum = key_center, float(center_momentum)
        if key_center:                                                                  # kinds: 0 write, 1 source, 2 read
            self.register_buffer("center_mean", torch.zeros(3, k))
            self.register_buffer("center_seen", torch.zeros(3))

    def add_read_fetch(self, d: int, fetch_dim: int):
        """Second fetch head for the read key (own-key arm only); called last so no existing parameter's init moves."""
        self.rq, self.rk = nn.Linear(d, fetch_dim, bias=False), nn.Linear(d, fetch_dim, bias=False)
        for m in (self.rq, self.rk):
            nn.init.normal_(m.weight, std=0.02)
        self.read_bias = nn.Parameter(torch.zeros(1, BLOCK))                           # [1, offset (L-1) - j]

    def add_cells(self, d: int, n_cells: int):
        """Round 9 slot cells (`model.read=cells`): R cell keys, a selector from the prelude state, a selector temperature.
        Called last, so no existing parameter's init moves."""
        self.cell_q = nn.Parameter(torch.randn(n_cells, self.k))
        self.cell_sel = nn.Linear(d, self.k, bias=False)
        nn.init.normal_(self.cell_sel.weight, std=0.02)
        self.cell_log_scale = nn.Parameter(torch.tensor(math.log(math.sqrt(self.k))))
        self.cells = True

    def cell_alpha(self, x: Tensor) -> Tensor:
        """x [..., d] -> selection over the R cells [..., R] = softmax_r(scale * cos(cell_sel(x), Qn_r)), Qn = l2(cell_q)."""
        with _fp32(x):
            return torch.softmax(self.cell_log_scale.exp() * (_l2(self.cell_sel(x.float())) @ _l2(self.cell_q).T), -1)

    def read_cells(self, x: Tensor) -> Tensor:
        """x [..., d] -> read key [..., k] = sum_r alpha_r Qn_r (a convex blend of unit keys, NOT re-normalised)."""
        with _fp32(x):
            return self.cell_alpha(x) @ _l2(self.cell_q)

    def read_weights(self, xq: Tensor, valid: Tensor) -> Tensor:
        """xq [B, L, d] question block, valid [B, L] -> softmax weights [B, L] of the answer token (last) over j < L-1, valid j."""
        with _fp32(xq):
            xq = xq.float()
            L = xq.shape[1]
            pos = torch.arange(L, device=xq.device)
            sc = torch.einsum("bd,bjd->bj", self.rq(xq[:, -1]), self.rk(xq)) / math.sqrt(self.fd) + self.read_bias[0, L - 1 - pos]
            return torch.softmax(sc.masked_fill(~(valid & (pos < L - 1)), -1e30), -1)

    def read_weights_all(self, x: Tensor, valid: Tensor) -> Tensor:
        """x [B, M, L, d], valid [B, M, L] -> read-fetch weights [B, M, t, j] of EVERY position over the strictly earlier valid tokens of
        its block (position 0 may attend itself, as the write fetch does). At t = L-1 it equals `read_weights`."""
        with _fp32(x):
            x = x.float()
            L = x.shape[-2]
            pos = torch.arange(L, device=x.device)
            sc = torch.einsum("bmtd,bmjd->bmtj", self.rq(x), self.rk(x)) / math.sqrt(self.fd)
            sc = sc + self.read_bias[0, (pos[:, None] - pos[None]).clamp(min=0)]
            allow = (torch.ones(L, L, dtype=torch.bool, device=x.device).tril(-1)[None, None] & valid[:, :, None, :]) \
                | (torch.eye(L, dtype=torch.bool, device=x.device) & (pos == 0)[:, None])
            return torch.softmax(sc.masked_fill(~allow, -1e30), -1)

    def raw_read_all(self, x: Tensor, valid: Tensor) -> Tensor:
        """x [B, M, L, d] -> RAW read key of every position [B, M, L, k]: the running r_t (own token included), the read-fetch blend,
        the token's own key, or (round 9, `cells`) the slot-cell blend of the prelude state."""
        if self.cells:
            return self.read_cells(x)
        if self.running:
            return self.running_state(x, valid)[0]
        if hasattr(self, "rq"):
            with _fp32(x):
                return torch.einsum("bmtj,bmjk->bmtk", self.read_weights_all(x, valid), self.key(x.float()))
        return self.read_own_raw(x)

    def read_fetch_raw(self, xq: Tensor, valid: Tensor) -> Tensor:
        """-> raw read key [B, k] = sum_j w_j key(x_j)."""
        with _fp32(xq):
            return torch.einsum("bj,bjk->bk", self.read_weights(xq, valid), self.key(xq.float()))

    def read_fetch(self, xq: Tensor, valid: Tensor) -> Tensor:
        """-> read key [B, k] = l2(sum_j w_j key(x_j)) (centered first when key_center)."""
        return self.center(2, self.read_fetch_raw(xq, valid))

    def running_state(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """x [..., L, d], valid [..., L] bool -> r [..., L, k] (r_t INCLUDES token t), g [..., L] fp32.
        r_t = decay (1 - g_t) r_(t-1) + g_t key(x_t), raw key, state 0 before token 0. A PAD token has g = 0 and no decay."""
        with _fp32(x):
            x = x.float()
            kx = self.key(x)
            g = torch.sigmoid(self.state_gate(x))[..., 0] * valid.float()
            keep = torch.where(valid[..., None], self.decay * (1 - g[..., None]), torch.ones_like(kx))
            r, out = torch.zeros_like(kx[..., 0, :]), []
            for t in range(x.shape[-2]):                                           # L = 32 small steps; no in-place ops
                r = keep[..., t, :] * r + g[..., t, None] * kx[..., t, :]
                out.append(r)
            return torch.stack(out, -2), g

    def read_running_raw(self, xq: Tensor, valid: Tensor) -> Tensor:
        return self.running_state(xq, valid)[0][:, -1]

    def read_running(self, xq: Tensor, valid: Tensor) -> Tensor:
        """xq [B, L, d] question block -> read key [B, k] = l2(r at the last (answer) token) (centered first when key_center)."""
        return self.center(2, self.read_running_raw(xq, valid))

    def read_own_raw(self, h: Tensor) -> Tensor:
        with _fp32(h):
            return self.key(h.float())

    def raw_read(self, xq: Tensor, vq: Tensor, h: Tensor) -> Tensor:
        """Raw read key [B, k] of the arm: running r at the answer token, the read-fetch blend, or key(h)."""
        if self.running:
            return self.read_running_raw(xq, vq)
        return self.read_fetch_raw(xq, vq) if hasattr(self, "rq") else self.read_own_raw(h)

    def center(self, kind: int, raw: Tensor, mask: Tensor | None = None) -> Tensor:
        """l2(raw - mean_kind) when key_center else l2(raw). Training: mean over the `mask` samples of this batch (gradient flows),
        the running buffer follows it (the first batch sets it); eval: the buffer."""
        with _fp32(raw):
            if not self.key_center:
                return _l2(raw)
            if self.training:
                w = (torch.ones(raw.shape[:-1], device=raw.device) if mask is None else mask.float())[..., None]
                mean = (raw * w).sum(tuple(range(raw.ndim - 1))) / w.sum().clamp_min(1)
                with torch.no_grad():
                    old, seen = self.center_mean[kind], self.center_seen[kind] > 0
                    self.center_mean[kind] = torch.where(seen, self.center_momentum * old + (1 - self.center_momentum) * mean.detach(),
                                                         mean.detach())
                    self.center_seen[kind] = 1.0
            else:
                mean = self.center_mean[kind]
            return _l2(raw - mean)

    @staticmethod
    def write_mask(valid: Tensor) -> Tensor:
        """[B, M, L] valid -> tokens whose write is allowed: non-PAD, not token 0 of a block (its gate is forced to 0)."""
        return valid & (torch.arange(valid.shape[-1], device=valid.device) >= 1)

    def raw_writes(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Own-key and running arms: x [B, M, L, d] -> RAW write key a, RAW source key s [B, M, L, k], gate b [B, M, L] fp32."""
        with _fp32(x):
            x = x.float()
            L = x.shape[-2]
            if self.running:
                r, _ = self.running_state(x, valid)
                prev = F.pad(r, (0, 0, 1, 0))[..., :L, :]                              # r_(t-1); zero at token 0
                b = torch.sigmoid(self.gate_head(x))[..., 0] * (torch.arange(L, device=x.device) >= 1).float()
                if self.size_write:
                    b = b * torch.tanh((prev.pow(2).sum(-1) + _EPS).sqrt())
                return prev, self.key(x), b
            w = self.fetch_weights(x, valid)                                           # [B, M, 1, t, j]
            fetched = torch.einsum("bmhtj,bmjk->bmhtk", w, self.key(x))
            ok = (torch.arange(L, device=x.device) >= 1).float()                       # token 0: no earlier operand
            return fetched[:, :, 0], self.key(x), torch.sigmoid(self.gate_head(x))[..., 0] * ok

    def raw_keys(self, x: Tensor, valid: Tensor, xq: Tensor, vq: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The three kinds of raw key: write a, source s [B, M, L, k], read q [B, k], and the write mask [B, M, L]."""
        a, s, _ = self.raw_writes(x, valid)
        return a, s, self.raw_read(xq, vq, h), self.write_mask(valid)

    def _norm(self, z: Tensor) -> Tensor:
        return torch.softmax(z / self.tau, -1) if self.simplex else _l2(z)

    def read(self, h: Tensor) -> Tensor:
        """h [B, d] -> read key [B, k]."""
        with _fp32(h):
            return self._norm(self.key(h.float()))

    def fetch_weights(self, x: Tensor, valid: Tensor) -> Tensor:
        """x [B, M, L, d] fp32, valid [B, M, L] -> block-local causal attention weights [B, M, nh, t, j] of the fetch heads."""
        B, M, L, d = x.shape
        q = self.fq(x).view(B, M, L, self.nh, self.fd)
        kk = self.fk(x).view(B, M, L, self.nh, self.fd)
        sc = torch.einsum("bmtha,bmjha->bmhtj", q, kk) / math.sqrt(self.fd)
        if self.fetch_bias is not None:
            pos = torch.arange(L, device=x.device)
            sc = sc + self.fetch_bias[:, (pos[:, None] - pos[None]).clamp(min=0)]    # [2, t, j]; j > t is masked below
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril(-1 if self.own else 0)
        if self.own:
            eye = eye & (torch.arange(L, device=x.device) == 0)[:, None]               # only token 0 may attend itself (no NaN row)
        allow = (causal[None, None] & valid[:, :, None, :]) | eye
        return torch.softmax(sc.masked_fill(~allow[:, :, None], -1e30), -1)

    def writes(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x [B, M, L, d], valid [B, M, L] bool (not PAD) -> a, s [B, M, C, k], b [B, M, C] fp32."""
        if self.own or self.running:                                                   # raw keys, then (centered) L2
            a, s, b = self.raw_writes(x, valid)
            m = self.write_mask(valid)
            return self.center(0, a, m), self.center(1, s, m), b
        with _fp32(x):
            x = x.float()
            B, M, L, d = x.shape
            if self.fixed_all:
                kn = self._norm(self.key(x))
                ok = (torch.arange(L, device=x.device) >= CLAUSE_LEN - 1).float()      # t < 3: no operand 3 tokens back
                return (F.pad(kn, (0, 0, CLAUSE_LEN - 1, 0))[:, :, :L], F.pad(kn, (0, 0, 1, 0))[:, :, :L],
                        torch.sigmoid(self.gate_head(x))[..., 0] * ok)
            if not self.learned:
                xc = x.reshape(B, M, CLAUSES, CLAUSE_LEN, d)
                return (self._norm(self.key(xc[:, :, :, 0])), self._norm(self.key(xc[:, :, :, CLAUSE_LEN - 2])),
                        torch.sigmoid(self.gate_head(xc[:, :, :, CLAUSE_LEN - 1]))[..., 0])
            w = self.fetch_weights(x, valid)                                           # [B, M, 2, t, j]
            fetched = torch.einsum("bmhtj,bmjk->bmhtk", w, self.key(x))
            if self.clause_write:
                fin = slice(CLAUSE_LEN - 1, None, CLAUSE_LEN)
                return (_l2(fetched[:, :, 0, fin]), _l2(fetched[:, :, 1, fin]),
                        torch.sigmoid(self.gate_head(x[:, :, fin]))[..., 0])
            return _l2(fetched[:, :, 0]), _l2(fetched[:, :, 1]), torch.sigmoid(self.gate_head(x))[..., 0]


class MapPointerHead(nn.Module):
    """`tmap_heads` heads: u = G q; logit_j = scale * rms(W_o u) . rms(W_k x_j). q = l2(W_q h) per head, or (shared
    key arms, `own_q` False) the one read key passed in, the same for every head."""

    def __init__(self, d: int, heads: int, k: int, dh: int, own_q: bool = True):
        super().__init__()
        self.hm, self.k, self.dh = heads, k, dh
        self.q = nn.Linear(d, heads * k, bias=False) if own_q else None
        self.kproj = nn.Linear(d, heads * dh, bias=False)
        for m in (self.q, self.kproj):
            if m is not None:
                nn.init.normal_(m.weight, std=0.02)
        self.o = nn.Parameter(torch.randn(heads, dh, k) * 0.02)
        self.log_scale = nn.Parameter(torch.full((heads,), math.log(math.sqrt(dh))))

    def logits(self, h: Tensor, G: Tensor, xk: Tensor, q: Tensor | None = None) -> Tensor:
        """h [B,d] answer state, G [B,k,k], xk [B,N,d], q [B,k] shared read key or None -> [B, Hm, N] fp32."""
        B, N, _ = xk.shape
        with _fp32(h):
            q = _l2(self.q(h.float()).view(B, self.hm, self.k)) if q is None else q[:, None].expand(-1, self.hm, -1)
            u = torch.einsum("bij,bhj->bhi", G, q)
            o = _rms(torch.einsum("hdk,bhk->bhd", self.o.float(), u))
            kk = _rms(self.kproj(xk.float()).view(B, N, self.hm, self.dh))
            scale = self.log_scale.exp() / math.sqrt(self.dh)
            return torch.einsum("bhd,bnhd->bhn", o, kk) * scale[None, :, None]

    def logits_all(self, G: Tensor, q: Tensor, xk: Tensor) -> Tensor:
        """Shared read key at every position. G [B, M, k, k] (block m reads G[:, m]), q [B, M, L, k], xk [B, N, d] -> [B, M, L, Hm, N]."""
        B, N, _ = xk.shape
        with _fp32(q):
            u = torch.einsum("bmij,bmtj->bmti", G, q)
            o = _rms(torch.einsum("hdk,bmtk->bmthd", self.o.float(), u))
            kk = _rms(self.kproj(xk.float()).view(B, N, self.hm, self.dh))
            scale = self.log_scale.exp() / math.sqrt(self.dh)
            return torch.einsum("bmthd,bnhd->bmthn", o, kk) * scale[None, None, None, :, None]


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

    def logits_all(self, h: Tensor, xk: Tensor) -> Tensor:
        """h [B, M, L, d] (a query per position), xk [B, N, d] -> [B, M, L, N]."""
        with _fp32(h):
            q, k = _rms(self.q(h.float())), _rms(self.k(xk.float()))
            return torch.einsum("bmtd,bnd->bmtn", q, k) * (self.log_scale.exp() / math.sqrt(self.dh))


class ThoughtMapToy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        self.arm = resolve_arm(cfg.arm)
        self.spread_lambda, self.spread_gamma = float(m.get("spread_lambda", 0.0)), float(m.get("spread_gamma", 9.0))
        self.spread_gate, self.key_center = bool(m.get("spread_gate", False)), bool(m.get("key_center", False))
        if (self.spread_lambda > 0 or self.spread_gate or self.key_center) and cfg.arm not in _SPREAD_ARMS:
            raise ValueError(f"model.spread_lambda / spread_gate / key_center are valid only for {_SPREAD_ARMS}, not {cfg.arm!r}")
        lc = cfg.get("loss") or {}
        self.vocab_head, self.dense = bool(lc.get("vocab_head", False)), bool(lc.get("dense", False))
        self.n_q = int(cfg.data.get("n_questions", 1))
        if self.n_q not in (1, N_REG):
            raise ValueError(f"data.n_questions must be 1 or {N_REG}, got {self.n_q}")
        self.all_mode = self.n_q > 1 or self.dense                                   # the per-position forward and loss (round 7)
        if (self.all_mode or self.vocab_head) and cfg.arm not in _SPREAD_ARMS:
            raise ValueError(f"data.n_questions=8 / loss.dense / loss.vocab_head are valid only for {_SPREAD_ARMS}, not {cfg.arm!r}")
        if self.dense and not self.vocab_head:
            raise ValueError("loss.dense needs loss.vocab_head=true (a dense label is not always a copy of an earlier token)")
        self.combine, self.read = str(m.get("combine", "mix")), str(m.get("read", "run"))             # round 9 switches
        if self.combine not in ("mix", "sum") or self.read not in ("run", "cells"):
            raise ValueError(f"model.combine is mix | sum and model.read is run | cells, got {self.combine!r} / {self.read!r}")
        if (self.combine != "mix" or self.read != "run") and (cfg.arm != "shared_run" or not self.all_mode):
            raise ValueError("model.combine=sum / model.read=cells need arm shared_run and the per-position forward "
                             f"(data.n_questions=8 or loss.dense), not {cfg.arm!r}")
        if self.read == "cells" and self.key_center:
            raise ValueError("model.read=cells gives an un-normalised blend of unit keys; key_center would re-centre and re-normalise it")
        self.gate_b0, self.run_b0 = float(m.gate_bias_init), float(m.run_gate_bias_init)
        self.v = Vocab(int(cfg.data.n_names), int(cfg.data.n_values))
        self.ask_tail = int(cfg.data.ask_tail)                                  # answer-name token sits at BLOCK - 1 - ask_tail
        # answer positions in the question block, and how far back the asked name sits from each
        self.ans_pos = list(range(CLAUSE_LEN - 1, BLOCK, CLAUSE_LEN)) if self.n_q > 1 else [BLOCK - 1]
        self.name_back = CLAUSE_LEN - 1 if self.n_q > 1 else self.ask_tail
        self.k = self.v.n_names if self.arm["oracle"] else int(m.tmap_dim)   # an orthonormal name table needs k >= names
        d = int(m.d_model)
        self.passes_max = int(cfg.max_passes)
        if self.arm["oracle"]:
            g = torch.Generator().manual_seed(int(m.oracle_seed))
            Q, _ = torch.linalg.qr(torch.randn(self.v.n_names, self.k, generator=g))
            if self.arm["simplex"]:
                Q = torch.eye(self.v.n_names)                                # one-hot keys: a distribution per name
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
            if self.arm["shared"]:
                self.tmap = SharedMap(d, self.k, float(m.gate_bias_init), self.arm["learned_fetch"],
                                      self.arm["simplex"], float(m.simplex_tau), int(m.fetch_dim),
                                      self.arm["clause_write"], self.arm["fixed_all"], self.arm["fetch_bias"], self.arm["own"],
                                      run_half_lives(m, self.k, self.arm["spread"]) if self.arm["running"] else None,
                                      float(m.run_gate_bias_init), self.arm["size_write"],
                                      self.key_center, float(m.get("key_center_momentum", 0.99)))
            else:
                self.tmap = ThoughtMap(d, self.k, float(m.gate_bias_init))
            self.head = MapPointerHead(d, int(m.tmap_heads), self.k, int(m.head_dim), own_q=not self.arm["shared"])
            hm = int(m.tmap_heads)
            if self.combine == "mix":                                       # round 9 `sum` has no mixture gate at all
                self.mix = nn.Linear(d, 1 + hm)                             # softmax gate over (plain, map heads)
                with torch.no_grad():
                    self.mix.weight.zero_()
                    self.mix.bias.copy_(torch.tensor([float(m.plain_gate_bias)] + [float(m.map_gate_bias)] * hm))
            if self.arm["read_fetch"]:
                self.tmap.add_read_fetch(d, int(m.fetch_dim))                    # after every other parameter: shared init unchanged
            if self.vocab_head:                                                  # round 7: created last, only when on
                self.vocab_out = nn.Linear(d, self.v.size)
                nn.init.normal_(self.vocab_out.weight, std=0.02)
                nn.init.zeros_(self.vocab_out.bias)
                if self.combine == "mix":
                    self.mix_vocab = nn.Linear(d, 1)                             # the mixture gate's extra output
                    with torch.no_grad():
                        self.mix_vocab.weight.zero_()
                        self.mix_vocab.bias.fill_(float(m.get("vocab_gate_bias", 0.0)))
            if self.read == "cells":                                             # round 9: created after everything else
                self.tmap.add_cells(d, int(m.get("n_cells") or cfg.data.n_names))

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
        a, s = self.table[xs], self.table[ys]
        if self.arm["simplex"]:                                            # clause slots only (gate 0 elsewhere)
            fin = slice(CLAUSE_LEN - 1, None, CLAUSE_LEN)
            return a[:, :, fin], s[:, :, fin], b[:, :, fin]
        return a, s, b

    def block_maps(self, a: Tensor, s: Tensor, b: Tensor) -> Tensor:
        if self.arm["simplex"]:
            return simplex_maps(a, s, b)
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
        return self.forward_states(tok, passes)[0]

    def forward_states(self, tok: Tensor, passes: Sequence[int]) -> tuple[dict[int, Tensor], Tensor | None]:
        """forward plus the prelude states x [B, nb, L, d] (None for the oracle arms), so `spread_loss` need not run the prelude twice."""
        if self.combine != "mix":
            raise ValueError("model.combine=sum has only the per-position forward (forward_all)")
        B, nb, L = tok.shape
        tok_flat = tok.reshape(B, nb * L)
        allow = self._allow(tok_flat, nb)
        neg = -1e30                                   # finite in bf16 too (float32 min overflows a bf16 logit)
        if self.arm["oracle"]:
            a, s, b = self._oracle_factors(tok)
            Gs = self._scan(self.block_maps(a, s, b), passes)
            xq = tok[:, -1, BLOCK - 1 - self.ask_tail]                      # the asked name: the token right after ASK
            q = self.table[xq.clamp(max=self.v.n_names - 1)]
            prevname = tok_flat.roll(1, 1).clamp(max=self.v.n_names - 1)
            keymatch = self.table[prevname]                                  # [B, N, k]: key of the token BEFORE j
            ok = allow & (tok_flat == self.v.HAD)                            # j = the HAD token of an entry clause
            out = {}
            for t, G in Gs.items():
                u = torch.einsum("bij,bj->bi", G[:, -1], q)
                lg = (torch.einsum("bi,bni->bn", u, keymatch) * self.oracle_scale).masked_fill(~ok, neg)
                out[t] = self._scatter(torch.softmax(lg, -1), tok_flat)
            return out, None
        x = self.encode(tok)
        xk, h = x.reshape(B, nb * L, -1), x[:, -1, -1]
        plain = self.plain.logits(h, xk).masked_fill(~allow, neg)
        w_plain = torch.softmax(plain, -1)
        if not self.arm["map_head"]:
            p = self._scatter(w_plain, tok_flat)
            return {t: p for t in passes}, x
        a, s, b, q = self._writes(x, tok, h)
        Gs = self._scan(self.block_maps(a, s, b), passes)
        with _fp32(h):
            alpha = torch.softmax(self.mix(h.float()), -1)                    # [B, 1 + Hm]
        out = {}
        for t, G in Gs.items():
            lg = self.head.logits(h, G[:, -1], xk, q).masked_fill(~allow[:, None], neg)
            w = alpha[:, :1] * w_plain + (alpha[:, 1:, None] * torch.softmax(lg, -1)).sum(1)
            out[t] = self._scatter(w, tok_flat)
        return out, x

    # ---------------------------------------------------------------- round 7: a distribution at EVERY position
    def _alpha(self, h: Tensor) -> Tensor:
        """Mixture gate [..., 1 + Hm (+ 1 vocab)] at the states h [..., d]."""
        with _fp32(h):
            z = self.mix(h.float())
            return torch.softmax(torch.cat([z, self.mix_vocab(h.float())], -1) if self.vocab_head else z, -1)

    def forward_all(self, tok: Tensor, passes: Sequence[int]) -> tuple[dict[int, Tensor], Tensor]:
        """-> ({pass: next-token probabilities [B, nb, L, V] fp32}, prelude states x [B, nb, L, d]).
        A token of block m >= 1 reads the join state G_(m-1) of the blocks BEFORE it (the scan already holds G for every block), with the
        arm's read key at its own position (own: key(x_t); read fetch: the fetch head over the strictly earlier tokens of its block;
        running: r_t, own token included; `model.read=cells`: a softmax blend of R cell keys picked from the prelude state), and its
        pointer candidates are the non-PAD tokens of blocks < m (candidate j copies tok[j+1], as in `forward`). Combination
        (`model.combine`): `mix` = mixture of plain pointer + map heads (+ the vocabulary head when `loss.vocab_head`); `sum` = ONE
        softmax over the candidate scores plain + sum of the map heads' logits (+ the V vocabulary logits). Block 0 has no map and no
        candidates: it outputs the vocabulary head alone, or uniform 1/V without one (it carries no loss). At the last position of the
        question block of an n_questions=1 batch (vocab head off, mix) this equals `forward`."""
        return self._forward_all(tok, passes, None)

    def _sum_probs(self, zp: Tensor, lg: Tensor, allow: Tensor, zv: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """`combine=sum`. zp [B,M,L,N] plain logits, lg [B,M,L,Hm,N] map logits (masked candidates -1e30), allow [B,M,1,N], zv [B,M,L,V] or None
        -> (candidate probabilities [B,M,L,N], vocabulary probabilities [B,M,L,V] or None) of ONE softmax over (z_vocab, c), c = zp + sum_h lg."""
        with _fp32(zp):
            c = (zp + lg.sum(-2)).masked_fill(~allow, -1e30)
            if zv is None:
                return torch.softmax(c, -1), None
            sm = torch.softmax(torch.cat([zv, c], -1), -1)
            return sm[..., zv.shape[-1]:], sm[..., :zv.shape[-1]]

    def _scatter_pos(self, w: Tensor, tok_flat: Tensor) -> Tensor:
        """w [B, M, L, N] mass per candidate -> [B, M, L, V]: candidate j copies tok[j+1]."""
        B, M, L, N = w.shape
        nxt = torch.cat([tok_flat[:, 1:], tok_flat[:, :1]], 1)[:, None].expand(B, M * L, N)
        return torch.zeros(B, M * L, self.v.size, device=w.device).scatter_add_(2, nxt, w.reshape(B, M * L, N)).view(B, M, L, -1)

    def _forward_all(self, tok: Tensor, passes: Sequence[int], mass: dict | None) -> tuple[dict[int, Tensor], Tensor]:
        """`forward_all`; with `mass` (a dict) and combine=sum it also fills mass[pass] = candidate mass [B, M, L] of the joint softmax."""
        if self.cfg.arm not in _SPREAD_ARMS:
            raise ValueError(f"forward_all is valid only for {_SPREAD_ARMS}, not {self.cfg.arm!r}")
        B, nb, L = tok.shape
        M, N, V = nb - 1, nb * L, self.v.size
        x = self.encode(tok)
        valid = tok != self.v.PAD
        xr, xk, tok_flat = x[:, 1:], x.reshape(B, N, -1), tok.reshape(B, N)
        a, s, b = self.tmap.writes(x[:, :-1], valid[:, :-1])
        Gs = self._scan(self.block_maps(a, s, b), passes)
        raw = self.tmap.raw_read_all(xr, valid[:, 1:])
        q = raw if self.tmap.cells else self.tmap.center(2, raw, valid[:, 1:])                                # [B, M, L, k]
        allow = (torch.arange(N, device=tok.device)[None, :] < (torch.arange(M, device=tok.device)[:, None] + 1) * L)[None] \
            & valid.reshape(B, 1, N)                                                                          # [B, M, N]
        neg = -1e30
        zp = self.plain.logits_all(xr, xk).masked_fill(~allow[:, :, None], neg)                               # [B, M, L, N]
        summed = self.combine == "sum"
        if not summed:
            w_plain, alpha = torch.softmax(zp, -1), self._alpha(xr)                                           # alpha [B, M, L, C]
        with _fp32(xr):
            zv = self.vocab_out(xr.float()) if self.vocab_head else None                                      # [B, M, L, V]
            pv = torch.softmax(zv, -1) if (self.vocab_head and not summed) else None
            p0 = (torch.softmax(self.vocab_out(x[:, 0].float()), -1) if self.vocab_head
                  else torch.full((B, L, V), 1.0 / V, device=tok.device))
        out = {}
        for t, G in Gs.items():
            lg = self.head.logits_all(G, q, xk).masked_fill(~allow[:, :, None, None], neg)                    # [B, M, L, Hm, N]
            if summed:
                pc, pvs = self._sum_probs(zp, lg, allow[:, :, None], zv)
                p = self._scatter_pos(pc, tok_flat)
                if pvs is not None:
                    p = p + pvs
                if mass is not None:
                    mass[t] = pc.sum(-1)
            else:
                w = alpha[..., :1] * w_plain + (alpha[..., 1:1 + self.head.hm, None] * torch.softmax(lg, -1)).sum(-2)
                p = self._scatter_pos(w, tok_flat)
                if self.vocab_head:
                    p = p + alpha[..., -1:] * pv
            out[t] = torch.cat([p0[:, None], p], 1)
        return out, x

    def answer_probs(self, probs: Tensor) -> Tensor:
        """probs [B, nb, L, V] -> the distributions at the answer positions of the question block [B, A, V]."""
        return probs[:, -1, self.ans_pos]

    def labels(self, tok: Tensor, answers: Tensor, dense: bool) -> Tensor:
        """Training labels [B, nb, L] long, -100 = no loss. Answer positions carry the answer (answers [B, A]). With `dense`, every non-PAD
        token of a block >= 1 whose next token exists and is not PAD is labelled with it: the next token of its block, or for the last token
        of a block the first token of the next block (the last block has none). Block 0 carries no loss."""
        lab = torch.full_like(tok, -100)
        if dense:
            nxt = torch.cat([tok[:, :, 1:], torch.cat([tok[:, 1:, :1], torch.full_like(tok[:, :1, :1], self.v.PAD)], 1)], 2)
            keep = (tok != self.v.PAD) & (nxt != self.v.PAD)
            keep[:, 0] = False
            lab = torch.where(keep, nxt, lab)
        lab[:, -1, self.ans_pos] = answers
        return lab

    def labels_other(self, tok: Tensor, answers: Tensor) -> Tensor:
        """The dense labels with the answer positions ignored (-100): every labelled position that is not an answer."""
        return self.labels(tok, answers, True).masked_fill(self.labels(tok, answers, False) >= 0, -100)

    @staticmethod
    def pos_nll(probs: Tensor, labels: Tensor) -> Tensor:
        """Mean negative log-likelihood of `labels` (-100 = ignored) under probs [..., V] over the labelled positions."""
        m = labels >= 0
        p = probs.gather(-1, labels.clamp_min(0)[..., None])[..., 0]
        return -(torch.log(p.clamp_min(1e-9)) * m).sum() / m.sum().clamp_min(1)

    def _writes(self, x: Tensor, tok: Tensor, h: Tensor | None = None):
        """-> a, s, b over the M = nb-1 map blocks (slots: tokens, or clauses if fixed fetch), the shared read key."""
        if self.arm["shared"]:
            a, s, b = self.tmap.writes(x[:, :-1], tok[:, :-1] != self.v.PAD)
            if h is None:
                return a, s, b, None
            xq, vq = x[:, -1], tok[:, -1] != self.v.PAD
            if self.arm["running"]:
                return a, s, b, self.tmap.read_running(xq, vq)
            if self.arm["read_fetch"]:
                return a, s, b, self.tmap.read_fetch(xq, vq)
            return a, s, b, self.tmap.center(2, self.tmap.read_own_raw(h)) if self.arm["own"] else self.tmap.read(h)
        a, s, b = self.tmap.keys(x[:, :-1])
        return a, s, b, None

    def _spread_readings(self, x: Tensor, tok: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """-> F of the write, source and read keys (raw, before any centering) and the write mask, from states x [B, nb, L, d]."""
        valid = tok[:, :-1] != self.v.PAD
        g = self.spread_gamma
        if self.all_mode:                                                          # read keys at the answer positions of the question block
            a, s, _ = self.tmap.raw_writes(x[:, :-1], valid)
            q = self.tmap.raw_read_all(x[:, -1:], (tok[:, -1] != self.v.PAD)[:, None])[:, 0, self.ans_pos]       # [B, A, k]
            wm = self.tmap.write_mask(valid)
            return (excitation(a, wm, g), excitation(s, wm, g),
                    excitation(q, torch.ones(q.shape[:-1], dtype=torch.bool, device=q.device), g), wm)
        a, s, q, wm = self.tmap.raw_keys(x[:, :-1], valid, x[:, -1], tok[:, -1] != self.v.PAD, x[:, -1, -1])
        return (excitation(a, wm, g), excitation(s, wm, g),
                excitation(q, torch.ones(q.shape[0], dtype=torch.bool, device=q.device), g), wm)

    def spread_loss(self, tok: Tensor, x: Tensor | None = None) -> tuple[Tensor, dict]:
        """Key spread term (`1 - F`, mean over the write, source and read keys) [+ the gate hinges when spread_gate], computed from
        DETACHED prelude states (`x` from `forward_states`, or a fresh encode), so it moves only the map's own parameters.
        -> (term, stats of detached 0-d tensors)."""
        if self.cfg.arm not in _SPREAD_ARMS:
            raise ValueError(f"spread_loss is valid only for {_SPREAD_ARMS}")
        x = (self.encode(tok) if x is None else x).detach().float()
        fw, fs, fq, wm = self._spread_readings(x, tok)
        term = ((1 - fw) + (1 - fs) + (1 - fq)) / 3
        st = dict(spread_F_write=fw.detach(), spread_F_source=fs.detach(), spread_F_read=fq.detach(), spread_key_term=term.detach())
        if self.spread_gate:
            valid = tok[:, :-1] != self.v.PAD
            gate, std, zm = gate_hinge(self.tmap.gate_head(x[:, :-1])[..., 0], wm, self.gate_b0)
            if self.arm["running"]:
                gs, _, _ = gate_hinge(self.tmap.state_gate(x[:, :-1])[..., 0], valid, self.run_b0)
                gate = (gate + gs) / 2
            term = term + gate
            st.update(spread_gate_term=gate.detach(), gate_logit_std=std.detach(), gate_logit_mean=zm.detach())
        return term, st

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
        a, _, b, _ = self._writes(x, tok)
        if self.arm["shared"] and not self.arm["per_token"]:
            # clause slots (fixed fetch, or learned fetch with clause-end writes): slots are clause-final tokens; "other" = the default and entry blocks' clause-final tokens
            g_final = b[:, 1:nb - 2].mean().item()
            g_other = torch.cat([b[:, 0].flatten(), b[:, nb - 2].flatten()]).mean().item()
            af = a[:, 1:nb - 2].reshape(B, (nb - 3) * CLAUSES, -1)
        else:
            pos = torch.arange(L, device=tok.device)
            # "clause" tokens are the writers: the clause-final token, or for the own-key arms the Y token (clause position 2)
            wpos = CLAUSE_LEN - 2 if (self.arm["own"] or self.arm["running"]) else CLAUSE_LEN - 1
            final = (pos % CLAUSE_LEN == wpos)[None, :].expand(nb - 1, -1).clone()
            final[0], final[nb - 2] = False, False                            # default and entry blocks are not program
            fin = final[None].expand(B, -1, -1)
            g_final, g_other = b[fin].mean().item(), b[~fin].mean().item()
            af = a[fin].view(B, (nb - 3) * CLAUSES, -1)                       # clause-final write keys, run order
        oh = F.one_hot(prog[..., 0], CLAUSES).float()                         # [B, C, 8]
        cnt = oh.sum(1)                                                       # [B, 8]
        mk = _l2(torch.einsum("bcr,bck->brk", oh, af))
        gram = torch.einsum("brk,bsk->brs", mk, mk).abs()
        pair = (cnt[:, :, None] > 0) & (cnt[:, None, :] > 0) & ~torch.eye(CLAUSES, dtype=torch.bool, device=tok.device)
        out = dict(gate_clause=g_final, gate_other=g_other, key_overlap=(gram * pair).sum().item() / pair.sum().item())
        if self.arm["learned_fetch"]:
            # fetch attention mass at program writer tokens: head 0 on the X name (t-3), head 1 on the Y name (t-1);
            # own-key arms: the one head on the X name (t-2) at the Y token
            with _fp32(x):
                w = self.tmap.fetch_weights(x[:, :-1].float(), tok[:, :-1] != self.v.PAD)      # [B, M, 2, t, j]
            pos = torch.arange(L, device=tok.device)
            wpos = CLAUSE_LEN - 2 if self.arm["own"] else CLAUSE_LEN - 1
            fm = (pos % CLAUSE_LEN == wpos)[None, :].expand(nb - 1, -1).clone()
            fm[0], fm[nb - 2] = False, False
            heads = ((0, CLAUSE_LEN - 2, "fetch_a_mass"),) if self.arm["own"] else (
                (0, CLAUSE_LEN - 1, "fetch_a_mass"), (1, 1, "fetch_s_mass"))
            for h, off, name in heads:
                j = (pos - off).clamp(min=0)[None, None, :, None].expand(B, nb - 1, L, 1)
                out[name] = w[:, :, h].gather(-1, j)[..., 0][fm[None].expand(B, -1, -1)].mean().item()
            if self.arm["fetch_bias"]:
                out["fetch_bias"] = [[round(v, 3) for v in r] for r in self.tmap.fetch_bias[:, :CLAUSES].tolist()]
        if self.arm["read_fetch"]:                                                # weight on the asked-name token of the question block
            if self.all_mode:                                                     # mean over the answer positions, the name `name_back` before
                w = self.tmap.read_weights_all(x[:, -1:], tok[:, -1:] != self.v.PAD)[:, 0]          # [B, L, L]
                out["read_fetch_mass"] = torch.stack([w[:, t, t - self.name_back].mean() for t in self.ans_pos]).mean().item()
            else:
                w = self.tmap.read_weights(x[:, -1], tok[:, -1] != self.v.PAD)
                out["read_fetch_mass"] = w[:, BLOCK - 1 - self.ask_tail].mean().item()
        if self.all_mode and self.combine == "sum":                               # candidate mass of the joint softmax at the answer positions
            mass: dict = {}
            self._forward_all(tok, [self.passes_max], mass)
            out["sum_ptr_mass"] = mass[self.passes_max][:, -1, self.ans_pos].mean().item()
        elif self.all_mode:                                                       # mixture shares at the answer positions
            al = self._alpha(x[:, -1, self.ans_pos])
            out.update(mix_plain_share=al[..., 0].mean().item(), mix_map_share=al[..., 1:1 + self.head.hm].sum(-1).mean().item())
            if self.vocab_head:
                out["mix_vocab_share"] = al[..., -1].mean().item()
        if self.read == "cells":                                                  # selection sharpness; name -> nearest cell (diagnostic only)
            with _fp32(x):
                al = self.tmap.cell_alpha(x[:, -1, self.ans_pos])                 # [B, A, R]
                names = tok[:, -1, [p - self.name_back for p in self.ans_pos]]    # the 8 asked names
                kn = _l2(self.tmap.key(self.emb(names).float()))
                cos = kn @ _l2(self.tmap.cell_q).T                                # [B, A, R]
                out.update(cell_sel_max=al.max(-1).values.mean().item(), cell_name_match=cos.max(-1).values.mean().item())
        if self.arm["running"]:
            out.update(self._running_diagnostics(x, tok))
            if self.read == "cells":
                out.pop("read_name_share")                                        # the read key is not the running state any more
        if self.cfg.arm in _SPREAD_ARMS:
            fw, fs, fq, _ = self._spread_readings(x, tok)                         # raw keys, so treated and untreated runs read alike
            out.update(spread_F_write=fw.item(), spread_F_source=fs.item(), spread_F_read=fq.item())
        return out

    def _running_diagnostics(self, x: Tensor, tok: Tensor) -> dict:
        """State gate on name tokens (clause positions 0, 2) vs the other tokens of the program blocks; share of the state r_(t-1)
        at program Y tokens that came from the X token 2 back; share of the answer-token state that came from the asked name.
        Contribution weights w_j = g_j prod_(j < i <= t) dbar (1 - g_i), dbar = mean decay over the k directions (PAD: factor 1)."""
        B, nb, L = tok.shape
        with _fp32(x):
            xf, valid = x.float(), tok != self.v.PAD
            dbar = self.tmap.decay.mean()
            r, g = self.tmap.running_state(xf[:, :-1], valid[:, :-1])
            f = torch.where(valid[:, :-1], dbar * (1 - g), torch.ones_like(g))
            pos = torch.arange(L, device=tok.device)
            prog = torch.zeros(nb - 1, dtype=torch.bool, device=tok.device)
            prog[1:nb - 2] = True
            name = ((pos % CLAUSE_LEN == 0) | (pos % CLAUSE_LEN == CLAUSE_LEN - 2))[None, :]
            sel = lambda m: m[None].expand(B, -1, -1)
            out = dict(state_gate_name=g[sel(prog[:, None] & name)].mean().item(),
                       state_gate_other=g[sel(prog[:, None] & ~name)].mean().item())
            shares = []
            for c in range(CLAUSES):
                t = CLAUSE_LEN * c + CLAUSE_LEN - 2                               # Y token; the state r_(t-1) holds tokens <= t-1
                w = contribution_weights(g[:, 1:nb - 2], f[:, 1:nb - 2], t - 1)
                shares.append((w[..., t - 2] / w.sum(-1)).mean())
            out["state_x_share"] = torch.stack(shares).mean().item()
            gq = self.tmap.running_state(xf[:, -1], valid[:, -1])[1]
            fq = torch.where(valid[:, -1], dbar * (1 - gq), torch.ones_like(gq))
            shares = []
            for t in self.ans_pos:                                                # the answer position(s); the name sits `name_back` before
                w = contribution_weights(gq, fq, t)
                shares.append((w[:, t - self.name_back] / w.sum(-1)).mean())
            out["read_name_share"] = torch.stack(shares).mean().item()
            return out
