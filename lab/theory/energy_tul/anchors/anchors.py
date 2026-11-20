"""Anchor lines for the late-call register task (exact enumeration, no sampling).

Model (every assumption is here):
  * R registers, entry alphabet of size V.  A block is L statements `x = y`, x and y drawn
    independently and uniformly from the R registers (so `x = x`, a no-op, has probability 1/R).
  * The block's SOURCE MAP g : R -> R.  After the block, register x holds the entry value of
    register g(x).  g_L = tau_1 o ... o tau_L, tau = (x -> y, identity elsewhere).
  * A query is (entry state s, register x), x uniform.  Answer s(g(x)).
  * "distinct entries": s is a uniform injective assignment (needs V >= R).  Then the answer names
    g(x), so accuracy = P(reader names g(x)).
    "iid entries": s uniform on V^R.  Value collisions give extra credit.
  * A thought is any function of g.  A reader sees (thought, s, x).

Outputs anchors.json next to this file.  Run: nice -n 19 env OMP_NUM_THREADS=1 python3 anchors.py
"""
import itertools
import json
import math
import os
from fractions import Fraction
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LENGTHS = [4, 8, 16, 32]


# ---------------------------------------------------------------- closed forms
def self_source(R, L):
    """P(g(x) = x) = 1/R + (1 - 1/R)^(L+1).  Lean: Anchors.avg_selfSource."""
    return Fraction(1, R) + Fraction(R - 1, R) ** (L + 1)


def untouched(R, L):
    """P(register x is the target of no statement)."""
    return Fraction(R - 1, R) ** L


def max_count_cdf(m, K):
    """P(max cell count <= k), k = 0..m, for m balls thrown uniformly into K cells (exact)."""
    if K == 0:
        return [Fraction(1 if m == 0 else 0)] * (m + 1)
    out = []
    for k in range(m + 1):
        base = [Fraction(1, math.factorial(i)) if i <= k else Fraction(0) for i in range(m + 1)]
        acc = [Fraction(1)] + [Fraction(0)] * m
        e, b = K, base
        while e:
            if e & 1:
                acc = [sum(acc[i] * b[d - i] for i in range(d + 1)) for d in range(m + 1)]
            e >>= 1
            if e:
                b = [sum(b[i] * b[d - i] for i in range(d + 1)) for d in range(m + 1)]
        out.append(acc[m] * math.factorial(m) / Fraction(K) ** m)
    return out


def no_thought_iid(R, V, L):
    """Best blind accuracy with iid entries: E_s max_v [a*(s_x = v) + b*#(other registers = v)]."""
    a = self_source(R, L)
    b = (1 - a) / (R - 1)
    total = Fraction(0)
    for n0 in range(R):  # other registers that share the value of s_x
        p0 = math.comb(R - 1, n0) * Fraction(1, V) ** n0 * Fraction(V - 1, V) ** (R - 1 - n0)
        m = R - 1 - n0
        cdf = max_count_cdf(m, V - 1)
        own = a + b * n0
        prev = Fraction(0)
        for k in range(m + 1):
            pk = cdf[k] - prev
            prev = cdf[k]
            total += p0 * pk * max(own, b * k)
    return total


# ---------------------------------------------------------------- Moran chain on partition types
def moran(R, L):
    """Distribution of the kernel type of g (sorted group sizes) after L statements. Exact."""
    dist = {tuple([1] * R): Fraction(1)}
    for _ in range(L):
        new = {}
        for lam, p in dist.items():
            for i, c in enumerate(lam):
                for j, d in enumerate(lam):
                    w = Fraction(c * d, R * R)
                    if i == j:
                        nxt = lam
                    else:
                        l2 = list(lam)
                        l2[i] -= 1
                        l2[j] += 1
                        nxt = tuple(sorted((v for v in l2 if v > 0), reverse=True))
                    new[nxt] = new.get(nxt, 0) + p * w
        dist = new
    return dist


# ---------------------------------------------------------------- full map distribution (tensor)
def map_dist(R, Lmax):
    """Yields (L, p) for L = 0..Lmax."""
    p = np.zeros((R,) * R)
    p[tuple(range(R))] = 1.0
    yield 0, p
    for L in range(1, Lmax + 1):
        new = np.zeros_like(p)
        for x in range(R):
            q = p.sum(axis=x)
            for y in range(R):
                if y == x:
                    continue
                nv = np.moveaxis(new, (x, y), (0, 1))
                qv = np.moveaxis(q, y if y < x else y - 1, 0)
                for v in range(R):
                    nv[v, v] += qv[v]
        p = (new + R * p) / (R * R)
        yield L, p


def entropy_bits(p):
    v = p[p > 0]
    return float(-(v * np.log2(v)).sum())


def value_ceiling(p, R, lam):
    """Best accuracy (distinct entries) of a reader that sees s0 o g, s0 of kernel type lam."""
    cls = []
    for ci, c in enumerate(lam):
        cls += [ci] * c
    k = len(lam)
    M = np.zeros((k, R))
    for r, ci in enumerate(cls):
        M[ci, r] = 1.0
    total = 0.0
    seen = {}
    for x in range(R):
        # by relabelling symmetry the term depends only on the size of the class of x
        key = lam[cls[x]]
        if key not in seen:
            t = p
            for ax in range(R):
                if ax == x:
                    continue
                t = np.moveaxis(np.tensordot(M, t, axes=(1, ax)), 0, ax)
            t = np.moveaxis(t, x, 0).reshape(R, -1)  # rows j = g(x), columns = the others' classes
            s = 0.0
            for ci in range(k):
                rows = [j for j in range(R) if cls[j] == ci]
                s += t[rows].max(axis=0).sum()
            seen[key] = s
        total += seen[key]
    return total / R


def partitions(n, mx=None):
    mx = mx or n
    if n == 0:
        yield ()
        return
    for f in range(min(n, mx), 0, -1):
        for rest in partitions(n - f, f):
            yield (f,) + rest


def fano_ceiling(H, b, R):
    """Upper bound on accuracy (distinct entries) of any b-bit thought.  Fano per register."""
    need = max(0.0, (H - b) / R)

    def phi(e):
        h = 0.0 if e in (0.0, 1.0) else -e * math.log2(e) - (1 - e) * math.log2(1 - e)
        return h + e * math.log2(R - 1)

    lo, hi = 0.0, (R - 1) / R
    if phi(hi) < need:
        return 1 - hi
    for _ in range(80):
        mid = (lo + hi) / 2
        if phi(mid) >= need:
            hi = mid
        else:
            lo = mid
    return 1 - hi


# ---------------------------------------------------------------- quantiser search, R = 4
def lloyd(maps, w, R, N, rng, restarts=60):
    best, bestcb = -1.0, None
    for _ in range(restarts):
        idx = rng.choice(len(maps), size=N, replace=False, p=w)
        cb = maps[idx].copy()
        prev = -1.0
        for _ in range(50):
            agree = (maps[:, None, :] == cb[None, :, :]).sum(-1)  # (G, N)
            asg = agree.argmax(1)
            val = float((w * agree.max(1)).sum() / R)
            if val <= prev + 1e-15:
                break
            prev = val
            for t in range(N):
                sel = asg == t
                if not sel.any():
                    continue
                for x in range(R):
                    cb[t, x] = np.bincount(maps[sel, x], weights=w[sel], minlength=R).argmax()
        if prev > best:
            best, bestcb = prev, cb.copy()
    return best, bestcb


def threshold_bound(maps, w, R, N):
    """Lean: Anchors.acc_le_threshold.  min over tau of tau + N * max_c E[(agree/R - tau)^+]."""
    agree = (maps[:, None, :] == maps[None, :, :]).sum(-1) / R  # (G, C)
    best = 1.0
    for k in range(R + 1):
        tau = k / R
        m = float((w[:, None] * np.clip(agree - tau, 0, None)).sum(0).max())
        best = min(best, tau + N * m)
    return best


def exact_pair(maps, w, R):
    agree = (maps[:, None, :] == maps[None, :, :]).sum(-1).astype(np.int8)  # (G, C)
    best = 0.0
    for c in range(len(maps)):
        v = (w[:, None] * np.maximum(agree, agree[:, c:c + 1])).sum(0).max() / R
        best = max(best, float(v))
    return best


# ---------------------------------------------------------------- main
def main():
    out = {"assumptions": __doc__, "closed_form": [], "moran": [], "maps": {}}

    # 1. closed forms and the no-thought line, the whole grid
    for R in (4, 8, 16):
        for L in LENGTHS:
            row = {"R": R, "L": L,
                   "P_untouched": float(untouched(R, L)),
                   "E_untouched_registers": float(R * untouched(R, L)),
                   "P_self_source=no_thought_distinct": float(self_source(R, L)),
                   "chance_among_registers": 1 / R}
            for V in (4, 16, 64):
                row[f"no_thought_iid_V{V}"] = float(no_thought_iid(R, V, L))
                row[f"chance_V{V}"] = 1 / V
            out["closed_form"].append(row)

    # 2. rank (number of surviving entry registers), exact Moran chain
    for R in (4, 8, 16):
        for L in LENGTHS + [64, 128, 256]:
            d = moran(R, L)
            er = sum(len(l) * p for l, p in d.items())
            out["moran"].append({"R": R, "L": L, "E_rank": float(er),
                                 "P_rank1_constant_map": float(sum(p for l, p in d.items() if len(l) == 1)),
                                 "P_rank_full_permutation": float(d.get(tuple([1] * R), 0)),
                                 "rank_dist": {str(k): float(sum(p for l, p in d.items() if len(l) == k))
                                               for k in range(1, R + 1)}})

    # 3. full map distribution, R = 4 and R = 8
    rng = np.random.default_rng(0)
    for R, Lmax in ((4, 64), (8, 64)):
        res = {"entropy_bits_by_L": {}, "max_entropy_bits": R * math.log2(R), "by_L": {}}
        types = list(partitions(R))
        for L, p in map_dist(R, Lmax):
            H = entropy_bits(p)
            res["entropy_bits_by_L"][L] = H
            if L not in LENGTHS:
                continue
            a = float(self_source(R, L))
            blk = {"H_map_bits": H, "no_thought": a,
                   "check_sum": float(p.sum()),
                   "P_identity_map": float(p[tuple(range(R))])}
            # (b) value thought, by kernel type of the default state
            vc = {lam: value_ceiling(p, R, lam) for lam in types}
            blk["value_thought_by_default_type"] = {str(l): v for l, v in vc.items()}
            # (d) prefix-only thought for the inner block of (B ; A), |B| = |A| = L
            md = moran(R, L)
            blk["prefix_only_inner_block"] = float(sum(float(pr) * vc[l] for l, pr in md.items()))
            blk["prefix_only_by_prefix_len"] = {
                LB: float(sum(float(pr) * vc[l] for l, pr in moran(R, LB).items())) for LB in LENGTHS}
            # (c) accuracy against bits
            curve = []
            logR = math.log2(R)
            for k in range(R + 1):
                b = k * logR
                curve.append({"bits": b, "states": R ** k,
                              "achievable_store_k_registers": (k + (R - k) * a) / R,
                              "fano_upper": fano_ceiling(H, b, R),
                              "counting_upper_N_times_blind": min(1.0, R ** k * a)})
            blk["bits_curve"] = curve
            blk["fano_bits_needed_for_acc"] = {}
            for target in (0.9, 0.95, 0.99):
                bb = 0.0
                while fano_ceiling(H, bb, R) < target and bb < H + 1:
                    bb += 0.05
                blk["fano_bits_needed_for_acc"][target] = round(bb, 2)
            if R == 4:
                maps = np.array(list(itertools.product(range(R), repeat=R)), dtype=np.int64)
                w = np.array([p[tuple(m)] for m in maps])
                q = []
                for N in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                    lo, _ = lloyd(maps, w, R, N, rng) if N < 256 else (1.0, None)
                    q.append({"states": N, "bits": math.log2(N), "best_found_lower": lo,
                              "threshold_upper": min(1.0, threshold_bound(maps, w, R, N)),
                              "fano_upper": fano_ceiling(H, math.log2(N), R)})
                blk["quantiser_R4"] = q
                blk["exact_optimum_2_states"] = exact_pair(maps, w, R)
            res["by_L"][L] = blk
            print(R, L, json.dumps({k: v for k, v in blk.items() if not isinstance(v, (dict, list))}), flush=True)
        out["maps"][R] = res

    with open(os.path.join(HERE, "anchors.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote anchors.json")


if __name__ == "__main__":
    main()
