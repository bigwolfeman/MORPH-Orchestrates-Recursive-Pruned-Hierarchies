"""Finite checks behind the decision table.  Exact arithmetic (integers, fractions, free monoid).

1. Design 2 (key-to-key delta map), orthonormal keys, gate 1: G e_z = e_(source of z) for EVERY
   copy program of length <= 5 on 3 registers and 20000 random programs of length 32 on 8 registers.
2. Delta rule with raw values (M <- M (I - k k^T) + v k^T, orthonormal keys, value = the source
   NAME): `Z takes X, X takes Y` and `X takes Y, Z takes X` give the same matrix, different maps.
   Hebbian (M <- M + v k^T): same pair.  The affine pair (A, B) of the two programs is equal too.
   2b: a second pair that differs only in a clause that is later overwritten.
3. Delta-rule store alone is not joinable: [] and [write (k1, 0)] have the same store, different
   action on the store of [write (k1, v1)].
4. Hillis-Steele scan (thought_map.ThoughtMap.join) in the FREE monoid (a state is the list of span
   ids it multiplies): with every slot active, after T passes G_r is the product of the last
   min(r + 1, 2^(T-1)) spans, exact and causal, all S <= 64, T <= 8.  With per-slot depths
   (a slot runs passes 1..D_r) the result can SKIP a span in the middle: counted here.
5. Affine maps of the line that keep a finite set inside itself satisfy f^3 = f on it (the Lean
   theorem `affine_finite_cube`), brute force over integer a, b and all subsets of {-3..3}.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 design_checks.py
"""
import itertools
import random
from fractions import Fraction

import numpy as np

random.seed(0)


def src(prog, R):
    """Source map of a program in text order: run the clauses on the identity state."""
    s = list(range(R))
    for x, y in prog:
        s[x] = s[y]
    return s


def key_write(R, x, y):
    C = np.eye(R, dtype=np.int64)
    C[:, x] = 0
    C[y, x] = 1                       # I + (e_y - e_x) e_x^T
    return C


def span_map(prog, R):
    G = np.eye(R, dtype=np.int64)
    for x, y in prog:                 # earlier clause on the LEFT
        G = G @ key_write(R, x, y)
    return G


# ---- 1
n = 0
R = 3
for L in range(6):
    for prog in itertools.product(list(itertools.product(range(R), repeat=2)), repeat=L):
        G, g = span_map(prog, R), src(prog, R)
        assert all(G[g[z], z] == 1 and G[:, z].sum() == 1 for z in range(R))
        n += 1
R = 8
for _ in range(20000):
    prog = [(random.randrange(R), random.randrange(R)) for _ in range(32)]
    G, g = span_map(prog, R), src(prog, R)
    assert all(G[g[z], z] == 1 and G[:, z].sum() == 1 for z in range(R))
    a, b = prog[:13], prog[13:]
    assert (span_map(a, R) @ span_map(b, R) == G).all()          # join = product, earlier span left
print(f"1. key-to-key map exact on {n} exhaustive programs (R=3, L<=5) and 20000 random (R=8, L=32); join = product")

# ---- 2
R = 3
X, Y, Z = 0, 1, 2
E = np.eye(R, dtype=np.int64)


def delta_raw(prog):
    M = np.zeros((R, R), dtype=np.int64)
    A = np.eye(R, dtype=np.int64)
    for x, y in prog:
        P = E - np.outer(E[x], E[x])
        M = M @ P + np.outer(E[y], E[x])
        A = A @ P
    return M, A


def hebb(prog):
    M = np.zeros((R, R), dtype=np.int64)
    for x, y in prog:
        M = M + np.outer(E[y], E[x])
    return M


p1, p2 = [(Z, X), (X, Y)], [(X, Y), (Z, X)]
assert src(p1, R) != src(p2, R)
assert (delta_raw(p1)[0] == delta_raw(p2)[0]).all() and (delta_raw(p1)[1] == delta_raw(p2)[1]).all()
assert (hebb(p1) == hebb(p2)).all()
print(f"2. raw-value delta rule and Hebbian: same store for {p1} and {p2}; maps {src(p1, R)} vs {src(p2, R)}")

# 2b. even with write TIMES kept, a memory that erases on overwrite loses the map:
#     `Y takes A, X takes Y, Y takes B` and `Y takes C, X takes Y, Y takes B` leave the same raw-value
#     delta store (X <- Y, Y <- B, written at the same positions) and different maps.
R = 5
E = np.eye(R, dtype=np.int64)
X, Y, A, B, C = range(5)
q1, q2 = [(Y, A), (X, Y), (Y, B)], [(Y, C), (X, Y), (Y, B)]
assert src(q1, R) != src(q2, R) and (delta_raw(q1)[0] == delta_raw(q2)[0]).all() and (delta_raw(q1)[1] == delta_raw(q2)[1]).all()
print(f"2b. erase-on-overwrite: same raw-value delta store for {q1} and {q2}; register X ends on {src(q1, R)[X]} vs {src(q2, R)[X]}")
R = 3
E = np.eye(R, dtype=np.int64)

# ---- 3
k1, v1 = E[0], E[1]


def delta_run(M, writes):
    for k, v in writes:
        M = M + np.outer(v - M @ k, k)
    return M


Z0 = np.zeros((R, R), dtype=np.int64)
u, u2 = [], [(k1, 0 * v1)]
assert (delta_run(Z0, u) == delta_run(Z0, u2)).all()
pre = delta_run(Z0, [(k1, v1)])
assert not (delta_run(pre, u) == delta_run(pre, u2)).all()
print("3. delta-rule store alone: [] and [write(k1, 0)] have equal stores and act differently on the store of [write(k1, v1)]")


# ---- 4
def scan(S, depths, T):
    """G[r] = list of span ids.  Pass t >= 2: G_r <- G_{r-d} + G_r, d = 2^(t-2), for slots with depth >= t."""
    G = [[r] for r in range(S)]
    for t in range(2, T + 1):
        d = 1 << (t - 2)
        if d >= S:
            break
        G = [(G[r - d] + G[r]) if (r >= d and depths[r] >= t) else G[r] for r in range(S)]
    return G


for S in range(1, 65):
    for T in range(1, 9):
        G = scan(S, [T] * S, T)
        for r in range(S):
            w = min(r + 1, 1 << (T - 1))
            assert G[r] == list(range(r - w + 1, r + 1))
print("4a. synchronous scan: G_r = product of the last min(r+1, 2^(T-1)) spans, all S <= 64, T <= 8 (free monoid)")

ex = scan(5, [1, 1, 1, 1, 4], 4)[4]
print(f"4b. per-slot depths [1,1,1,1,4], 4 passes: slot 4 holds spans {ex} (span 1 is skipped; the full prefix is [0..4])")
rng = np.random.default_rng(0)
for mean, mx in ((6, 8), (4, 8)):
    S, trials, holes, short, okc = 9, 20000, 0, 0, 0
    for _ in range(trials):
        dep = np.clip(rng.poisson(mean, size=S), 1, mx).tolist()
        T = dep[-1]
        g = scan(S, dep, T)[-1]
        want = list(range(S - min(S, 1 << (T - 1)), S))
        if g == want:
            okc += 1
        elif g == list(range(g[0], S)):
            short += 1
        else:
            holes += 1
    print(f"4c. iid clamped Poisson({mean}) depths in [1,{mx}], S = 9, last slot against its own depth's window: "
          f"exact {okc / trials:.3f}, shorter suffix {short / trials:.3f}, span skipped in the middle {holes / trials:.3f}")

# ---- 5
cnt = 0
pts = list(range(-3, 4))
for mask in range(1, 1 << len(pts)):
    V = {pts[i] for i in range(len(pts)) if mask >> i & 1}
    for a in [Fraction(p, q) for p in range(-4, 5) for q in (1, 2, 3)]:
        for b in [Fraction(p, q) for p in range(-8, 9) for q in (1, 2)]:
            f = lambda v: a * v + b
            if all(f(v) in V for v in V):
                assert all(f(f(f(v))) == f(v) for v in V)
                cnt += 1
print(f"5. f^3 = f on V for all {cnt} (a, b, V) with f(V) inside V")
g = src([(3, 0), (0, 1), (1, 2), (2, 3)], 4)
g3 = src([(3, 0), (0, 1), (1, 2), (2, 3)] * 3, 4)
print(f"   rotation program: map {g}, three runs {g3}")
