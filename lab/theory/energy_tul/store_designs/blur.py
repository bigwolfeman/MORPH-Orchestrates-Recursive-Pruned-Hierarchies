"""Column C numbers for design 2 (key-to-key delta map), float64 on CPU, numpy only.

Keys: one unit key per item, the SAME vector as write key, source key and question key (the best
case for the design).  Program: n uniform copy clauses `x takes y`, x != y, over the R items.
G = prod_t (I + b (k_y - k_x) k_x^T), earlier clause on the left.  Read of item z: u = G k_z,
decoded as argmax_j k_j . u.  Truth: the source map.  Only WRITTEN items are asked.

Tables:
 A. random unit keys, accuracy and read error against k, R, n (gate 1).
 B. the worst-case bound of the report, 2 n eps (1 + 2 eps)^(n - 1), against what random programs do.
 C. growth: spectral radius of one block product for equiangular keys (all pairwise inner products
    eps), searched over all programs of length <= 4 on 4 items; the read after m repeats.
 D. gate: orthonormal keys, write gate b < 1 on clause tokens and a leak gate eta on the other tokens.
 E. init: norm of G for random a_t, s_t at gate 0.12, N tokens.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 blur.py
"""
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
out = {}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rand_keys(R, k, ortho=False):
    if ortho and R <= k:
        q, _ = np.linalg.qr(rng.standard_normal((k, R)))
        return q.T
    return unit(rng.standard_normal((R, k)))


def run(keys, prog, b=1.0):
    k = keys.shape[1]
    G = np.eye(k)
    for x, y in prog:
        G = G + b * np.outer(G @ (keys[y] - keys[x]), keys[x])      # G <- G (I + b (k_y - k_x) k_x^T)
    return G


def src(prog, R):
    s = list(range(R))
    for x, y in prog:
        s[x] = s[y]
    return s


def trial(R, k, n, ortho=False, b=1.0, reps=200):
    acc, err, tot = 0, [], 0
    for _ in range(reps):
        keys = rand_keys(R, k, ortho)
        prog = [tuple(rng.choice(R, 2, replace=False)) for _ in range(n)]
        G, g = run(keys, prog, b), src(prog, R)
        U = keys @ G.T                                               # row z = G k_z
        dec = (U @ keys.T).argmax(1)
        for z in {x for x, _ in prog}:
            acc += dec[z] == g[z]
            tot += 1
            err.append(np.linalg.norm(U[z] - keys[g[z]]))
    return acc / tot, float(np.median(err)), float(np.quantile(err, 0.95))


print("A. random unit keys, gate 1. cell = accuracy / median read error |G k_z - k_truth|")
out["A"] = {}
for n in (8, 32):
    print(f"   n = {n} clauses")
    print("      k \\ R " + "".join(f"{R:>16d}" for R in (8, 16, 32, 64, 128)))
    for k in (8, 16, 32, 64, 128, 256, 512):
        row = []
        for R in (8, 16, 32, 64, 128):
            a, e, _ = trial(R, k, n, reps=60 if k >= 256 else 120)
            out["A"][f"n{n}_k{k}_R{R}"] = [a, e]
            row.append(f"{a:7.3f} /{e:6.2f} ")
        print(f"      {k:5d} " + "".join(row))
a, e, _ = trial(8, 8, 32, ortho=True)
print(f"   orthonormal keys, R = k = 8, n = 32: accuracy {a:.3f}, median error {e:.1e}")
a, e, _ = trial(64, 64, 32, ortho=True)
print(f"   orthonormal keys, R = k = 64, n = 32: accuracy {a:.3f}, median error {e:.1e}")

print("B. coherence of random unit keys and the worst-case bound 2 n eps (1 + 2 eps)^(n-1), n = 32")
for R, k in ((8, 64), (8, 256), (64, 64), (64, 512)):
    K = rand_keys(R, k)
    eps = np.abs(K @ K.T - np.eye(R)).max()
    print(f"   R = {R:3d}, k = {k:3d}: max |k_i . k_j| = {eps:.3f}, bound = {2 * 32 * eps * (1 + 2 * eps) ** 31:.3g}")
for eps in (0.002, 0.005, 0.01, 0.02):
    print(f"   eps = {eps}: bound = {2 * 32 * eps * (1 + 2 * eps) ** 31:.3f}")

print("C. equiangular keys (every pairwise inner product = eps), 4 items in R^4: largest spectral radius of a block")
out["C"] = {}
R = 4
pairs = [(x, y) for x in range(R) for y in range(R) if x != y]
for eps in (0.0, 0.05, 0.1, 0.2, 0.3):
    # k_i = normalise(e_i + t 1): inner product eps for a t >= 0
    ts = np.linspace(0, 3, 300001)
    ip = (2 * ts + R * ts ** 2) / (1 + 2 * ts + R * ts ** 2)
    t = ts[np.argmin(np.abs(ip - eps))]
    keys = unit(np.eye(R) + t)
    best = (0.0, None)
    for L in range(1, 5):
        for prog in itertools.product(pairs, repeat=L):
            rho = np.abs(np.linalg.eigvals(run(keys, prog))).max()
            if rho > best[0] + 1e-12:
                best = (rho, prog)
    rho, prog = best
    G = run(keys, prog)
    growth = [float(np.linalg.norm(np.linalg.matrix_power(G, m) @ keys[prog[-1][0]])) for m in (1, 8, 32)]
    out["C"][str(eps)] = {"rho": rho, "prog": [list(map(int, c)) for c in prog], "read_norm_after_1_8_32_repeats": growth}
    print(f"   eps = {eps:.2f}: max spectral radius {rho:.4f} at program {prog}; |G^m k| at m = 1, 8, 32: "
          + ", ".join(f"{g:.3g}" for g in growth))

print("D. orthonormal keys (R = 8, k = 64), n = 32 clauses, write gate b, leak gate eta on 3 other tokens per clause")
for b, eta in ((1.0, 0.0), (0.99, 0.0), (0.95, 0.0), (0.9, 0.0), (1.0, 0.002), (1.0, 0.01), (1.0, 0.05), (0.95, 0.01)):
    acc, mass, tot = 0, [], 0
    for _ in range(100):
        R, k = 8, 64
        keys = rand_keys(R, k, True)
        prog = [tuple(rng.choice(R, 2, replace=False)) for _ in range(32)]
        G = np.eye(k)
        for x, y in prog:
            G = G + b * np.outer(G @ (keys[y] - keys[x]), keys[x])
            for _ in range(3):                                      # other tokens: keys of random items, gate eta
                xo, yo = rng.choice(R, 2, replace=False)
                G = G + eta * np.outer(G @ (keys[yo] - keys[xo]), keys[xo])
        g = src(prog, R)
        U = keys @ G.T
        P = U @ keys.T
        for z in {x for x, _ in prog}:
            acc += P[z].argmax() == g[z]
            tot += 1
            mass.append(P[z, g[z]])
    print(f"   b = {b:<5} eta = {eta:<6}: accuracy {acc / tot:.3f}, mean weight on the true key {np.mean(mass):.3f}")

print("E. start of training: random unit a_t, s_t in R^64, gate 0.12: G over N tokens")
for N in (64, 256, 1024, 2048):
    nf, top, off = [], [], []
    for _ in range(5):
        G = np.eye(64)
        for _ in range(N):
            a, s = unit(rng.standard_normal(64)), unit(rng.standard_normal(64))
            G = G + 0.12 * np.outer(G @ (s - a), a)
        sv = np.linalg.svd(G, compute_uv=False)
        nf.append(np.linalg.norm(G) / 8)
        top.append(sv[0])
        off.append(np.linalg.norm(G - np.eye(64)) / 8)
    print(f"   N = {N:5d}: |G|_F / |I|_F = {np.mean(nf):.3f}, top singular value {np.mean(top):.2f}, |G - I|_F / |I|_F = {np.mean(off):.3f}")
json.dump(out, open(os.path.join(HERE, "blur.json"), "w"), indent=1)
