"""Column C, adversarial: can a product of key-to-key delta writes GROW when keys overlap?

One write is C = I + (k_y - k_x) k_x^T with unit keys.  With orthonormal keys every product is a
0/1 pointer matrix (spectral radius 1, entries bounded).  Here keys are random unit vectors (any
sign of overlap).  Search random short programs for a block G whose spectral radius is above 1;
such a block, repeated m times, multiplies a read by rho^m.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 growth_search.py
"""
import numpy as np

rng = np.random.default_rng(1)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def block(keys, prog):
    G = np.eye(keys.shape[1])
    for x, y in prog:
        G = G + np.outer(G @ (keys[y] - keys[x]), keys[x])
    return G


for R, k in ((3, 3), (4, 4), (4, 3), (6, 4), (8, 8), (16, 8), (8, 64), (64, 64)):
    best = (0.0, None, None)
    for _ in range(40000):
        keys = unit(rng.standard_normal((R, k)))
        L = int(rng.integers(2, 9))
        prog = [tuple(int(v) for v in rng.choice(R, 2, replace=False)) for _ in range(L)]
        rho = float(np.abs(np.linalg.eigvals(block(keys, prog))).max())
        if rho > best[0]:
            best = (rho, prog, keys)
    rho, prog, keys = best
    G = block(keys, prog)
    z = prog[-1][0]
    gram = keys @ keys.T
    print(f"R = {R:2d}, k = {k}: largest spectral radius {rho:.4f}, program {prog}")
    print(f"     max overlap of these keys {np.abs(gram - np.eye(R)).max():.3f}; "
          f"|G^m k_z| at m = 1, 4, 16: " + ", ".join(f"{np.linalg.norm(np.linalg.matrix_power(G, m) @ keys[z]):.3g}" for m in (1, 4, 16)))
    if rho > 1 + 1e-9 and R <= 4:
        np.set_printoptions(precision=4, suppress=True)
        print("     keys:\n", keys)

# a small exact-looking witness: three unit keys in the plane
print("growth against overlap: 3 keys in R^3, overlaps drawn at scale eps, best of 20000 programs")
for eps in (0.05, 0.1, 0.2, 0.3):
    best = 0.0
    for _ in range(20000):
        keys = unit(np.eye(3) + eps * rng.standard_normal((3, 3)))
        L = int(rng.integers(2, 9))
        prog = [tuple(int(v) for v in rng.choice(3, 2, replace=False)) for _ in range(L)]
        best = max(best, float(np.abs(np.linalg.eigvals(block(keys, prog))).max()))
    print(f"   eps = {eps}: largest spectral radius {best:.4f}")

# equiangular keys with NEGATIVE overlap -c (Gram matrix (1 + c) I - c 11^T), exhaustive short programs
import itertools
print("equiangular keys, every pairwise inner product = -c: exhaustive programs of length <= 6 (R = 3) or <= 5 (R = 4)")
for R, Lmax in ((3, 6), (4, 5)):
    pairs = [(x, y) for x in range(R) for y in range(R) if x != y]
    for c in (0.05, 0.1, 0.2, 0.3):
        gram = (1 + c) * np.eye(R) - c * np.ones((R, R))
        keys = np.linalg.cholesky(gram)                      # rows are unit keys with the wanted overlaps
        best = (0.0, None)
        for L in range(1, Lmax + 1):
            for prog in itertools.product(pairs, repeat=L):
                rho = float(np.abs(np.linalg.eigvals(block(keys, prog))).max())
                if rho > best[0] + 1e-9:
                    best = (rho, prog)
        rho, prog = best
        G = block(keys, prog)
        z = prog[-1][0]
        print(f"   R = {R}, c = {c}: largest spectral radius {rho:.4f}, program {prog}; |G^m k_z| at m = 1, 8, 32: "
              + ", ".join(f"{np.linalg.norm(np.linalg.matrix_power(G, m) @ keys[z]):.3g}" for m in (1, 8, 32)))
