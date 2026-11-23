"""The growth witness for design 2, checked on its own (float64).

Three unit keys in R^3 with every pairwise inner product -c.  Block P = `0 takes 1, 1 takes 2,
2 takes 0`.  G_P = C_1 C_2 C_3.  Reported: the spectral radius of G_P, the read of key 0 after m
repeats of P against the true key, and whether argmax decoding is still right.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 growth_witness.py
"""
import numpy as np

P = [(0, 1), (1, 2), (2, 0)]
for c in (0.0, 0.02, 0.05, 0.1, 0.2):
    keys = np.linalg.cholesky((1 + c) * np.eye(3) - c * np.ones((3, 3)))
    assert np.allclose(keys @ keys.T, (1 + c) * np.eye(3) - c)
    G = np.eye(3)
    for x, y in P:
        G = G @ (np.eye(3) + np.outer(keys[y] - keys[x], keys[x]))
    ev = np.linalg.eigvals(G)
    line = f"c = {c:4.2f}: eigenvalues of one block {np.round(ev, 4)}, spectral radius {np.abs(ev).max():.4f};"
    for m in (1, 4, 10, 32):
        s = [0, 1, 2]
        for _ in range(m):
            for x, y in P:
                s[x] = s[y]
        Gm = np.linalg.matrix_power(G, m)
        ok = all(int((keys @ (Gm @ keys[z])).argmax()) == s[z] for z in range(3))
        line += f" m={m}: |G k_0 - k_true| = {np.linalg.norm(Gm @ keys[0] - keys[s[0]]):.3g} ({'ok' if ok else 'WRONG'});"
    print(line)

# The same block as a BYSTANDER.  Five unit keys with pairwise inner product -c.  An earlier document
# runs P on items 0, 1, 2 for m repeats.  Then this document says `3 takes 4`.  The question asks
# item 3 (truth: item 4) and item 4 (never written, truth: itself).  The earlier block is on the LEFT.
print("bystander: five keys, pairwise inner product -c; m repeats of P on items 0 1 2, then `3 takes 4`")
for c in (0.02, 0.05, 0.1, 0.2):
    R = 5
    keys = np.linalg.cholesky((1 + c) * np.eye(R) - c * np.ones((R, R)))
    GP = np.eye(R)
    for x, y in P:
        GP = GP @ (np.eye(R) + np.outer(keys[y] - keys[x], keys[x]))
    C34 = np.eye(R) + np.outer(keys[4] - keys[3], keys[3])
    line = f"c = {c:4.2f}:"
    for m in (1, 4, 10, 32):
        G = np.linalg.matrix_power(GP, m) @ C34
        u3, u4 = G @ keys[3], G @ keys[4]
        d3, d4 = int((keys @ u3).argmax()), int((keys @ u4).argmax())
        cos = float(u3 @ keys[4] / np.linalg.norm(u3))
        line += f" m={m}: read 3 -> item {d3}, read 4 -> item {d4}, cosine to the true key {cos:.2f} ({'ok' if (d3, d4) == (4, 4) else 'WRONG'});"
    print(line)
