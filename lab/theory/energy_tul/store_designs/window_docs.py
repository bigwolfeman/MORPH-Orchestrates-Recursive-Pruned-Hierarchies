"""Column C, the row-packing case of the planned run: several documents in one product.

D documents, each with its own 8 items (fresh names) and its own program of n clauses.  All D
programs are in one product, earlier document on the left.  Keys are random unit vectors (not
learned) or orthonormal.  The question asks the written items of the LAST document only; decoding
is argmax over ALL keys.  float64.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 window_docs.py
"""
import numpy as np

rng = np.random.default_rng(0)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


print("cell = accuracy on the last document. columns: documents in the product")
for n in (8, 32):
    print(f"n = {n} clauses per document")
    print("      k   " + "".join(f"D = {D:<6d}" for D in (1, 2, 4, 6)))
    for k in (64, 128, 256):
        row = []
        for D in (1, 2, 4, 6):
            R = 8 * D
            acc = tot = 0
            for _ in range(60):
                keys = unit(rng.standard_normal((R, k)))
                G = np.eye(k)
                for d in range(D):
                    s = list(range(8))
                    prog = [tuple(rng.choice(8, 2, replace=False)) for _ in range(n)]
                    for x, y in prog:
                        s[x] = s[y]
                        G = G + np.outer(G @ (keys[8 * d + y] - keys[8 * d + x]), keys[8 * d + x])
                dec = ((keys @ G.T) @ keys.T).argmax(1)
                for z in {x for x, _ in prog}:
                    acc += dec[8 * (D - 1) + z] == 8 * (D - 1) + s[z]
                    tot += 1
            row.append(f"{acc / tot:<10.3f}")
        print(f"   {k:5d}  " + "".join(row))
