"""Column B, the counting bound: how many source maps can n copy clauses on R registers make.

Model (same as ../anchors/anchors.py): a clause `x takes y` is tau = (x -> y, identity elsewhere).
The source map of a program is g = tau_1 o ... o tau_n, and register x ends on the start value of
g(x).  Appending a clause (x, y) at the END gives g' with g'(x) = g(y), the rest unchanged.
A store that answers every late-call question must tell every pair of different maps apart, so it
needs at least log2(#maps) bits.  Exact breadth-first count, no sampling.

Run: flock /home/wolfe/morph-scratch/cpu.lock nice -n 19 taskset -c 15 env OMP_NUM_THREADS=1 python3 late_call_counts.py
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def count(R):
    bits = max(1, (R - 1).bit_length())
    mask = (1 << bits) - 1
    ident = sum(i << (bits * i) for i in range(R))
    seen = np.zeros(1 << (bits * R), dtype=bool)
    seen[ident] = True
    front = np.array([ident], dtype=np.int64)
    out = [1]
    while front.size:
        new = np.zeros_like(seen)
        for x in range(R):
            for y in range(R):
                if x == y:
                    continue
                dy = (front >> (bits * y)) & mask
                new[(front & ~(mask << (bits * x))) | (dy << (bits * x))] = True
        new &= ~seen
        seen |= new
        front = np.flatnonzero(new).astype(np.int64)
        if front.size:
            out.append(int(seen.sum()))
    return out


res = {}
for R in (3, 4, 8):
    c = count(R)
    closed = R ** R - math.factorial(R) + 1          # Howie: every non-permutation, plus the identity
    assert c[-1] == closed, (R, c[-1], closed)
    res[R] = {"maps_with_at_most_n_clauses": c, "all_maps": closed,
              "bits": [round(math.log2(v), 3) for v in c], "pointer_table_bits": R * math.ceil(math.log2(R))}
    print(f"R={R}: closed form R^R - R! + 1 = {closed}, reached at n = {len(c) - 1}")
    for n, v in enumerate(c):
        print(f"   n <= {n:2d}: {v:9d} maps, {math.log2(v):6.3f} bits")
json.dump(res, open(os.path.join(HERE, "late_call_counts.json"), "w"), indent=1)
