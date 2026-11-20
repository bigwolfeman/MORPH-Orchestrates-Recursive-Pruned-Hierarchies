"""Written-register split of the anchors (R = 8).  Same model as anchors.py.

A register is WRITTEN if it is the target of at least one statement of the block (`x = x` counts).
Queries on written registers only: the no-thought line is exactly 1/R (the first write, read
backward, resamples the source uniformly).  This script checks that by enumeration and gives the
value-thought and prefix-only lines for the same query rule, plus prefix lengths 8, 16, 24.
Run: nice -n 19 env OMP_NUM_THREADS=1 python3 written_only.py
"""
import json
import os

import numpy as np

import anchors as A

R = 8
HERE = os.path.dirname(os.path.abspath(__file__))


def T(p, x, y):
    if x == y:
        return p.copy()
    new = np.zeros_like(p)
    q = p.sum(axis=x)
    nv = np.moveaxis(new, (x, y), (0, 1))
    qv = np.moveaxis(q, y if y < x else y - 1, 0)
    for v in range(R):
        nv[v, v] += qv[v]
    return new


def term0(p, lam_cls, k):
    """sum_t max_j p(t, g(0) = j) for the class assignment lam_cls (register -> class)."""
    M = np.zeros((k, R))
    for r, ci in enumerate(lam_cls):
        M[ci, r] = 1.0
    t = p
    for ax in range(1, R):
        t = np.moveaxis(np.tensordot(M, t, axes=(1, ax)), 0, ax)
    t = t.reshape(R, -1)
    return sum(t[[j for j in range(R) if lam_cls[j] == ci]].max(axis=0).sum() for ci in range(k))


def assignments(lam):
    """For each class size c: (weight = share of registers in classes of size c, assignment with
    register 0 in a class of size c)."""
    out = []
    for c in sorted(set(lam)):
        order = [lam.index(c)] + [i for i in range(len(lam)) if i != lam.index(c)]
        cls = []
        for new_id, i in enumerate(order):
            cls += [new_id] * lam[i]
        out.append((c * lam.count(c) / R, cls))
    return out


def main():
    pU = np.zeros((R,) * R)
    pU[tuple(range(R))] = 1.0
    pT = np.zeros_like(pU)
    res = {}
    types = list(A.partitions(R))
    for L in range(1, 33):
        nU = np.zeros_like(pU)
        nT = np.zeros_like(pU)
        for x in range(R):
            for y in range(R):
                if x == 0:
                    nT += T(pU, x, y) + T(pT, x, y)
                else:
                    nU += T(pU, x, y)
                    nT += T(pT, x, y)
        pU, pT = nU / R**2, nT / R**2
        if L not in (8, 16, 32):
            continue
        w = float(pT.sum())
        marg = [float(np.moveaxis(pT, 0, 0).sum(axis=tuple(range(1, R)))[j]) / w for j in range(R)]
        blk = {"P_written": w, "source_marginal_given_written": marg, "no_thought_written": max(marg)}
        both = pU + pT
        per_type_w, per_type_all = {}, {}
        for lam in types:
            sw = sa = 0.0
            for wt, cls in assignments(lam):
                sw += wt * term0(pT, cls, len(lam)) / w
                sa += wt * term0(both, cls, len(lam))
            per_type_w[lam], per_type_all[lam] = sw, sa
        blk["value_written_by_type"] = {str(l): v for l, v in per_type_w.items()}
        blk["value_all_by_type_check"] = {str(l): v for l, v in per_type_all.items()}
        blk["prefix_only_written_by_prefix_len"] = {}
        blk["prefix_only_all_by_prefix_len"] = {}
        for LB in (8, 16, 24, 32):
            md = A.moran(R, LB)
            blk["prefix_only_written_by_prefix_len"][LB] = float(sum(float(p) * per_type_w[l] for l, p in md.items()))
            blk["prefix_only_all_by_prefix_len"][LB] = float(sum(float(p) * per_type_all[l] for l, p in md.items()))
        res[L] = blk
        print(L, json.dumps({k: v for k, v in blk.items() if "by_type" not in k}), flush=True)
        for key in ("(8,)", "(4, 4)", "(2, 2, 2, 2)", "(1, 1, 1, 1, 1, 1, 1, 1)"):
            print("  ", key, "written", round(blk["value_written_by_type"][key], 4), "all", round(blk["value_all_by_type_check"][key], 4))
    json.dump(res, open(os.path.join(HERE, "written_only.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
