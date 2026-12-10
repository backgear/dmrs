"""Rust order 4, 5 and 6 on the plain (K=24), digits (K'=12) and pairs (K'=21) codes, and the slowest
views we can build. Run on z0.

    python benchmarks/native_worst.py [--views 100]

Each family is run for `views` views; the table shows mean and slowest ms, and patterns scored, for
order 4, 5 and 6. The cost of an order is at most C(K', <= order) patterns, so the worst case is a view
where the cost bound prunes nothing: families 'zeros' (every module unseen) and 'equal' (every |y|
the same, so every pattern of n flips costs n) are built for that.
"""
import argparse
import math
import time

import numpy as np

from dmrs import _experimental_high_order as h
from dmrs import rust as rs
from dmrs.regret import bits_of, gb_of, llr_of

from digits_order import SP, grid, known

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=100)
a = ap.parse_args()
G = gb_of(SP)
n = G.shape[1]


def view(kind, fam, s):
    rng = np.random.default_rng(s)
    data = (rng.integers(49, 59, SP.nd) if kind == "digits" else rng.integers(130, 230, SP.nd)).tolist()
    cw = data + SP.parity(data)
    if fam == "zeros":
        return np.zeros(n)
    if fam == "equal":
        return np.where(rng.random(n) < 0.5, -1.0, 1.0)
    if fam == "noise":
        return -rng.normal(0, 3, n)  # negated to keep the published views
    if fam == "clean":
        return llr_of(SP, np.where(grid(cw), 2.5, -3.42))
    cover = float(fam.split()[1])
    v = np.where(grid(cw), 2.5, -3.42)
    v[:round(cover * 10)] = 0
    y = llr_of(SP, v)
    y[rng.choice(np.flatnonzero(y), 4, replace=False)] *= -1  # 4 wrong modules
    return y


def run(Gm, y, order):
    t = time.perf_counter()
    ex = rs.regret_decode(np.ascontiguousarray(y), Gm, order, 20, 1, None, None)[2]
    return (time.perf_counter() - t) * 1e3, ex


fams = ["clean", "cover 0.3", "cover 0.5", "cover 0.7", "noise", "equal", "zeros"]
print(f"{'code':7}{'family':11}" + "".join(f"  o{o}: mean / max ms   patterns (of full)" for o in (4, 5, 6)))
slow = (0, None)
for kind in ("plain", "digits", "pairs"):
    for fam in fams:
        cells = []
        for o in (4, 5, 6):
            ts, exs = [], []
            for s in range(a.views):
                y = view("digits" if kind == "plain" else kind, fam, s)
                Gm = G
                if kind != "plain":
                    Gm, y, _, _ = h.shorten(G, y, known(kind))
                    Gm = np.ascontiguousarray(Gm)
                t, ex = run(Gm, y, o)
                ts.append(t)
                exs.append(ex)
                if t > slow[0]:
                    slow = (t, (kind, fam, o, s))
            K = Gm.shape[0]
            full = sum(math.comb(K, j) for j in range(o + 1))
            cells.append(f"  {np.mean(ts):6.1f} / {max(ts):6.1f}   {np.mean(exs):8.0f} ({full})")
        print(f"{kind:7}{fam:11}" + "".join(cells), flush=True)
print("slowest single run: %.1f ms %s" % slow)
