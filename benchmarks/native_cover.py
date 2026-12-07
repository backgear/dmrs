"""Success and list size at margin 10 nats for every number of hidden rows, by code. Run on z0.

    python benchmarks/native_cover.py [--views 100] [--wrong 2]

One line per (code, hidden rows): mean ms, mean list size, views where the truth is best, views where the truth
is in the list, views where one codeword came back and it is the truth, views where the list hit the cap.
"""
import argparse
import time

import numpy as np

from dmrs import _native as rs
from dmrs.regret import bits_of, gb_of, llr_of
from dmrs import _experimental_high_order as h

from digits_order import SP, grid, known

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=100)
ap.add_argument("--wrong", type=int, default=2)
ap.add_argument("--cap", type=int, default=1000)
a = ap.parse_args()
G = gb_of(SP)
print(f"# margin 10 nats, order 6, {a.wrong} wrong visible modules, {a.views} views, cap {a.cap}")
print("code, hidden rows | mean ms | mean list | truth best | truth in list | one=truth | capped")
for kind in ("plain", "pairs", "digits"):
    for rows in range(10):
        ts, ns, best, inl, one, cap = [], [], 0, 0, 0, 0
        for s in range(a.views):
            rng = np.random.default_rng(s)
            data = (rng.integers(49, 59, SP.nd) if kind == "digits" else rng.integers(130, 230, SP.nd)).tolist()
            cw = data + SP.parity(data)
            v = np.where(grid(cw), -2.5, 3.42)
            v[:rows] = 0
            y = llr_of(SP, v)
            vis = np.flatnonzero(y)
            if a.wrong and len(vis) >= a.wrong:
                y[rng.choice(vis, a.wrong, replace=False)] *= -1
            truth = bits_of(cw)
            Gm, w = G, np.zeros(G.shape[1], np.uint8)
            if kind != "plain":
                Gm, y, _, w = h.shorten(G, y, known(kind))
                Gm = np.ascontiguousarray(Gm)
            t = truth ^ w
            t0 = time.perf_counter()
            r = rs.regret_decode(np.ascontiguousarray(y), Gm, 6, a.cap, 1, 20.0, None)
            ts.append((time.perf_counter() - t0) * 1e3)
            words = [np.unpackbits(c) for c in r[1]]
            hit = [np.array_equal(x, t) for x in words]
            ns.append(len(words)); inl += any(hit); best += bool(hit and hit[0])
            one += len(words) == 1 and hit[0]; cap += bool(r[5])
        print(f"{kind}, {rows} | {np.mean(ts):.1f} | {np.mean(ns):.1f} | {best} | {inl} | {one} | {cap}", flush=True)
