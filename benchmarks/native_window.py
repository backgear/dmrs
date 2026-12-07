"""`decode` with a margin: every codeword within M nats of the best (at most `cap`), by code and view. Run on z0.

    python benchmarks/native_window.py [--views 100] [--cap 1000]

Per code (plain K=24, pairs K'=21, digits K'=12) and view kind: mean and slowest ms, how many codewords come
back (mean and max), how often `cap` cut the list, how often the truth is in the list and how often it is the
best of it, and "clear winner": views where exactly one codeword came back, and how many of those are the truth.
The margin is in nats; the native window is regret units, twice that. Order 6.
"""
import argparse
import time

import numpy as np

from dmrs import _experimental_high_order as h
from dmrs import _native as rs
from dmrs.regret import bits_of, gb_of, llr_of

from digits_order import SP, grid, known

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=100)
ap.add_argument("--cap", type=int, default=1000)
a = ap.parse_args()
G = gb_of(SP)
CASES = [(0, 0), (0, 4), (0.3, 4), (0.5, 2), (0.7, 2)]
MARGINS = [2, 5, 10, 14]


def views(kind, cover, wrong):
    for s in range(a.views):
        rng = np.random.default_rng(s)
        k = "pairs" if kind == "pairs" else "digits"
        data = (rng.integers(49, 59, SP.nd) if k == "digits" else rng.integers(130, 230, SP.nd)).tolist()
        cw = data + SP.parity(data)
        v = np.where(grid(cw), -2.5, 3.42)
        v[:round(cover * 10)] = 0
        y = llr_of(SP, v)
        if wrong:
            y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
        truth = bits_of(cw)
        Gm, w = G, np.zeros(G.shape[1], np.uint8)
        if kind != "plain":
            Gm, y, _, w = h.shorten(G, y, known(kind))
            Gm = np.ascontiguousarray(Gm)
        yield Gm, np.ascontiguousarray(y), truth ^ w


for kind in ("plain", "pairs", "digits"):
    for cover, wrong in CASES:
        vs = list(views(kind, cover, wrong))
        print(f"\n{kind}, cover {cover}, {wrong} wrong ({len(vs)} views)")
        print("margin  mean/max ms   returned mean/max  capped  truth in list  truth best  one returned: truth")
        for nats in MARGINS:
            ts, ns, cap, ins, best, one, one_ok = [], [], 0, 0, 0, 0, 0
            for Gm, y, t in vs:
                t0 = time.perf_counter()
                r = rs.regret_decode(y, Gm, 6, a.cap, 1, 2.0 * nats, None)
                ts.append((time.perf_counter() - t0) * 1e3)
                words = [np.unpackbits(c) for c in r[1]]
                ns.append(len(words))
                cap += bool(r[5])
                hit = [bool((x == t).all()) for x in words]
                ins += any(hit)
                best += hit[0]
                if len(words) == 1:
                    one += 1
                    one_ok += hit[0]
            print(f"{nats:>4} nat {np.mean(ts):6.1f}/{max(ts):<6.1f} {np.mean(ns):8.1f}/{max(ns):<6} {cap:>6}"
                  f"  {ins:>8}/{len(vs)}  {best:>6}/{len(vs)}  {one:>5}: {one_ok}", flush=True)
