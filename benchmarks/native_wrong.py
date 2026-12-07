"""`decode` time by number of wrong visible modules (0-6), no cover, real LLRs (+3.42 white, -2.5 black), at
margins 2, 5 and 10 nats and order 6, for the plain, digits and pairs codes. Also the loss of the best codeword
(nats): the margin is measured from it, so it sets how far the search must go. Run on z0.

    python benchmarks/native_wrong.py [--views 100]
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
a = ap.parse_args()
G = gb_of(SP)
print("code    wrong  best loss nats   ms at margin 2 / 5 / 10    patterns at 10   truth first (margin 10)")
for kind in ("plain", "pairs", "digits"):
    for wrong in range(7):
        t = {2: [], 5: [], 10: []}
        ex, loss, first = [], [], 0
        for s in range(a.views):
            rng = np.random.default_rng(s)
            k = "pairs" if kind == "pairs" else "digits"
            data = (rng.integers(49, 59, SP.nd) if k == "digits" else rng.integers(130, 230, SP.nd)).tolist()
            cw = data + SP.parity(data)
            y = llr_of(SP, np.where(grid(cw), -2.5, 3.42))
            if wrong:
                y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
            Gm, w = G, np.zeros(G.shape[1], np.uint8)
            if kind != "plain":
                Gm, y, _, w = h.shorten(G, y, known(kind))
                Gm = np.ascontiguousarray(Gm)
            y = np.ascontiguousarray(y)
            for m in t:
                t0 = time.perf_counter()
                r = rs.regret_decode(y, Gm, 6, 1000, 1, 2.0 * m, None)
                t[m].append((time.perf_counter() - t0) * 1e3)
            ex.append(r[2])
            loss.append(r[0][0] / 2)
            first += bool((np.unpackbits(r[1][0]) ^ w == bits_of(cw)).all())
        print(f"{kind:7}{wrong:4}   {np.mean(loss):8.1f}    " + " / ".join(f"{np.mean(t[m]):6.1f}" for m in t)
              + f"   {np.mean(ex):10.0f}   {first}/{a.views}", flush=True)
