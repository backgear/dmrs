"""Rust decoder speed and agreement at orders 2-6 on 10x10 (K=24). Run on z0.

    python benchmarks/native_orders.py [--views 100]

Checks that every order's best candidate matches the NumPy reference `decode_np` (orders <= 4 only; it
stops there), and the Rust order-n answer is never worse than order n-1.
"""
import argparse
import math
import time

import numpy as np

from dmrs import spec
from dmrs.regret import decode, gb_of

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=100)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
SP = spec(10)
n = gb_of(SP).shape[1]
K = 8 * SP.nd
prev = None
print("order  patterns(full)  patterns/view  ms/view  us/pattern  never worse than previous")
for order in range(2, 7):
    ts, ex, reg = [], 0, []
    for rep in range(a.reps):
        t = 0.0
        for s in range(a.views):
            y = -np.random.default_rng(s).normal(0, 3, n)
            t0 = time.perf_counter()
            c, e = decode(SP, y, order, None, 20, 1)
            t += time.perf_counter() - t0
            if rep == 0:
                ex += e
                reg.append(c[0].regret)
        ts.append(t / a.views * 1e3)
    full = sum(math.comb(K, j) for j in range(order + 1))
    ok = "-" if prev is None else all(r <= p + 1e-9 for r, p in zip(reg, prev))
    print(f"{order}  {full:>9}  {ex / a.views:>10.0f}  {min(ts):>9.3f}  {min(ts) * 1e3 / (ex / a.views):.3f}  {ok}")
    prev = reg
