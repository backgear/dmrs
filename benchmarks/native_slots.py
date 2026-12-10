"""Time the Rust decoder (orders 2-4) so builds can be compared; used to check that widening the
pattern record from 4 to 6 slots costs nothing at orders <= 4. Run on z0, once per build:

    python benchmarks/native_slots.py [--views 200] > logs/native_slots_<tag>.md
"""
import argparse
import time

import numpy as np

from dmrs import spec
from dmrs.regret import decode, gb_of

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=200)
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
SP = spec(10)
n = gb_of(SP).shape[1]
rows = []
for order in (2, 3, 4):
    ts, ex, best = [], 0, []
    for rep in range(a.reps):
        t = 0.0
        for s in range(a.views):
            rng = np.random.default_rng(s)
            y = -rng.normal(0, 3, n)  # fixed noisy views, the same for every build
            t0 = time.perf_counter()
            c, e = decode(SP, y, order, None, 20, 1)
            t += time.perf_counter() - t0
            if rep == 0:
                ex += e
                best.append(round(c[0].regret, 6))
        ts.append(t / a.views * 1e3)
    print(f"order {order}: {min(ts):.3f} ms/view (best of {a.reps}), {ex / a.views:.0f} patterns/view, "
          f"digest {hash(tuple(best)) & 0xffffffff:08x}")
