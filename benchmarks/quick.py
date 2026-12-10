"""Print a small reproducible decoding table. Run on z0, not the workstation."""

import json
import platform
import statistics
import time

import numpy as np

from dmrs import spec
from dmrs.regret import decode, gb_of, llr_of
from dmrs.reference.regret import decode_np


def make_view(size, cover, wrong):
    """Use the same seeded observed-bit errors for every backend and order."""
    sp = spec(size)
    view = np.where(sp.symbol("9006"), -2.5, 3.42)
    view[:round(cover * size)] = 0
    y = llr_of(sp, view)
    rng = np.random.default_rng(1000 * size + wrong)
    wrong_ids = rng.choice(np.flatnonzero(y), wrong, replace=False)
    y[wrong_ids] *= -1
    return sp, y


def main():
    print(json.dumps({"host": platform.node(), "cpu": platform.processor(),
                      "python": platform.python_version(), "numpy": np.__version__,
                      "order": 1, "top_k": 5, "threads": 1, "rounds": 5}), flush=True)
    print("| Size | Top hidden | Wrong visible bits | NumPy ms | Rust ms | Truth in top 5 |", flush=True)
    print("| --- | ---: | ---: | ---: | ---: | --- |", flush=True)
    for size in (10, 12, 16, 26):
        sp = spec(size)
        for cover, wrong in ((0.0, 0), (0.3, 1), (0.5, 2)):
            # Demo weights; synthetic module views, not photographs.
            sp, y = make_view(size, cover, wrong)
            gb = gb_of(sp)
            calls = [lambda: decode_np(y, gb, order=1, top_k=5),
                     lambda: decode(sp, y, max_order=1, margin=None, limit=5, threads=1)[0]]
            times, answers = [], []
            for call in calls:
                result = call()  # warm up
                durations = []
                for _ in range(5):
                    start = time.perf_counter()
                    result = call()
                    durations.append(1000 * (time.perf_counter() - start))
                times.append(statistics.median(durations))
                answers.append(tuple(sp.codewords("9006")) in [cw for _, cw in result])
            assert answers[0] == answers[1]
            print(f"| {size}×{size} | {cover:.0%} | {wrong} | {times[0]:.3f} | {times[1]:.3f} | {'yes' if answers[0] else 'no'} |", flush=True)


if __name__ == "__main__":
    main()
