"""Measure higher observed-bit corruption across fixed orders. Run only on z0.

Keep timings distinct from acceptance: the truth may be outside the searched
basis patterns, or inside them but outranked by other codewords.
"""

import json
import platform
import statistics
import sys
import time

import numpy as np

from dmrs.regret import decode, gb_of, locate
from dmrs.reference.regret import decode_np
from quick import make_view


def main():
    print(json.dumps({"host": platform.node(), "python": platform.python_version(),
                      "numpy": np.__version__, "top_k": 5, "threads": 1,
                      "rounds": 5, "orders": [1, 2, 3],
                      "note": "26x26 order 3 omitted; not a recovery-rate study"}), flush=True)
    print("| Size | Top hidden | Wrong visible bits | Truth basis flips | Order 1 ms / rank | Order 2 ms / rank | Order 3 ms / rank |", flush=True)
    print("| --- | ---: | ---: | ---: | --- | --- | --- |", flush=True)
    for size in (10, 12, 16, 26):
        for cover, wrong in ((0.3, 4), (0.3, 8), (0.5, 4), (0.5, 8)):
            sp, y = make_view(size, cover, wrong)
            truth = tuple(sp.codewords("9006"))
            flips = locate(sp, y, truth, cap=1)[0]
            flips_label = str(flips) if flips >= 0 else ">4"
            cells = []
            for order in (1, 2, 3):
                if size == 26 and order == 3:
                    cells.append("not run")
                    continue
                result, examined = decode(sp, y, max_order=order, margin=None, limit=5, threads=1)
                durations = []
                for _ in range(5):
                    start = time.perf_counter()
                    result, examined = decode(sp, y, max_order=order, margin=None, limit=5, threads=1)
                    durations.append(1000 * (time.perf_counter() - start))
                words = [cw for _, cw in result]
                rank = str(words.index(truth) + 1) if truth in words else "absent"
                cells.append(f"{statistics.median(durations):.3f} / {rank}")
                print(json.dumps({"size": size, "cover": cover, "wrong": wrong,
                                  "order": order, "patterns_examined": examined,
                                  "truth_rank": rank}), file=sys.stderr, flush=True)
                # Bounded cross-check, outside the timed region.
                if size <= 12 and order <= 2:
                    reference = decode_np(y, gb_of(sp), order=order, top_k=5)
                    assert words == [cw for _, cw in reference]
                    np.testing.assert_allclose([r for r, _ in result],
                                               [r for r, _ in reference], atol=1e-9)
            print(f"| {size}×{size} | {cover:.0%} | {wrong} | {flips_label} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
