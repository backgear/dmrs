"""What a declared bound buys: `final` with and without `max_final_boost`, and decode time against known bits.

    uv run python benchmarks/boost_bounds.py [--seeds 3] [--rounds 5] > /tmp/boost-bounds.md

Synthetic 10x10 views of "ABC": +3.42 white / -2.5 black, the top rows hidden (zero), one visible module
flipped ("Corrupted" in docs/boosts.md is (rows * 10 + 1) / 100). No image preparation; times are `regret.decode` alone, one thread, order 6, 10-nat margin, limit
1000. Every setting runs on the same view; odd seeds run them in reverse order.

`final` prefers one to three uppercase letters by 8 nats. Without `max_final_boost` the decoder must apply it
to every pattern the order allows (190,051), in Python; with it, to a pool that grows only until the answer is
proved. A bound above what `final` returns is still correct, but the window widens by twice the bound, so
the pool grows further first; bounds of 32 and 128 measure that. "Same lists" checks that every setting
returns identical codewords in the same order.

Known bits are the true values of the first k data bits, three per byte from the most significant, as the
uppercase-letter rule in docs/boosts.md fixes them (k = 9 is that rule). "Truth first" is decode success,
reported apart from time. "Capped" counts views where more answers fit the margin than `limit` kept.
"""

import argparse
import re
import statistics as st
import time

import numpy as np

from dmrs import spec
from dmrs.regret import decode, llr_of

SP = spec(10)
TEXT = "ABC"
TRUTH = tuple(SP.codewords(TEXT))
LETTERS = re.compile(r"[A-Z]{1,3}").fullmatch


def final(text):
    return 8.0 if LETTERS(text) else 0.0


def scene(rows, seed):
    view = np.where(SP.symbol(TEXT), -2.5, 3.42)
    view[:rows] = 0
    y = llr_of(SP, view)
    rng = np.random.default_rng(seed)
    y[rng.choice(np.flatnonzero(y), 1, replace=False)] *= -1
    return y


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t) * 1e3, out


FMAX = (128.0, 32.0, 8.0)  # declared bounds, loosest first; `final` never returns more than 8


def bound(seeds, rounds):
    print(f"\n### `final` with and without `max_final_boost` (ms; without: one run, bounds: median of {rounds})\n")
    print("| Hidden rows | Seed | Without (ms) | " + " | ".join(f"Bound {f:g} (ms)" for f in FMAX) + " | Same lists | Kept |")
    print("| ---: | ---: | ---: | " + " | ".join("---:" for _ in FMAX) + " | --- | ---: |", flush=True)
    for rows in (3, 5):
        for seed in range(seeds):
            y = scene(rows, seed)
            settings = (None,) + FMAX
            if seed % 2:
                settings = settings[::-1]
            runs = {}
            for fm in settings:
                reps = [timed(lambda: decode(SP, y, final=final, max_final_boost=fm)) for _ in range(1 if fm is None else rounds)]
                runs[fm] = (st.median(t for t, _ in reps), reps[-1][1])
            ref = [c.codeword for c in runs[None][1][0]]
            same = all([c.codeword for c in runs[fm][1][0]] == ref for fm in FMAX)
            cells = " | ".join(f"{runs[fm][0]:.1f}" for fm in FMAX)
            print(f"| {rows} | {seed} | {runs[None][0]:.1f} | {cells} | {same} | {len(ref)} |", flush=True)


def known_bits(seeds, rounds):
    print(f"\n### Decode time against known bits (ms, median of {rounds} runs per view, {seeds} views)\n")
    print("| Hidden rows | Known bits | Free bits | Median ms | Patterns examined (median) | Capped | Truth first |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    order = [8 * i + b for b in range(8) for i in range(SP.nd)]  # bit b of every byte, then bit b + 1
    tbits = [(c >> (7 - b)) & 1 for c in TRUTH for b in range(8)]
    for rows in (5, 6):
        views = [scene(rows, s) for s in range(seeds)]
        for k in (0, 3, 6, 9, 12, 15):
            known = {j: tbits[j] for j in order[:k]}
            times, examined, first, capped = [], [], 0, 0
            for y in views:
                ts = []
                for _ in range(rounds):
                    t, (m, n) = timed(lambda: decode(SP, y, known=known or None))
                    ts.append(t)
                times.append(st.median(ts))
                examined.append(n)
                first += m[0].codeword == TRUTH
                capped += m.capped
            print(f"| {rows} | {k} | {24 - k} | {st.median(times):.2f} | {int(st.median(examined))} "
                  f"| {capped}/{seeds} | {first}/{seeds} |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    known_bits(max(args.seeds, 10), args.rounds)
    bound(args.seeds, args.rounds)
