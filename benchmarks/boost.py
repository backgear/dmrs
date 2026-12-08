"""Cost of a per-codeword boost table, and one accuracy check. Run on z0, not the workstation.

    python benchmarks/boost.py [--rounds 7] > boost.md

`sweep` scales the digit-pair table from 0 to 3 nats in half-nat steps, and adds letter labels the table is wrong
about.
"""

import argparse
import statistics as st
import time

import numpy as np

from dmrs import spec
from dmrs.regret import decode, decode_np, gb_of, llr_of


def digit_pairs(index, byte):
    if 130 <= byte <= 229:
        return 8.0
    if 49 <= byte <= 58:
        return 4.0
    return -10.0 if byte <= 32 or byte == 128 or byte >= 230 else 0.0


def scene(size, text, cover, wrong, seed):
    """A synthetic view: +3.42 white / -2.5 black, the top `cover` of rows hidden (zero), then `wrong` visible
    modules flipped. "Corrupted" in docs/boosts.md is (hidden rows * size + wrong) / size**2."""
    sp = spec(size)
    view = np.where(sp.symbol(text), -2.5, 3.42)
    view[:round(cover * size)] = 0
    y = llr_of(sp, view)
    rng = np.random.default_rng(seed)
    y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
    return sp, y


def timed(fn, rounds):
    ts = []
    for _ in range(rounds):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return st.median(ts) * 1e3, out


def cost(rounds):
    print(f"\n### Cost of a per-codeword table (order 2, top_k=5, one thread, median of {rounds}; ms)\n")
    print("| Size | Cover | Patterns | NumPy none | NumPy table | Ratio | Rust none | Rust table | Ratio |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for size, text in ((10, "900612"), (26, "9006" * 22)):
        for cover in (0.3, 0.5):
            sp, y = scene(size, text, cover, 1, 1)
            tab = np.array([[digit_pairs(i, v) for v in range(256)] for i in range(sp.nd)])
            slow = max(1, rounds // 4)
            nm, _ = timed(lambda: decode_np(y, gb_of(sp), 2, 5), slow)
            nb, _ = timed(lambda: decode_np(y, gb_of(sp), 2, 5, codeword_boost=tab), slow)
            rm, (_, n) = timed(lambda: decode(sp, y, 2, None, 5), rounds)
            rb, (_, nn) = timed(lambda: decode(sp, y, 2, None, 5, codeword_boost=tab), rounds)
            print(f"| {size} | {cover:.0%} | {n} / {nn} | {nm:.2f} | {nb:.2f} | {nb / nm:.2f} "
                  f"| {rm:.3f} | {rb:.3f} | {rb / rm:.2f} |", flush=True)


def accuracy(seeds=50):
    print(f"\n### Does the boost rescue the truth? (digit-pair table, order 2, top_k=1, {seeds} seeded views)\n")
    print("| Size | Text | Hidden rows | Wrong modules | Unboosted right | Boosted right | Rescued | Spoiled |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for size, text, rows, wrong in ((10, "900612", 5, 2), (12, "9006123456", 6, 1), (16, "9006" * 6, 7, 2)):
        sp = spec(size)
        truth = tuple(sp.codewords(text))
        tab = np.array([[digit_pairs(i, v) for v in range(256)] for i in range(sp.nd)])
        plain = boosted = rescued = spoiled = 0
        for seed in range(seeds):
            _, y = scene(size, text, rows / size, wrong, seed)
            a = decode(sp, y, 2, None, 1)[0][0].codeword == truth
            b = decode(sp, y, 2, None, 1, codeword_boost=tab)[0][0].codeword == truth
            plain += a
            boosted += b
            rescued += b and not a
            spoiled += a and not b
        print(f"| {size} | `{text}` | {rows} | {wrong} | {plain} | {boosted} | {rescued} | {spoiled} |", flush=True)


BOOSTS = tuple(x / 2 for x in range(7))  # 0 to 3 nats for a digit pair, in halves; digit_pairs scaled by boost / 8


def sweep(seeds=50):
    """Against boost size, for digit labels and letter labels the digit table is wrong about: is the top result
    right (top_k=1, no margin), and is the right text anywhere within 10 nats of the top (margin 10, limit 1000)?"""
    cases = ((10, "900612", 5, 2), (12, "9006123456", 6, 1), (16, "9006" * 6, 7, 2),
             (10, "ABC", 5, 2), (12, "ABCDE", 6, 1))
    rows_top, rows_near = [], []
    for size, text, rows, wrong in cases:
        sp = spec(size)
        truth = tuple(sp.codewords(text))
        base = np.array([[digit_pairs(i, v) for v in range(256)] for i in range(sp.nd)])
        views = [scene(size, text, rows / size, wrong, seed)[1] for seed in range(seeds)]
        top, near = [], []
        for b in BOOSTS:
            tab = base * (b / 8)
            got = [decode(sp, y, 2, None, 1, codeword_boost=tab)[0][0].codeword == truth for y in views]
            hit = [truth in [c.codeword for c in decode(sp, y, 2, 10.0, 1000, codeword_boost=tab)[0]] for y in views]
            top.append(f"{100 * sum(got) / seeds:.0f}%")
            near.append(f"{100 * sum(hit) / seeds:.0f}%")
        bad = (rows * size + wrong) / size**2  # hidden rows plus flipped modules, as a share of all modules
        head = f"| {size} | `{text}` | {bad:.0%} | "
        rows_top.append(head + " | ".join(top) + " |")
        rows_near.append(head + " | ".join(near) + " |")
    for title, lines in (("Top result is right", rows_top), ("Right text within 10 nats of the top", rows_near)):
        print(f"\n### {title}, by boost size (digit-pair table scaled, order 2, {seeds} seeded views)\n")
        print("| Size | Text | Corrupted | " + " | ".join(f"{b:g}" for b in BOOSTS) + " |")
        print("| --- | --- | ---: | " + " | ".join("---:" for _ in BOOSTS) + " |")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    cost(args.rounds)
    accuracy()
    sweep()
