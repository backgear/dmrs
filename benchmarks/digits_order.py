"""Orders 1-6 at 10x10 when the data bytes are known to be single digits, or digit pairs. Run on z0.

    python benchmarks/digits_order.py --trials 200 [--jobs 16]

Label: all 3 data bytes are single digits (49..58, high nibble 0011) or digit pairs (130..229, top bit 1).
Views as in benchmarks/high_order.py (+3.42 white, -2.5 black, top rows hidden, `wrong` visible modules made wrong).
'plain' = the unshortened K=24 code; 'known' = the known bits fixed (K'=12 digits, K'=21 pairs).
Search is `dfs_search` (exact within the order, top 20). 'first' = the best candidate is the truth; 'valid' =
the best candidate whose bytes all fit the prior is the truth.
"""
import argparse
import itertools
import time
from multiprocessing import Pool

import numpy as np

from dmrs import spec
from dmrs import _experimental_high_order as h
from dmrs.regret import bits_of, gb_of, llr_of

SP = spec(10)


def grid(cw):
    g = SP.border()
    for r, c, v in SP.residual:
        g[r, c] = bool(v)
    for k, b in enumerate(cw):
        for i in range(8):
            r, c = SP.cells[k, i]
            g[r, c] = (b >> (7 - i)) & 1
    return g


def known(kind):
    k = {}
    for i in range(SP.nd):
        if kind == "pairs":
            k[8 * i] = 1
        else:
            for b, v in enumerate((0, 0, 1, 1)):
                k[8 * i + b] = v
    return k


def ok(kind, data):
    return all((49 <= d <= 58) if kind == "digits" else (130 <= d <= 229) for d in data)


def one(args):
    kind, cover, wrong, trials = args
    G = gb_of(SP)
    kn = known(kind)
    G2, _, keep, _ = h.shorten(G, np.zeros(G.shape[1]), kn)
    out = {}
    for seed in range(trials):
        rng = np.random.default_rng(seed * 7919 + 13)
        data = (rng.integers(49, 59, SP.nd) if kind == "digits" else rng.integers(130, 230, SP.nd)).tolist()
        cw = data + SP.parity(data)
        v = np.where(grid(cw), -2.5, 3.42)
        v[:round(cover * 10)] = 0
        y = llr_of(SP, v)
        if wrong:
            y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
        truth = bits_of(cw)
        for mode in ("plain", "known"):
            if mode == "plain":
                Gm, ym, w = G, y, np.zeros(G.shape[1], np.uint8)
            else:
                Gm, ym, _, w = h.shorten(G, y, kn)
            for order in range(1, 7):
                t = time.perf_counter()
                res, nodes = h.dfs_search(Gm, ym, order, 20)
                dt = time.perf_counter() - t
                words = [h.int_bits(c, G.shape[1]) ^ w for _, c in res]
                first = bool((words[0] == truth).all())
                val = None
                for b in words:
                    byt = [int("".join(map(str, b[8 * i:8 * i + 8])), 2) for i in range(SP.nd)]
                    if ok(kind, byt):
                        val = bool((b == truth).all())
                        break
                s = out.setdefault((mode, order), [0, 0, [], 0.0])
                s[0] += first
                s[1] += bool(val)
                s[2].append(nodes)
                s[3] += dt
    return kind, cover, wrong, trials, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--covers", default="0,0.3,0.5,0.6,0.7")
    ap.add_argument("--wrong", default="0,2,4")
    a = ap.parse_args()
    jobs = [(k, float(c), int(l), a.trials) for k in ("digits", "pairs") for c in a.covers.split(",")
            for l in a.wrong.split(",")]
    with Pool(a.jobs) as p:
        rows = p.map(one, jobs, chunksize=1)
    for kind in ("digits", "pairs"):
        print(f"\n### {kind}, 10x10, {a.trials} views per row\n")
        print("| Cover | Wrong modules | Order | Plain first | plain valid | plain nodes p50 | Known first | Known valid | known nodes p50 | known ms |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, c, l, n, out in rows:
            if k != kind:
                continue
            for o in range(1, 7):
                p, q = out[("plain", o)], out[("known", o)]
                print(f"| {c:.0%} | {l} | {o} | {p[0]} | {p[1]} | {int(np.median(p[2]))} | {q[0]} | {q[1]} | "
                      f"{int(np.median(q[2]))} | {q[3] / n * 1e3:.1f} |")
