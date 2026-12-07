"""Up to 6 wrong visible bits at 10x10, label known to be 3 single digits or 3 digit pairs. Run on z0.

    python benchmarks/digits_wrong.py --trials 100 --jobs 30

Per view: F = basis flips the truth needs (known bits fixed); right at order 1..6 (dfs_search, best candidate
whose bytes fit the prior is the truth) with nodes and time; and exhaustive search over the prior's bytes
(`byte_search`), the ceiling no order can beat. Views as in benchmarks/digits_order.py.
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from dmrs import spec
from dmrs import _experimental_high_order as h
from dmrs.regret import bits_of, gb_of, llr_of
from digits_order import SP, grid, known, ok


def one(args):
    kind, cover, wrong, trials = args
    G = gb_of(SP)
    kn = known(kind)
    if kind == "digits":
        pr = h.Prior(SP, {}, [(i, np.arange(49, 59)) for i in range(SP.nd)])
    else:
        pr = h.Prior(SP, {}, [(i, np.arange(130, 230)) for i in range(SP.nd)])
    Fs, ml, bs_ms = [], 0, 0.0
    per = {o: [0, [], 0.0] for o in range(1, 7)}
    for seed in range(trials):
        rng = np.random.default_rng(seed * 104729 + 7)
        data = (rng.integers(49, 59, SP.nd) if kind == "digits" else rng.integers(130, 230, SP.nd)).tolist()
        cw = data + SP.parity(data)
        v = np.where(grid(cw), -2.5, 3.42)
        v[:round(cover * 10)] = 0
        y = llr_of(SP, v)
        y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
        truth = bits_of(cw)
        G2, y2, keep, w = h.shorten(G, y, kn)
        Fs.append(h.need(G2, y2, truth ^ w)["F"])
        t = time.perf_counter()
        res, *_ = h.byte_search(SP, y, pr, 1)
        bs_ms += time.perf_counter() - t
        ml += res[0][1] == tuple(cw)
        for o in range(1, 7):
            t = time.perf_counter()
            res, nodes = h.dfs_search(G2, y2, o, 20)
            per[o][2] += time.perf_counter() - t
            per[o][1].append(nodes)
            for _, c in res:
                b = h.int_bits(c, G.shape[1]) ^ w
                byt = [int("".join(map(str, b[8 * i:8 * i + 8])), 2) for i in range(SP.nd)]
                if ok(kind, byt):
                    per[o][0] += bool((b == truth).all())
                    break
    return kind, cover, wrong, trials, Fs, ml, bs_ms, per


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    jobs = [(k, c, l, a.trials) for k in ("digits", "pairs") for c in (0.0, 0.3, 0.5) for l in range(7)]
    with Pool(a.jobs) as p:
        rows = p.map(one, jobs, chunksize=1)
    n = a.trials
    for kind in ("digits", "pairs"):
        print(f"\n### {kind}, {n} views per row\n")
        print("| Cover | Wrong | F p50/p90/max | Right o1 | o2 | o3 | o4 | o5 | o6 | All-prior search right | o6 nodes p50/max | ms o2 | ms o4 | ms o6 | ms all-prior |")
        print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        for k, c, l, _, Fs, ml, bs, per in rows:
            if k != kind:
                continue
            q = lambda p_: int(np.percentile(Fs, p_, method="higher"))
            nd = per[6][1]
            print(f"| {c:.0%} | {l} | {q(50)}/{q(90)}/{max(Fs)} | " + " | ".join(str(per[o][0]) for o in range(1, 7)) +
                  f" | {ml} | {int(np.median(nd))}/{max(nd)} | " +
                  " | ".join(f"{per[o][2] / n * 1e3:.1f}" for o in (2, 4, 6)) + f" | {bs / n * 1e3:.1f} |")
