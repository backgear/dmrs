"""Does a Chase-II + Berlekamp-Massey half rescue views that regret-OSD loses? Markdown tables. Run on z0.

    python benchmarks/hybrid.py [--views 200] [--sizes 10 12 16] [--p 4] [--unit bit] [--shrink 1.0] [--jobs 8]

Every row decodes the same seeded views three ways: regret-OSD alone (Rust, `top_k=2`, order 1 and 2), Chase-II
alone (numpy), and the merge of both lists ranked by raw regret. A view is answered when the best codeword
decodes to ASCII-mode text and leads the runner-up by `--bar` times `margin_for(sp)` nats (regret gap 2 * nats;
`--bar 0` answers whenever the best codeword is text, `--bar 1` is the repository's inherited bar); right means
the answer is the true codeword, wrong a different one, none no answer. The inherited bar is not a calibrated
acceptance rule. `--shrink s` multiplies the magnitude of each wrong bit by s, so
wrong bits look less certain than right ones (1.0 = the deadline benchmark's equally sure wrong).
"""

import argparse
import multiprocessing
import platform
import time

import numpy as np

from dmrs import spec
from dmrs.generic import margin_for
from dmrs.hybrid import chase, hybrid
from dmrs.regret import decode, llr_of

COVERS = (0.0, 0.1, 0.2, 0.3)


def make_views(size, cover, wrong, n, shrink=1.0):
    """n seeded (y, true codeword) pairs: random digit text, top rows hidden, `wrong` visible bits flipped."""
    sp = spec(size)
    rng = np.random.default_rng(7000 * size + int(1000 * cover) + 31 * wrong)
    out = []
    for _ in range(n):
        text = "".join(map(str, rng.integers(0, 10, min(2 * (sp.nd - 1), 12))))
        v = np.where(sp.symbol(text), -2.5, 3.42)
        v[:round(cover * size)] = 0
        y = llr_of(sp, v)
        for i in rng.choice(np.flatnonzero(y), wrong, replace=False):
            y[i] *= -shrink
        out.append((y, tuple(sp.codewords(text))))
    return out


def verdict(sp, ranked, truth, bar=1.0):
    """'right', 'wrong' or 'none' for [(regret, codeword)], best first."""
    if not ranked:
        return "none"
    cw = ranked[0][1]
    if sp.text_of(list(cw[:sp.nd])) is None:
        return "none"
    if len(ranked) > 1 and (ranked[1][0] - ranked[0][0]) / 2 < bar * margin_for(sp):
        return "none"
    return "right" if cw == truth else "wrong"


def row(args):
    size, cover, wrong, n, p, unit, shrink, bar = args
    sp = spec(size)
    views = make_views(size, cover, wrong, n, shrink)
    res = {o: {"osd": [], "hyb": [], "t_osd": 0.0} for o in (1, 2)}
    ch = {"v": [], "t": 0.0, "usable": 0, "found": 0, "hyb_found": {1: 0, 2: 0}, "osd_found": {1: 0, 2: 0}}
    for y, truth in views:
        t = time.perf_counter()
        chased, info = chase(sp, y, p, unit)
        ch["t"] += time.perf_counter() - t
        ch["v"].append(verdict(sp, chased, truth, bar))
        ch["usable"] += info["usable"]
        ch["found"] += any(cw == truth for _, cw in chased)
        for o in (1, 2):
            t = time.perf_counter()
            cands, _ = decode(sp, y, max_order=o, margin=None, limit=2)
            res[o]["t_osd"] += time.perf_counter() - t
            osd = [(c[0], tuple(c[1])) for c in cands]
            hyb = hybrid(osd, chased, 2)
            res[o]["osd"].append(verdict(sp, osd, truth, bar))
            res[o]["hyb"].append(verdict(sp, hyb, truth, bar))
            ch["osd_found"][o] += any(cw == truth for _, cw in osd)
            ch["hyb_found"][o] += any(cw == truth for _, cw in hyb)
    return args, res, ch


def pct(v, what):
    return 100.0 * sum(x == what for x in v) / len(v)


def report(rows):
    for o in (1, 2):
        print(f"\n### Order {o}: regret-OSD alone against OSD + Chase, ranked together\n")
        print("| Size | Cover | Wrong | OSD r/w/n % | Hybrid r/w/n % | OSD-2 right % | Only hybrid | Only OSD | OSD ms | Chase ms "
              "| Truth in list, OSD / hybrid % | Chase alone r/w/n % | Chase usable % |")
        print("| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |")
        for (size, cover, wrong, n, *_), res, ch in rows:
            r = res[o]
            only_h = sum(a != "right" and b == "right" for a, b in zip(r["osd"], r["hyb"]))
            only_o = sum(a == "right" and b != "right" for a, b in zip(r["osd"], r["hyb"]))
            f = lambda v: "/".join(f"{pct(v, w):.0f}" for w in ("right", "wrong", "none"))
            print(f"| {size} | {cover:.0%} | {wrong} | {f(r['osd'])} | {f(r['hyb'])} | {pct(res[2]['osd'], 'right'):.0f} | {only_h} | {only_o} "
                  f"| {1e3 * r['t_osd'] / n:.2f} | {1e3 * ch['t'] / n:.1f} "
                  f"| {100 * ch['osd_found'][o] / n:.0f} / {100 * ch['hyb_found'][o] / n:.0f} "
                  f"| {f(ch['v'])} | {100 * ch['usable'] / n:.0f} |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=200)
    ap.add_argument("--sizes", type=int, nargs="*", default=[10, 12, 16])
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--unit", default="bit", choices=["bit", "byte"])
    ap.add_argument("--shrink", type=float, default=1.0)
    ap.add_argument("--bar", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    print(f"host {platform.node()}, views {a.views}, p {a.p}, unit {a.unit}, shrink {a.shrink}, bar {a.bar}")
    jobs = []
    for size in a.sizes:
        n = a.views if size < 26 else max(10, a.views // 4)
        for cover in COVERS:
            jobs += [(size, cover, wrong, n, a.p, a.unit, a.shrink, a.bar) for wrong in range(4)]
        jobs += [(size, 0.5, wrong, n, a.p, a.unit, a.shrink, a.bar) for wrong in range(3)]
    with multiprocessing.Pool(a.jobs) as pool:
        rows = pool.map(row, jobs, chunksize=1)
    report(rows)


if __name__ == "__main__":
    main()
