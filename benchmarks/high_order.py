"""Numbers for docs/high-order.md. Run on z0, not the workstation.

    python benchmarks/high_order.py cost                  # patterns, and time per pattern in Rust
    python benchmarks/high_order.py need  --trials 200    # basis flips the truth needs
    python benchmarks/high_order.py prior --size 12       # prefilters against plain enumeration

Views are built as in benchmarks/deadline.py: weights +3.42 white and -2.5 black, the top
`round(cover * size)` rows hidden, `wrong` random visible bits made wrong. The text is a random
six-digit label (three digit pairs, then pads) rather than the fixed "9006".
"""
import argparse
import math
import statistics as st
import time

import numpy as np

from dmrs import spec
from dmrs import _experimental_high_order as h
from dmrs.regret import bits_of, decode, gb_of, llr_of

SIZES = (10, 12, 16, 26)
COVERS = (0.0, 0.1, 0.3, 0.5, 0.7)


def make(size, cover, wrong, seed, digits=6):
    """Seeded synthetic view. -> (sp, y, text, truth codeword bits)."""
    sp = spec(size)
    rng = np.random.default_rng(seed)
    text = "".join(map(str, rng.integers(0, 10, digits)))
    v = np.where(sp.symbol(text), -2.5, 3.42)
    v[:round(cover * size)] = 0
    y = llr_of(sp, v)
    if wrong:
        y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
    return sp, y, text, bits_of(sp.codewords(text))


def pct(xs, q):
    return float(np.percentile(xs, q, method="higher"))


def cost_table(rounds):
    print("\n### Patterns C(K, <= order)\n")
    Ks = {10: 24, 12: 40, 16: 96, 26: 352}
    print("| Order | " + " | ".join(f"K={k} ({s}x{s})" for s, k in Ks.items()) + " |")
    print("| ---: " + "| ---: " * len(Ks) + "|")
    for o in range(9):
        print(f"| {o} | " + " | ".join(f"{h.patterns(k, o):.3g}" if h.patterns(k, o) >= 1e6 else f"{h.patterns(k, o):,}"
                                       for k in Ks.values()) + " |")
    print("\n### Time per pattern, Rust, every pattern scored (all modules hidden, so no early stop)\n")
    print("| Size | Order | Patterns | One thread ms | ns per pattern | 32 threads ms | ns per pattern |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for size, orders in ((10, (3, 4)), (12, (3, 4)), (16, (3, 4)), (26, (2, 3))):
        sp = spec(size)
        y = np.zeros(8 * sp.nc)
        for o in orders:
            row = []
            for th in (1, 32):
                ts = []
                for _ in range(rounds):
                    t = time.perf_counter()
                    _, n = decode(sp, y, o, None, 5, th)
                    ts.append(time.perf_counter() - t)
                row += [st.median(ts) * 1e3, st.median(ts) / n * 1e9]
            print(f"| {size} | {o} | {n:,} | {row[0]:.2f} | {row[1]:.0f} | {row[2]:.2f} | {row[3]:.0f} |", flush=True)


def need_table(trials, sizes):
    print("\n### Basis flips the truth needs\n")
    print("`vis` = visible basis size r, `free` = K - r hidden basis bits, `V` = flips of visible basis bits,")
    print("`F` = V + hidden flips. Percentiles over trials (50 / 90 / 99 / max).\n")
    print("| Size | Cover | Wrong modules | Visible bits | Free | V p50/p90/p99/max | F p50/p90/p99/max | F>4 | F known p50/p90/p99/max | K' | F known >4 |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |", flush=True)
    for size in sizes:
        for cover in COVERS:
            for wrong in range(5):
                Vs, Fs, free, nvis, Fk = [], [], [], [], []
                Kp = None
                for seed in range(trials):
                    sp, y, text, truth = make(size, cover, wrong, seed * 7919 + size)
                    G = gb_of(sp)
                    n = h.need(G, y, truth)
                    Vs.append(n["V"]); Fs.append(n["F"]); free.append(n["free"]); nvis.append(int(np.count_nonzero(y)))
                    kn = h.known_bits(sp, 3, "pairs")
                    G2, y2, keep, w = h.shorten(G, y, kn)
                    n2 = h.need(G2, y2, truth ^ w)
                    Fk.append(n2["F"]); Kp = G2.shape[0]
                f = lambda xs: "/".join(f"{pct(xs, q):.0f}" for q in (50, 90, 99, 100))
                print(f"| {size} | {cover:.0%} | {wrong} | {st.mean(nvis):.0f} | {st.mean(free):.1f} | {f(Vs)} | {f(Fs)} "
                      f"| {sum(x > 4 for x in Fs) / trials:.0%} | {f(Fk)} | {Kp} | {sum(x > 4 for x in Fk) / trials:.0%} |", flush=True)


def prior_table(size, trials, digits=6):
    """Plain order-4 against four prefilters on the same views. top_k = 1; 'right' = the truth ranks first."""
    sp = spec(size)
    G = gb_of(sp)
    pairs = h.known_bits(sp, digits // 2, "pairs")
    pr = h.Prior.digits(sp, digits)
    print(f"\n### {size}x{size}, {digits}-digit label, {trials} views per row (K={G.shape[0]}, K'={G.shape[0] - len(pairs)})\n")
    print("| Cover | Wrong modules | Plain o4 right | ms | Known bits o4 right | ms | Shortened DFS o8 right | nodes | best-first nodes | ms | Byte search right | ties>1 | candidates | ms |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for cover in (0.0, 0.3, 0.5, 0.6, 0.7):
        for wrong in (0, 2, 4):
            a = np.zeros(4, int)
            ms = np.zeros(4)
            nodes, bf = [], []
            ties = 0
            for seed in range(trials):
                sp, y, text, truth = make(size, cover, wrong, 1000 * seed + size + 17, digits)
                tw = tuple(sp.codewords(text))
                if size <= 16:
                    t = time.perf_counter()
                    (r, _) = decode(sp, y, 4, None, 1, 8)
                    ms[0] += time.perf_counter() - t
                    a[0] += r[0].codeword == tw
                t = time.perf_counter()
                (r, _) = decode(sp, h.inject(y, pairs), 4, None, 1, 8)
                ms[1] += time.perf_counter() - t
                a[1] += r[0].codeword == tw
                t = time.perf_counter()
                G2, y2, keep, w = h.shorten(G, y, pairs)
                res, n = h.dfs_search(G2, y2, 8, 1)
                ms[2] += time.perf_counter() - t
                nodes.append(n)
                bf.append(h.count_within(G2, y2, 8, res[0][0]))
                cw = h.int_bits(res[0][1], G.shape[1]) ^ w
                a[2] += bool((cw == truth).all())
                if pr.size <= 2_000_000:
                    t = time.perf_counter()
                    res, N, inside, tied = h.byte_search(sp, y, pr, 1)
                    ms[3] += time.perf_counter() - t
                    a[3] += res[0][1] == tw
                    ties += tied > 1
            f = lambda i: f"{a[i]}/{trials} | {ms[i] / trials * 1e3:.1f}"
            print(f"| {cover:.0%} | {wrong} | " + (f(0) if size <= 16 else "- | -") + f" | {f(1)} | {a[2]}/{trials} | "
                  f"{st.median(nodes):.0f} | {st.median(bf):.0f} | {ms[2] / trials * 1e3:.1f} | {a[3]}/{trials} | {ties} | {pr.size:,} | {ms[3] / trials * 1e3:.1f} |",
                  flush=True)


def aligned_table(trials):
    """Flips needed if the basis were the data bits themselves (so a byte predicate is cheap), against the
    most reliable basis. Both on the shortened code (known pads and top bits)."""
    print("\n### Data-aligned basis against most-reliable basis (shortened code, F = flips the truth needs)\n")
    print("| Size | Cover | Wrong modules | Reliable basis F p50/p90/max | Data basis F p50/p90/max |")
    print("| --- | ---: | ---: | --- | --- |", flush=True)
    for size in SIZES:
        for cover in (0.0, 0.3, 0.5, 0.7):
            for wrong in (0, 2, 4):
                fr, fd = [], []
                for seed in range(trials):
                    sp, y, text, truth = make(size, cover, wrong, seed * 7919 + size)
                    G = gb_of(sp)
                    G2, y2, keep, w = h.shorten(G, y, h.known_bits(sp, 3, "pairs"))
                    cp = truth ^ w
                    fr.append(h.need(G2, y2, cp)["F"])
                    hard = (y2 < 0).astype(np.uint8)
                    fd.append(int((hard[keep] != cp[keep]).sum()))  # data bits, hard decisions
                f = lambda xs: "/".join(f"{pct(xs, q):.0f}" for q in (50, 90, 100))
                print(f"| {size} | {cover:.0%} | {wrong} | {f(fr)} | {f(fd)} |", flush=True)


def bytes_table(trials):
    """Byte search over the prior's candidates: space size against flip patterns, time, and whether it is right."""
    print("\n### Search over data bytes\n")
    print("| Size | Prior | Candidates | Patterns o4 / o6 / o8 at K | Cover | Wrong modules | Right | Tied | In data-bit bound | ms |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for size in (10, 12):
        sp = spec(size)
        K = 8 * sp.nd
        for name, mk in (("2 digits", lambda: h.Prior.digits(sp, 2)), ("4 digits", lambda: h.Prior.digits(sp, 4)),
                         ("5 digits", lambda: h.Prior.digits(sp, 5)), ("6 digits", lambda: h.Prior.digits(sp, 6)),
                         ("3 printable", lambda: h.Prior.printable(sp, 3))):
            pr = mk()
            for cover, wrong in ((0.3, 1), (0.5, 2)):
                ok = tied = inside = 0
                t = 0.0
                for seed in range(trials):
                    rng = np.random.default_rng(seed + 5)
                    if name.endswith("digits"):
                        n = int(name[0])
                        text = "".join(map(str, rng.integers(0, 10, n)))
                    else:
                        text = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), 3))
                    v = np.where(sp.symbol(text), -2.5, 3.42)
                    v[:round(cover * size)] = 0
                    y = llr_of(sp, v)
                    y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
                    t0 = time.perf_counter()
                    res, N, ins, ti = h.byte_search(sp, y, pr, 1)
                    t += time.perf_counter() - t0
                    ok += res[0][1] == tuple(sp.codewords(text))
                    tied += ti > 1
                    inside += ins
                print(f"| {size} | {name} | {pr.size:,} | {h.patterns(K, 4):,} / {h.patterns(K, 6):.3g} / {h.patterns(K, 8):.3g} "
                      f"| {cover:.0%} | {wrong} | {ok}/{trials} | {tied} | {inside // trials:,} | {t / trials * 1e3:.0f} |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=("cost", "need", "prior", "bytes", "aligned"))
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--size", type=int, action="append")
    a = ap.parse_args()
    if a.exp == "cost":
        cost_table(a.rounds)
    elif a.exp == "need":
        need_table(a.trials, a.size or SIZES)
    elif a.exp == "aligned":
        aligned_table(a.trials)
    elif a.exp == "bytes":
        bytes_table(a.trials)
    else:
        for s in a.size or (10, 12, 16, 26):
            prior_table(s, a.trials)
