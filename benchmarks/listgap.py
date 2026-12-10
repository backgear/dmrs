"""Gap between a covered list's truth and its runner-up, as the list grows. Run on z0, not the workstation.

    python benchmarks/listgap.py > listgap.txt

Each line is 200 random trials: a random digit text, a list of N texts (the truth among them, or not),
exact scoring of every text, and the lead of the best text over the second in nats (regret / 2).
"""
import math, sys
import numpy as np
from dmrs import spec
from dmrs.regret import llr_of, regret_of, bits_of
from dmrs.generic import margin_for

def hide(sp, view, frac):
    rows = round(frac * sp.region)  # data-region rows hidden from the top, plus the border row above them
    view = view.copy(); view[:rows + 1] = 0
    return view

def texts(sp, n, rng):
    digits = 2 * sp.nd
    return ["".join(map(str, rng.integers(0, 10, digits))) for _ in range(n)]

def trial(sp, N, frac, rng, in_list=True):
    pool = list(dict.fromkeys(texts(sp, N + 1, rng)))[:N + 1]
    truth = pool[-1]
    lst = pool[:N] if not in_list else pool[:N - 1] + [truth]
    view = np.where(sp.symbol(truth), 2.5, -3.42)
    y = llr_of(sp, hide(sp, view, frac))
    reg = sorted((regret_of(y, bits_of(sp.codewords(t))), t) for t in lst)
    (r1, t1), (r2, t2) = reg[0], reg[1]
    return t1 == truth, (r2 - r1) / 2, truth in lst

def run(size, frac, Ns, trials=200):
    sp = spec(size); bar = margin_for(sp)
    vis = int((llr_of(sp, hide(sp, np.ones((size, size)), frac)) != 0).sum())
    print(f"\nsize {size} cover {frac} visible codeword modules {vis}/{8*sp.nc} bar {bar:.1f}")
    for N in Ns:
        for inl in (True, False):
            rng = np.random.default_rng(N * 7 + size)
            res = [trial(sp, N, frac, rng, inl) for _ in range(trials)]
            wins = np.mean([w for w, g, _ in res]); gaps = np.array([g for _, g, _ in res])
            clear = np.mean(gaps >= bar)
            right_clear = np.mean([w and g >= bar for w, g, _ in res]); wrong_clear = np.mean([(not w) and g >= bar for w, g, _ in res])
            print(f"N={N:4d} in_list={inl!s:5} wins {wins:.2f} gap med {np.median(gaps):5.2f} p10 {np.percentile(gaps,10):5.2f} p90 {np.percentile(gaps,90):5.2f} clear {clear:.2f} right&clear {right_clear:.2f} wrong&clear {wrong_clear:.2f} lnN {math.log(N):.2f}")

if __name__ == "__main__":
    for size, fracs in ((10, (0.5, 0.7, 0.9)), (12, (0.9,))):
        for f in fracs:
            run(size, f, (4, 16, 64, 256))
