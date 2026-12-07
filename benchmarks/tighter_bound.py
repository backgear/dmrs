"""Would a tighter stopping bound stop the search sooner? Emulates the cost-ordered enumeration in numpy.

Old bound: stop once 2 * (cost of the next pattern) >= the k-th best regret.
New bound (Tang, Cai & Ma Theorem 1 / Han et al. 1993, adapted to re-encoding): a codeword that flips j basis bits
differs from the best-basis codeword c0 in at least d bits (d = parity-check distance in bytes, a lower bound on bit
weight), so at least d - j further bits disagree with the hard decision, beyond the cost of the flips. Those extra
bits cost at least the cheapest non-basis bits it can reuse: hidden bits (|y| = 0) and bits c0 already contradicts are
free, the rest cost |y|. Stop once 2 * (next cost + L(order)) >= the k-th best regret.

    python benchmarks/tighter_bound.py [--trials 30] > tighter_bound.md
"""
import argparse, itertools, math
import numpy as np
from dmrs import spec
from dmrs.regret import _basis, gb_of, llr_of


def enumerate_all(y, Gb, order):
    K, m, G, perm, hard, ys, rel = _basis(y, Gb, order)
    pats = []
    for o in range(order + 1):
        for comb in itertools.combinations(range(K), o):
            pats.append((float(rel[list(comb)].sum()) if comb else 0.0, comb))
    pats.sort(key=lambda t: t[0])
    total = float(np.abs(ys).sum())
    out = []
    for cost, comb in pats:
        info = hard[:K].copy()
        if comb: info[list(comb)] ^= 1
        cw = (info @ G) & 1
        reg = total - float(np.dot(np.where(cw == 0, 1.0, -1.0), ys))
        out.append((cost, comb, reg, cw.tobytes()))
    return K, m, hard, ys, out


def extra(K, m, hard, ys, c0, d, j):
    """L(j): lower bound on the further cost forced beyond the flips, for a j-flip pattern."""
    nb = np.arange(K, m)
    dis = c0[K:] != hard[K:]
    y = np.abs(ys[K:])
    free = int((y == 0).sum() + (dis & (y > 0)).sum())
    pos = np.sort(y[(~dis) & (y > 0)])
    need = max(0, d - j - free)
    return float(pos[:need].sum())


def run(size, cover, wrong, order, top_k, trials, rng, dmin=None):
    sp = spec(size); Gb = gb_of(sp); nc, nd = sp.nc, sp.nd
    d = dmin or (nc - nd + 1)
    res = []
    for _ in range(trials):
        t = f"{int(rng.integers(100000)):05d}" if size > 10 else f"{int(rng.integers(10000)):04d}"
        v = np.where(sp.symbol(t), -2.5, 3.42)
        v[:round(cover * size)] = 0
        y = llr_of(sp, v)
        vis = np.flatnonzero(y)
        for i in rng.choice(vis, min(wrong, len(vis)), replace=False): y[i] *= -1
        K, m, hard, ys, allp = enumerate_all(y, Gb, order)
        c0 = np.frombuffer(allp[0][3], dtype=np.uint8)
        Lj = {j: extra(K, m, hard, ys, c0, d, j) for j in range(1, order + 1)}
        cum = np.cumsum(np.sort(np.abs(ys[:K])))
        L = Lj[order]
        seen = {}; stop_old = stop_new = None
        for i, (cost, comb, reg, cw) in enumerate(allp):
            if cw not in seen or reg < seen[cw]: seen[cw] = reg
            if i + 1 >= len(allp) or len(seen) < top_k: continue
            nxt = allp[i + 1][0]
            kth = sorted(seen.values())[top_k - 1]
            if stop_old is None and 2 * nxt >= kth - 1e-9: stop_old = i + 1
            lb = min(max(nxt, float(cum[j - 1])) + Lj[j] for j in range(1, order + 1))
            if stop_new is None and 2 * lb >= kth - 1e-9:
                stop_new = i + 1
                got = sorted(seen.values())[:top_k]
        truth = sorted({cw: reg for _, _, reg, cw in allp}.values())[:top_k]
        wrong = stop_new is not None and not np.allclose(got, truth)
        res.append((len(allp), stop_old or len(allp), stop_new or len(allp), L, wrong))
    a = np.array(res, dtype=float)
    return dict(n=a[:, 0].mean(), old=a[:, 1].mean(), new=a[:, 2].mean(), L=a[:, 3].mean(),
                early_old=float((a[:, 1] < a[:, 0]).mean()), early_new=float((a[:, 2] < a[:, 0]).mean()), wrong=int(a[:, 4].sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--dmin", type=int, default=None, help="bit minimum distance, if known (10x10: 11)")
    ap.add_argument("--sizes", type=int, nargs="*", default=[10, 12, 16])
    a = ap.parse_args()
    print("| size | cover % | wrong | order | patterns | examined, old bound | examined, new bound | stops early old/new % | L at order (nats) | wrong stops |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for size in a.sizes:
        for cover, wrong in ((0, 0), (0, 2), (0.1, 0), (0.2, 0), (0.3, 0), (0.3, 2), (0.5, 0)):
            for order in (2,):
                r = run(size, cover, wrong, order, 2, a.trials, np.random.default_rng(size * 100 + int(cover * 100) + wrong), a.dmin)
                print(f"| {size} | {cover*100:.0f} | {wrong} | {order} | {r['n']:.0f} | {r['old']:.0f} | {r['new']:.0f} | {100*r['early_old']:.0f}/{100*r['early_new']:.0f} | {2*r['L']:.1f} | {r['wrong']} |", flush=True)
