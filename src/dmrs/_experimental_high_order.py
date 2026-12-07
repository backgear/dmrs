"""Experiments for docs/high-order.md: how much enumeration order is needed, and cheaper ways to get it.

Nothing here is used by the decoder. It is kept so the numbers in the page can be reproduced
(`benchmarks/high_order.py`) and so the helpers have tests. Pure Python and NumPy.

Four pieces:

* `need`: for a view and the true codeword, how many basis flips the truth needs, split into flips of
  visible basis bits (which cost regret) and flips of hidden basis bits (which cost nothing).
* `known_bits` / `inject`: turn a prior that fixes some data bits (known pad bytes, the top bit of a digit
  pair) into huge log-odds, so the existing decoder treats them as certain and its basis shrinks.
* `Prior` / `byte_search`: search over data bytes allowed by a prior instead of over basis flips.
* `dfs_search`: the memory-free depth-first enumeration with cost pruning, after Gazelle and Snyders.
"""
import itertools
import math

import numpy as np

BIG = 1000.0  # log-odds of a bit the prior fixes; far above any module (the clip is 20)


def _column_ints(G):
    """Column j of the (K, m) generator as a K-bit integer."""
    G = np.asarray(G, dtype=np.uint8)
    K, m = G.shape
    w = np.left_shift(1, np.arange(K, dtype=object))
    return [int(sum(int(w[i]) for i in np.flatnonzero(G[:, j]))) for j in range(m)]


def pivots(G, y):
    """Basis columns the decoder picks: scan columns by decreasing |y| (stable), keep each one that is
    independent of those kept. -> list of column indices in selection order."""
    cols = _column_ints(G)
    K = np.asarray(G).shape[0]
    order = np.argsort(-np.abs(np.asarray(y, dtype=np.float64)), kind="stable")
    red = {}  # leading bit -> reduced vector
    out = []
    for j in order:
        v = cols[j]
        while v:
            h = v.bit_length() - 1
            if h not in red:
                red[h] = v
                out.append(int(j))
                break
            v ^= red[h]
        if len(out) == K:
            break
    return out


def need(G, y, truth_bits):
    """Basis flips the true codeword needs. -> dict(visible=r, free=K-r, V, H, F).

    The decoder hard-decides every basis bit (zero log-odds decide to 0), so the truth needs a flip at each
    basis bit where its bit differs. `V` counts those among the `r` visible pivots: they cost regret.
    `H` counts those among the hidden pivots: they cost nothing, and every setting of the hidden pivots
    gives the same regret (see docs/high-order.md). `F = V + H` is the order the enumeration must reach.
    """
    y = np.asarray(y, dtype=np.float64)
    K = np.asarray(G).shape[0]
    piv = pivots(G, y)
    hard = (y < 0).astype(np.uint8)
    diff = hard[piv] != np.asarray(truth_bits, dtype=np.uint8)[piv]
    vis = np.abs(y[piv]) > 0
    r = int(vis.sum())
    V, H = int((diff & vis).sum()), int((diff & ~vis).sum())
    return dict(visible=r, free=K - r, V=V, H=H, F=V + H)


def known_bits(sp, n_bytes, kind="digits"):
    """Data bits a fixed-format label fixes: {codeword-major bit index: value}.

    `n_bytes` data bytes carry the label. Every later data byte is a pad, fixed by the standard, so all of
    its bits are known. `kind="pairs"` also fixes the top bit of each label byte to 1 (a digit pair is
    130..229); `"printable"` fixes it to 0 (33..127); `"digits"` fixes the pads only.
    """
    nd = sp.nd
    pads = sp.codewords("12" * n_bytes)[:nd]  # only the pad bytes are used
    out = {}
    for i in range(n_bytes, nd):
        for b in range(8):
            out[8 * i + b] = (pads[i] >> (7 - b)) & 1
    if kind == "pairs":
        for i in range(n_bytes):
            out[8 * i] = 1
    elif kind == "printable":
        for i in range(n_bytes):
            out[8 * i] = 0
    return out


def inject(y, known, big=BIG):
    """Copy of y with each known bit set to +-big (positive = bit 0)."""
    y = np.array(y, dtype=np.float64)
    for j, b in known.items():
        y[j] = -big if b else big
    return y


def shorten(G, y, known):
    """Fix the known bits: -> (G', y', free_rows, w). G' keeps the rows of the unknown data bits; the codeword is
    `w ^ c'` for c' in the subcode G'. y' is y with its sign flipped where w is 1, so the regret of c' against
    y' equals the regret of `w ^ c'` against y. Decode (G', y') with any decoder; the dimension is K - len(known).
    `known` maps a data bit (row) index, which is also its codeword column, to its value."""
    G = np.asarray(G, dtype=np.uint8)
    keep = [i for i in range(G.shape[0]) if i not in known]
    w = np.zeros(G.shape[1], dtype=np.uint8)
    for i, v in known.items():
        if v:
            w ^= G[i]
    y2 = np.where(w == 1, -np.asarray(y, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return G[keep], y2, keep, w


class Prior:
    """What the data bytes may be: `fixed` bytes by index, and `free` positions with candidate byte arrays."""

    def __init__(self, sp, fixed, free):
        self.sp, self.fixed, self.free = sp, dict(fixed), list(free)

    @property
    def size(self):
        return math.prod(len(c) for _, c in self.free)

    @classmethod
    def digits(cls, sp, n):
        """n-digit label: digit pairs (130 + 00..99), a trailing single digit (49..58), then the pads."""
        pairs, single = divmod(n, 2)
        used = pairs + single
        if used > sp.nd:
            raise ValueError("label does not fit")
        pads = sp.codewords("12" * pairs + "3" * single)[:sp.nd]
        free = [(i, np.arange(130, 230)) for i in range(pairs)]
        if single:
            free.append((pairs, np.arange(49, 59)))
        return cls(sp, {i: pads[i] for i in range(used, sp.nd)}, free)

    @classmethod
    def printable(cls, sp, n):
        """n bytes of printable ASCII (space..~ is 33..127 in the symbol), then the pads. Counts a few
        digit-pair strings that a real encoder would pair up; the space is slightly too large."""
        pads = sp.codewords("A" * n)[:sp.nd]
        return cls(sp, {i: pads[i] for i in range(n, sp.nd)}, [(i, np.arange(33, 128)) for i in range(n)])


def _unit_tables(sp):
    """T[i][v] = codeword bytes (nc,) of data byte v alone at position i. The code is linear over XOR."""
    T = np.zeros((sp.nd, 256, sp.nc), dtype=np.uint8)
    for i in range(sp.nd):
        for v in range(256):
            d = [0] * sp.nd
            d[i] = v
            T[i, v] = d + sp.parity(d)
    return T


_T = {}


def byte_search(sp, y, prior, top_k=5, chunk=1 << 18):
    """Exact best `top_k` codewords whose data bytes the prior allows, by regret. Enumerates the product.

    -> (list of (regret, codeword tuple), n_candidates, n_within_bound, n_tied). `n_within_bound` counts
    candidates whose data-bit regret alone is below the final k-th regret: what a best-first search over
    bytes ordered by data-bit regret would have to score. `n_tied` counts candidates with the best regret
    (the evidence cannot choose among them). Ties are broken by enumeration order.
    """
    y = np.asarray(y, dtype=np.float64)
    T = _T.setdefault(sp.size, _unit_tables(sp))
    nc, nd = sp.nc, sp.nd
    hard = (y < 0).astype(np.uint8).reshape(nc, 8)
    hb = (hard << np.arange(7, -1, -1, dtype=np.uint8)).sum(axis=1).astype(np.uint8)
    absy = np.abs(y).reshape(nc, 8)
    bits = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.uint8)  # (256, 8)
    R = np.empty((nc, 256))
    for j in range(nc):
        R[j] = 2.0 * (absy[j] * (bits != hard[j])).sum(axis=1)  # regret of codeword byte v at byte j
    base = np.zeros(nc, dtype=np.uint8)
    for i, v in prior.fixed.items():
        base ^= T[i, v]
    pos = [i for i, _ in prior.free]
    cand = [c for _, c in prior.free]
    best = []  # (regret, tuple)
    lows, regs, words = [], [], []
    for start in range(0, prior.size, chunk):
        idx = np.arange(start, min(start + chunk, prior.size))
        cw = np.broadcast_to(base, (len(idx), nc)).copy()
        data = np.empty((len(idx), len(pos)), dtype=np.int64)
        rem = idx.copy()
        for k in range(len(pos) - 1, -1, -1):
            data[:, k] = cand[k][rem % len(cand[k])]
            rem //= len(cand[k])
        for k, i in enumerate(pos):
            cw ^= T[i][data[:, k]]
        reg = R[np.arange(nc), cw].sum(axis=1)
        low = R[np.arange(nd), cw[:, :nd]].sum(axis=1)
        regs.append(reg)
        lows.append(low)
        words.append(cw)
    reg, low, cw = np.concatenate(regs), np.concatenate(lows), np.concatenate(words)
    order = np.argsort(reg, kind="stable")[:top_k]
    kth = reg[order[-1]] if len(order) else math.inf
    inside = int((low < kth + 1e-9).sum())
    ties = int((reg <= reg[order[0]] + 1e-9).sum())
    return [(float(reg[i]), tuple(int(b) for b in cw[i])) for i in order], len(reg), inside, ties


class _Basis:
    def __init__(self, G, y):
        G = np.asarray(G, dtype=np.uint8)
        self.K, self.m = G.shape
        y = np.asarray(y, dtype=np.float64)
        rows = [int("".join(map(str, r[::-1])), 2) for r in G]  # bit j = column j
        perm = np.argsort(-np.abs(y), kind="stable")
        piv = []
        r = 0
        for c in perm:
            if r == self.K:
                break
            hit = next((i for i in range(r, self.K) if rows[i] >> int(c) & 1), None)
            if hit is None:
                continue
            rows[r], rows[hit] = rows[hit], rows[r]
            for i in range(self.K):
                if i != r and rows[i] >> int(c) & 1:
                    rows[i] ^= rows[r]
            piv.append(int(c))
            r += 1
        self.rows, self.piv = rows, piv
        self.hard = sum(1 << j for j in range(self.m) if y[j] < 0)
        self.c0 = 0
        for i, c in enumerate(piv):
            if self.hard >> c & 1:
                self.c0 ^= rows[i]
        self.cost = [abs(y[c]) for c in piv]
        nb = self.m // 8
        self.nb = nb
        absy = np.abs(y).reshape(nb, 8)
        bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.uint8)  # LSB first: bit j%8
        self.tab = [(2.0 * (absy[j] * bits).sum(axis=1)) for j in range(nb)]

    def regret(self, cw):
        d = cw ^ self.hard
        by = d.to_bytes(self.nb, "little")
        return float(sum(self.tab[j][b] for j, b in enumerate(by)))


def dfs_search(G, y, order, top_k=5, warm=2):
    """Memory-free enumeration of flip patterns up to `order`, pruned by cost. -> (results, nodes).

    Basis bits are sorted by increasing reliability. A pattern is a list of increasing indices into that
    list; its children append a larger index, which can only cost more. Each node is scored once. When
    the cost of a child is already above half the k-th best regret, that child and every later sibling
    (all costlier) are skipped. State is a stack of at most `order` indices, with no heap. Results are
    the best `top_k` distinct codewords as (regret, codeword int), the same set as best-first search.

    Depth-first order finds good codewords late, and until it does the bound is loose. So a first pass
    with at most `warm` flips (cheap) seeds the bound before the deep pass.
    """
    b = _Basis(G, y)
    idx = sorted(range(b.K), key=lambda i: (b.cost[i], i))
    kept = {}
    nodes = 0

    def worst():
        if len(kept) < top_k:
            return math.inf
        return sorted(kept.values())[top_k - 1]

    def visit(cw):
        nonlocal nodes
        if cw not in kept:
            nodes += 1
            kept[cw] = b.regret(cw)
            if len(kept) > 4 * top_k + 16:  # trim, keeping the best
                for c, _ in sorted(kept.items(), key=lambda kv: kv[1])[top_k:]:
                    del kept[c]

    def grow(start, cw, cost, depth, limit, scored):
        if depth == limit:
            return
        for a in range(start, b.K):
            c2 = cost + b.cost[idx[a]]
            if 2.0 * c2 > worst() + 1e-9:
                break
            w = cw ^ b.rows[idx[a]]
            if depth + 1 > scored:  # patterns up to `scored` flips were scored by the earlier pass
                visit(w)
            grow(a + 1, w, c2, depth + 1, limit, scored)

    visit(b.c0)
    done = 0
    for limit in sorted({min(warm, order), order}):
        grow(0, b.c0, 0.0, 0, limit, done)
        done = limit
    out = sorted(((r, c) for c, r in kept.items()), key=lambda t: t[0])[:top_k]
    return out, nodes


def count_within(G, y, order, regret):
    """Patterns of at most `order` flips whose regret bound 2 * cost is at most `regret`: the least any
    exact search must score once it knows the answer's regret (best-first search scores about this many)."""
    b = _Basis(G, y)
    cost = sorted(b.cost)
    n = 0

    def grow(start, c, depth):
        nonlocal n
        if depth == order:
            return
        for a in range(start, b.K):
            c2 = c + cost[a]
            if 2.0 * c2 > regret + 1e-9:
                break
            n += 1
            grow(a + 1, c2, depth + 1)

    grow(0, 0.0, 0)
    return n + 1


def patterns(K, order):
    """Flip patterns of at most `order` of K basis bits."""
    return sum(math.comb(K, j) for j in range(order + 1))


def int_bits(cw, m):
    """Bits of a codeword integer (bit j = column j) as a 0/1 array."""
    return np.array([(cw >> j) & 1 for j in range(m)], dtype=np.uint8)
