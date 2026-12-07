"""Regret-sorted ordered statistics decoding (user-supplied method, t2_original.py), for every symbol size.

`decode_np` is t2_original.decode_osd with the 10x10 constants (24 x 64 generator, 3 + 5 codewords) read from a
generator matrix instead. Same steps: sort the bits by |LLR|, eliminate the generator to a most-reliable basis,
enumerate flip patterns of up to `order` basis bits sorted by total flip cost (stable), re-encode each, score by
the regret sum|y| - sum(sign*y) over every bit, keep the distinct codewords, return the best `top_k`.
Ties: patterns are sorted by cost with Python's stable sort over (order, lexicographic combination), and
equal-regret codewords keep that order; the Rust version reproduces both.

Boosts (docs/boosts.md) change the ranking key from raw regret to adjusted regret, raw minus twice a boost in
nats. A per-codeword table is applied to every pattern inside the enumeration; a `final` callable is applied to
the retained candidates.
"""
import itertools
import math

import numpy as np


def _basis(llr, Gb, order):
    """Validate, sort by reliability, eliminate: (K, m, G_sys, full_perm, hard_sys, y_sys, rel_sys)."""
    Gb = np.asarray(Gb, dtype=np.uint8)
    K, m = Gb.shape
    y = np.asarray(llr, dtype=np.float64).reshape(m)
    if not 0 < K <= m or m % 8 or not np.isin(Gb, [0, 1]).all():
        raise ValueError("generator must be a nonempty binary matrix with whole bytes")
    if not np.isfinite(y).all():
        raise ValueError("LLRs must be finite; use zero for unseen modules")
    if not 0 <= order <= 4:
        raise ValueError("order must be 0..4")
    reliabilities = np.abs(y)
    hard_bits = (y < 0).astype(np.uint8)
    perm = np.argsort(-reliabilities, kind="stable")
    y_perm, hard_perm, rel_perm = y[perm], hard_bits[perm], reliabilities[perm]
    G_perm = Gb[:, perm].astype(np.uint8).copy()
    basis_cols, pivot_row = [], 0
    for col in range(m):
        if pivot_row == K: break
        ones = np.where(G_perm[pivot_row:, col] == 1)[0]
        if len(ones) == 0: continue
        r = pivot_row + int(ones[0])
        if r != pivot_row: G_perm[[pivot_row, r]] = G_perm[[r, pivot_row]]
        for other_r in range(K):
            if other_r != pivot_row and G_perm[other_r, col] == 1: G_perm[other_r] ^= G_perm[pivot_row]
        basis_cols.append(col); pivot_row += 1
    if pivot_row != K:
        raise ValueError("generator must have full row rank")
    non_basis = [c for c in range(m) if c not in set(basis_cols)]
    col_order = basis_cols + non_basis
    G_sys = G_perm[:, col_order]
    full_perm = perm[col_order]
    hard_sys, y_sys, rel_sys = hard_perm[col_order], y_perm[col_order], rel_perm[col_order]
    return K, m, G_sys, full_perm, hard_sys, y_sys, rel_sys


class Candidate(tuple):
    """A ranked codeword. Unpacks as the `(regret, codeword)` pair that `decode` returns.

    `regret` is the raw regret, twice the weighted disagreement in nats, from the image alone. `rank` is the
    adjusted regret the list is sorted by: raw regret minus twice the boosts. With no boost they are equal.
    `rank` is an attribute, not a third unpacked item, so code that unpacks pairs keeps working.
    """
    def __new__(cls, regret, codeword, rank=None):
        self = tuple.__new__(cls, (regret, codeword))
        self.rank = regret if rank is None else rank
        return self

    regret = property(lambda self: self[0])
    codeword = property(lambda self: self[1])

    def __repr__(self):
        return f"Candidate(regret={self[0]!r}, codeword={self[1]!r}, rank={self.rank!r})"

    def __reduce__(self):
        return (Candidate, (self[0], self[1], self.rank))


# Patterns kept before `final` sees them, as a multiple of top_k, and how fast the pool grows when the
# result cannot yet be proved. See docs/boosts.md.
POOL_FACTOR, POOL_MIN, POOL_GROWTH = 4, 32, 8


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _table(codeword_boost, nd):
    """Per-codeword boost as an (nd, 256) float64 array, or None. A callable is tabulated once as
    `codeword_boost(index, byte)` for index in range(nd), byte in range(256)."""
    if codeword_boost is None:
        return None
    if callable(codeword_boost):
        tab = np.empty((nd, 256))
        for i in range(nd):
            for v in range(256):
                tab[i, v] = _number("codeword boost", codeword_boost(i, v))
        return tab
    try:
        tab = np.asarray(codeword_boost, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("codeword boost must be a number table or a callable") from None
    if tab.shape != (nd, 256):
        raise ValueError(f"codeword boost table must have shape ({nd}, 256), one row per data codeword")
    if not np.isfinite(tab).all():
        raise ValueError("codeword boost values must be finite")
    return np.ascontiguousarray(tab)


def _final_args(sp, final, max_final_boost):
    if final is None:
        if max_final_boost is not None:
            raise ValueError("max_final_boost needs a final callable")
        return None
    if not callable(final):
        raise ValueError("final must be callable")
    if sp is None:
        raise ValueError("a final callable needs the symbol spec (sp=...) to decode text")
    return None if max_final_boost is None else _number("max_final_boost", max_final_boost)


def _bmax(tab):
    return 0.0 if tab is None else float(tab.max(axis=1).sum())


def _final_scores(cands, ties, sp, final, fmax, cache):
    """Apply `final` to each candidate. -> [(Candidate with the final rank, tie key)], sorted by the key.

    `final(text)` is called only when the data codewords decode to ASCII-mode text; otherwise the final
    boost is 0. A NaN or infinite result raises ValueError, and so does one above a declared maximum.
    """
    out = []
    for c, t in zip(cands, ties):
        f = cache.get(c.codeword)
        if f is None:
            text = sp.text_of(list(c.codeword[:sp.nd]))
            f = 0.0 if text is None else _number("final boost", final(text))
            if fmax is not None and f > fmax:
                raise ValueError(f"final returned {f}, above max_final_boost={fmax}")
            cache[c.codeword] = f
        out.append((Candidate(c.regret, c.codeword, c.rank - 2.0 * f), t))
    out.sort(key=lambda e: (round(e[0].rank, 9),) + tuple(e[1]))
    return out


def _final_loop(run, top_k, total, sp, final, fmax):
    """Apply `final` and prove the answer. `run(pool)` returns (cands, ties, examined, complete), the best
    `pool` candidates by table-adjusted rank. Candidate X outside the pool has table rank at least the pool's
    worst, so its final rank is at least that minus twice the largest final boost. The answer is proved
    when the k-th final rank is below that floor; otherwise the pool grows. With no declared maximum the pool
    is every pattern. -> (final-ranked [(Candidate, tie)], examined, proved, last run info)."""
    pool = total if fmax is None else min(total, max(POOL_FACTOR * top_k, POOL_MIN))
    cache, examined = {}, 0
    while True:
        cands, ties, n, complete = run(pool)
        examined += n
        scored = _final_scores(cands, ties, sp, final, fmax, cache)
        exhausted = len(cands) < pool or pool >= total
        proved = complete and (exhausted or (
            fmax is not None and len(scored) >= top_k
            and scored[top_k - 1][0].rank + 1e-8 < cands[-1].rank - 2.0 * fmax))
        if proved or not complete:
            return scored[:top_k], examined, proved, (cands, n)
        pool = min(total, pool * POOL_GROWTH)


def _patterns(K, order):
    return sum(math.comb(K, j) for j in range(order + 1))


def decode_np(llr, Gb, order=3, top_k=5, *, sp=None, codeword_boost=None, final=None, max_final_boost=None):
    """llr: (m,) positive = white = bit 0. Gb: (K, m) generator over GF(2). -> [Candidate(regret, codeword)].

    `codeword_boost` (None, an (nd, 256) table, or a callable `(index, byte) -> nats`) and `final` (a callable
    `text -> nats`, which needs `sp`) rank by adjusted regret; see docs/boosts.md. This reference scores every
    pattern and applies `final` to every distinct codeword, so `max_final_boost` is only checked, not used.
    """
    if top_k < 1:
        raise ValueError("order must be 0..4 and top_k must be positive")
    K, m, G_sys, full_perm, hard_sys, y_sys, rel_sys = _basis(llr, Gb, order)
    if K % 8:
        raise ValueError("generator rows must be whole data codewords")
    nd = K // 8
    tab = _table(codeword_boost, nd)
    fmax = _final_args(sp, final, max_final_boost)
    if sp is not None and sp.nd != nd:
        raise ValueError("sp does not match the generator")
    max_possible_score = float(np.sum(np.abs(y_sys)))
    patterns = []
    for o in range(order + 1):
        for comb in itertools.combinations(range(K), o):
            patterns.append((float(np.sum(rel_sys[list(comb)])), comb))
    patterns.sort(key=lambda item: item[0])
    results, seen = [], set()
    nc = m // 8
    for cost, comb in patterns:
        info = hard_sys[:K].copy()
        if comb: info[list(comb)] ^= 1
        cw_sys = (info @ G_sys) & 1
        signs = np.where(cw_sys == 0, 1.0, -1.0)
        regret = max_possible_score - float(np.dot(signs, y_sys))
        cw_orig = np.zeros(m, dtype=np.uint8); cw_orig[full_perm] = cw_sys
        cw = tuple(int(np.packbits(cw_orig[i * 8:(i + 1) * 8])[0]) for i in range(nc))
        if cw not in seen:
            rank = regret if tab is None else regret - 2.0 * float(tab[np.arange(nd), cw[:nd]].sum())
            seen.add(cw); results.append((Candidate(regret, cw, rank), (cost, len(comb), comb)))
    # Ignore sub-nanonat summation noise when deciding which candidates tie.
    if final is not None:
        results = _final_scores([c for c, _ in results], [t for _, t in results], sp, final, fmax, {})
    else:
        results.sort(key=lambda item: round(item[0].rank, 9))
    return [c for c, _ in results[:top_k]]


def llr_of(sp, view):
    """Gather a signed-evidence grid into codeword-major order; no conversion."""
    from .evidence import validate

    view = validate(view)
    if view.shape != (sp.size, sp.size):
        raise ValueError("view shape must match the symbol size")
    return np.ascontiguousarray(view[sp.cells[:, :, 0], sp.cells[:, :, 1]].reshape(-1))


def regret_of(y, cw_bits):
    """Regret of one codeword (bits 0/1, (m,)) against LLRs y: 2 * sum |y| over the bits where they disagree."""
    return float(2.0 * np.abs(y)[(y < 0).astype(np.uint8) != cw_bits].sum())


def bits_of(cws):
    return np.array([(c >> (7 - j)) & 1 for c in cws for j in range(8)], dtype=np.uint8)


_GB = {}
def gb_of(sp):
    return _GB.setdefault(sp.size, np.ascontiguousarray(sp.generator_bits, dtype=np.uint8))


def _ties(arr):
    return [(float(t[0]), int(t[1]), tuple(int(p) for p in t[2:2 + int(t[1])])) for t in arr]


class Matches(list):
    """The candidates `decode` returned, best first. `capped` is True when `limit` cut the list short: more
    codewords lay inside the margin than were kept, so the list is a best-`limit`, not everything inside."""
    capped = False


def decode(sp, y, max_order=6, margin=10.0, limit=1000, threads=1, *, known=None, codeword_boost=None,
           final=None, max_final_boost=None):
    """Rust decoding: every codeword within `margin` nats of the best, best first -> (Matches, patterns examined).

    The search takes flip patterns of the most reliable bits cheapest first, up to `max_order` flips, and stops
    when no later pattern can come within `margin` of the best found. A list of one means a clear winner; a long
    list is ambiguity, and the caller can check whether a codeword it expects is among them. The worst case is
    C(K, <= max_order) patterns (K = 8 * nd; 190,051 at 10x10, order 6, about 60 ms), reached when many bits
    tie, as hidden modules do. A smaller `margin` or `max_order` stops sooner; at most `limit` are kept
    (`Matches.capped`). `margin=None` returns the best `limit` whatever their gap, as `decode_np` does.

    `known` maps data-bit indices (0 to 8*nd - 1, codeword-major, most significant bit first) to the value
    the label fixes there: `{0: 1, 8: 1, 16: 1}` for three digit-pair bytes. The search then runs on the
    code with those bits fixed, which has `8*nd - len(known)` free bits, so the worst case is
    `C(K', <= max_order)` instead of `C(K, <= max_order)` (digit pairs 82,160 instead of 190,051 at 10x10,
    single digits 2,510). A codeword that breaks a known bit cannot be returned. It cannot be combined with
    `codeword_boost` or `final` yet.

    `Candidate.regret` is twice the nat distance from the evidence, and `margin` is in nats, so the window in
    regret units is `2 * margin`. Boosts (see docs/boosts.md) shift the ranking key: a table is applied to every
    pattern inside the search; `final` is applied to the pool, which is every pattern unless `max_final_boost`
    (the largest `final` can return, at least 0) is given, when it is the window widened by that.
    """
    from . import _native as rs

    if not 0 <= max_order <= 6 or limit < 1 or threads < 1:
        raise ValueError("max_order must be 0..6; limit and threads must be positive")
    if margin is not None:
        margin = _number("margin", margin)
        if margin < 0:
            raise ValueError("margin must be nonnegative")
    tab = _table(codeword_boost, sp.nd)
    fmax = _final_args(sp, final, max_final_boost)
    if fmax is not None and fmax < 0:
        raise ValueError("max_final_boost must be at least 0")
    yy = np.ascontiguousarray(y, dtype=np.float64)
    gb, mask = gb_of(sp), None
    if known:
        if tab is not None or final is not None:
            raise ValueError("known bits cannot be combined with a boost or final yet")
        if any(not (isinstance(j, int) and 0 <= j < 8 * sp.nd) or v not in (0, 1) for j, v in known.items()):
            raise ValueError("known maps data-bit indices to 0 or 1")
        keep = [i for i in range(gb.shape[0]) if i not in known]
        if not keep:
            raise ValueError("known fixes every data bit")
        w = np.zeros(gb.shape[1], dtype=np.uint8)
        for j, v in known.items():
            if v:
                w ^= gb[j]
        gb = np.ascontiguousarray(gb[keep])
        yy = np.where(w == 1, -yy, yy)  # the regret of c' against this equals that of w ^ c' against y
        mask = np.packbits(w)
    total = _patterns(gb.shape[0], max_order)

    def run(pool, window):
        r, c, n, rk, ties, capped = rs.regret_decode(yy, gb, max_order, pool, threads, window, tab)
        if mask is not None:
            c = c ^ mask
        cands = [Candidate(float(a), tuple(int(x) for x in b), float(k)) for a, b, k in zip(r, c, rk)]
        return cands, _ties(ties), n, bool(capped)

    out = Matches()
    if margin is None:
        if final is None:
            cands, _, n, _ = run(limit, None)
        else:
            scored, n, _, _ = _final_loop(lambda pool: run(pool, None)[:3] + (True,), limit, total, sp, final, fmax)
            cands = [c for c, _ in scored]
        out.extend(cands)
        return out, n
    window = 2.0 * margin
    if final is None:
        cands, _, n, out.capped = run(limit, window)
        out.extend(cands)
        return out, n
    if fmax is None:
        cands, ties, n, _ = run(total, None)
    else:
        cands, ties, n, out.capped = run(min(total, max(POOL_FACTOR * limit, POOL_MIN)), window + 2.0 * fmax)
    scored = _final_scores(cands, ties, sp, final, fmax, {})
    lim = scored[0][0].rank + window + 1e-9
    kept = [c for c, _ in scored if c.rank <= lim]
    out.capped = out.capped or len(kept) > limit
    out.extend(kept[:limit])
    return out, n


def locate(sp, y, cw, cap=20_000_000):
    """(flips, patterns before cw in order-by-order enumeration, patterns before it in cost order or -1)."""
    from . import _native as rs
    return rs.regret_locate(np.ascontiguousarray(y, dtype=np.float64), gb_of(sp), bits_of(cw), cap)
