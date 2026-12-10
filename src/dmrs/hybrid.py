"""Chase-II beside regret-OSD: an errors-and-erasures Reed-Solomon decoder run on flipped copies of the read.

Regret-OSD fails when too many of its most reliable basis bits are wrong. A Reed-Solomon decoder fails for a
different reason: it needs erasures + 2 * errors <= parity bytes. Fossorier and Lin (IEEE Trans. Inf. Theory
43(5), 1667-1672, 1997, section II) run both side by side and keep the codeword with the better cost, because
the failures are different cases. `chase` is the algebraic half; `hybrid` merges its codewords with OSD's and
ranks them all by raw regret. See docs/hybrid.md.

The Berlekamp-Massey routines (`bm`, `rs_decode` and the polynomial helpers) are adapted from
docs/vision/datamatrix/berlekamp-massey/dd.py of the earlier screw-sorter work, where they were measured as a
stand-alone reader; here they are called once per flip pattern, with the codeword length and parity count
taken from the spec.
"""

import itertools

import numpy as np

from .symbol import EXP, inv, mul


# ---- polynomials over GF(256), lowest degree first ----

def _padd(a, b):
    r = [0] * max(len(a), len(b))
    for i, x in enumerate(a):
        r[i] ^= x
    for i, x in enumerate(b):
        r[i] ^= x
    return r


def _pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] ^= mul(x, y)
    return r


def _peval(p, x):
    y = 0
    for c in reversed(p):
        y = mul(y, x) ^ c
    return y


def syndromes(c, ne):
    """S_i = c(alpha^i), i = 1..ne, c highest-degree symbol first."""
    out = []
    for i in range(1, ne + 1):
        a, y = int(EXP[i]), 0
        for cj in c:
            y = mul(y, a) ^ int(cj)
        out.append(y)
    return out


def bm(s):
    """Berlekamp-Massey: the shortest feedback polynomial C of the sequence s, and its length L."""
    C, B, L, m, b = [1], [1], 0, 1, 1
    for n in range(len(s)):
        d = s[n]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= mul(C[i], s[n - i])
        if d == 0:
            m += 1
            continue
        sh = [0] * m + [mul(mul(d, inv(b)), x) for x in B]
        if 2 * L <= n:
            T = C[:]
            C = _padd(C, sh)
            L, B, b, m = n + 1 - L, T, d, 1
        else:
            C = _padd(C, sh)
            m += 1
    return C, L


def rs_decode(c, ne, erased=()):
    """c: n symbols (erased ones arbitrary); erased: their indices. -> (corrected, error count) or None.

    Succeeds only if erasures + 2 * errors <= ne and the result has zero syndromes.
    """
    n, e = len(c), len(erased)
    if e > ne:
        return None
    Sy = syndromes(c, ne)
    if not any(Sy) and e == 0:
        return list(c), 0
    G = [1]
    for j in erased:
        G = _pmul(G, [1, int(EXP[n - 1 - j])])
    T = _pmul(Sy, G)[:ne]
    T += [0] * (ne - len(T))
    Cerr, L = bm(T[e:])
    if 2 * L > ne - e:
        return None
    Lam = _pmul(G, Cerr)
    locs = [j for j in range(n) if _peval(Lam, int(EXP[(255 - (n - 1 - j)) % 255])) == 0]
    if len(locs) != e + L:
        return None
    Om = _pmul(Sy, Lam)[:ne]
    dLam = [Lam[i] if i % 2 == 1 else 0 for i in range(1, len(Lam))]
    out = list(c)
    for j in locs:
        xi = int(EXP[(255 - (n - 1 - j)) % 255])
        den = _peval(dLam, xi)
        if den == 0:
            return None
        out[j] ^= mul(_peval(Om, xi), inv(den))
    if any(syndromes(out, ne)):
        return None
    return out, len(locs) - e


# ---- Chase-II over the module bits ----

def _bytes_of(bits):
    return [int(v) for v in np.packbits(bits.reshape(-1, 8), axis=1)[:, 0]]


def chase(sp, y, p=4, unit="bit"):
    """Chase-II with erasures. -> (candidates, info); candidates are [(regret, codeword tuple)], best first.

    y: module LLRs in codeword-major order (positive = black = 1, zero = hidden). Bytes with a hidden
    module are erasures, since a hidden module gives no second-best value and a partly hidden byte cannot be
    trusted. Of the bytes left, the `p` least reliable are chosen and every flip pattern of them is decoded: `unit="bit"` takes the p weakest visible bits, so a byte may supply
    several; `unit="byte"` takes the p bytes with the weakest bit and flips that bit, the byte's
    second most likely value. 2**p patterns, each one errors-and-erasures decode.
    info["erasures"] counts erased bytes; info["usable"] says whether erasures leave any error budget
    to decode (erasures <= parity bytes); info["decoded"] counts patterns that decoded.
    """
    nc, ne = sp.nc, sp.ne
    y = np.asarray(y, dtype=np.float64).reshape(nc, 8)
    mag = np.abs(y)
    hard = (y > 0).astype(np.uint8)
    hidden = mag == 0
    erased_mask = hidden.any(axis=1)
    erased = [int(k) for k in np.flatnonzero(erased_mask)]
    info = {"erasures": len(erased), "usable": len(erased) <= ne, "decoded": 0, "patterns": 0}
    if not info["usable"]:
        return [], info
    live = ~erased_mask
    if unit == "bit":
        pos = [(k, b) for k in np.flatnonzero(live) for b in range(8) if mag[k, b] > 0]
        pos.sort(key=lambda kb: mag[kb])  # stable: ties keep codeword-major order
    elif unit == "byte":
        weakest = [(float(mag[k][mag[k] > 0].min()), int(k)) for k in np.flatnonzero(live) if (mag[k] > 0).any()]
        weakest.sort()
        pos = [(k, int(np.argmin(np.where(mag[k] > 0, mag[k], np.inf)))) for _, k in weakest]
    else:
        raise ValueError("unit must be 'bit' or 'byte'")
    pos = pos[:p]
    total = np.abs(y).sum()
    base = hard.copy()
    seen, out = set(), []
    for flips in itertools.product((0, 1), repeat=len(pos)):
        info["patterns"] += 1
        bits = base.copy()
        for f, (k, b) in zip(flips, pos):
            bits[k, b] ^= f
        res = rs_decode(_bytes_of(bits), ne, erased)
        if res is None:
            continue
        info["decoded"] += 1
        cw = tuple(res[0])
        if cw not in seen:
            seen.add(cw)
            cbits = np.unpackbits(np.array(cw, dtype=np.uint8)).reshape(nc, 8)
            out.append((float(2.0 * mag[cbits != hard].sum()), cw))
    out.sort(key=lambda rc: rc[0])
    return out, info


def hybrid(osd, chased, top_k=2):
    """Merge OSD's `[(regret, codeword)]` with Chase's and rank all of them by raw regret.

    A codeword both halves found counts once. Equal regrets keep OSD first.
    """
    seen, merged = set(), []
    for r, cw in itertools.chain(((c[0], tuple(c[1])) for c in osd), chased):
        if cw not in seen:
            seen.add(cw)
            merged.append((r, cw))
    merged.sort(key=lambda rc: round(rc[0], 9))
    return merged[:top_k]
