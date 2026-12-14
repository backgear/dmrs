"""Soft-decision QR decoding from module evidence (no image work, no locating).

Input is a grid of signed evidence per module: positive for black, negative for white,
zero for unknown (same convention as dmrs). Decoding has two stages:

  1. Format info: 15-bit BCH word, stored twice. Score all 32 valid words against both
     copies (cost = sum of |evidence| on disagreeing modules). Keep the best few as
     (EC level, mask) hypotheses.
  2. Data: for each hypothesis, unmask, split into interleaved RS blocks, and decode
     each block over GF(256) with errors-and-erasures Berlekamp-Massey. Candidate
     erasure sets come from symbol reliability (GMD / Chase-style). Among candidates
     that are valid codewords, take the one with least evidence disagreement.

The invariant for acceptance is "valid RS codeword in every block", not "plausible
text". Wrong accepts are counted separately from failures.

Cost: with hard +-1 evidence every known byte has the same reliability, so ranking
symbols gains nothing beyond the known erasures. Soft ranking only matters when
evidence has magnitude; `--awgn` supplies that.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

# ---------------------------------------------------------------- GF(256), poly 0x11D
EXP = [0] * 512
LOG = [0] * 256
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]


def gmul(a, b):
    return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]


def ginv(a):
    return EXP[255 - LOG[a]]


def pmul(a, b):
    """Multiply ascending polynomials."""
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= EXP[LOG[x] + LOG[y]]
    return out


def peval(p, x):
    """Evaluate ascending polynomial at x."""
    acc = 0
    for c in reversed(p):
        acc = gmul(acc, x) ^ c
    return acc


def syndromes(cw, nsym):
    n = len(cw)
    out = []
    for j in range(nsym):
        s = 0
        for c in cw:  # Horner, highest degree first
            s = gmul(s, EXP[j]) ^ c
        out.append(s)
    return out


def berlekamp_massey(s):
    C, B, L, m, b = [1], [1], 0, 1, 1
    for n in range(len(s)):
        d = s[n]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= gmul(C[i], s[n - i])
        if d == 0:
            m += 1
            continue
        coef = gmul(d, ginv(b))
        T = C[:]
        need = m + len(B)
        if len(C) < need:
            C = C + [0] * (need - len(C))
        for i, x in enumerate(B):
            C[i + m] ^= gmul(coef, x)
        if 2 * L <= n:
            L, B, b, m = n + 1 - L, T, d, 1
        else:
            m += 1
    return C[:L + 1] + [0] * max(0, L + 1 - len(C)), L


def rs_decode(cw, nsym, erasures=()):
    """Errors-and-erasures decode. Returns the corrected codeword or None."""
    n = len(cw)
    e = len(erasures)
    if e > nsym:
        return None
    S = syndromes(cw, nsym)
    if not any(S):
        return list(cw)
    gamma = [1]
    for i in erasures:
        gamma = pmul(gamma, [1, EXP[n - 1 - i]])
    T = pmul(S, gamma)[:nsym]
    sigma, v = berlekamp_massey(T[e:])
    if 2 * v + e > nsym:
        return None
    lam = pmul(sigma, gamma)
    while len(lam) > 1 and lam[-1] == 0:
        lam.pop()
    deg = len(lam) - 1
    pos = [i for i in range(n) if peval(lam, EXP[(255 - (n - 1 - i)) % 255]) == 0]
    if len(pos) != deg:
        return None
    omega = pmul(S, lam)[:nsym]
    dlam = [lam[k + 1] if k % 2 == 0 else 0 for k in range(len(lam) - 1)] or [0]
    out = list(cw)
    for i in pos:
        X = EXP[n - 1 - i]
        Xi = ginv(X)
        den = peval(dlam, Xi)
        if den == 0:
            return None
        out[i] ^= gmul(X, gmul(peval(omega, Xi), ginv(den)))
    return out if not any(syndromes(out, nsym)) else None


def rs_encode(data, nsym):
    gen = [1]
    for j in range(nsym):
        gen = pmul(gen, [EXP[j], 1])  # ascending: (x + a^j)
    gen = gen[::-1]  # highest first
    rem = list(data) + [0] * nsym
    for i in range(len(data)):
        c = rem[i]
        if c:
            for j in range(1, len(gen)):
                rem[i + j] ^= gmul(gen[j], c)
    return list(data) + rem[len(data):]


# ---------------------------------------------------------------- QR layout, v1-6
EC_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}
BLOCKS = {  # version -> level -> (ec per block, data bytes per block)
    1: {"L": (7, [19]), "M": (10, [16]), "Q": (13, [13]), "H": (17, [9])},
    2: {"L": (10, [34]), "M": (16, [28]), "Q": (22, [22]), "H": (28, [16])},
    3: {"L": (15, [55]), "M": (26, [44]), "Q": (18, [17] * 2), "H": (22, [13] * 2)},
    4: {"L": (20, [80]), "M": (18, [32] * 2), "Q": (26, [24] * 2), "H": (16, [9] * 4)},
    5: {"L": (26, [108]), "M": (24, [43] * 2), "Q": (18, [15, 15, 16, 16]),
        "H": (22, [11, 11, 12, 12])},
    6: {"L": (18, [68] * 2), "M": (16, [27] * 4), "Q": (24, [19] * 4), "H": (28, [15] * 4)},
}
# Versions 7-12 as (parity per block, blocks). Found by searching for the split under which every
# deinterleaved block of a zxing-generated symbol is a valid RS codeword; short blocks come first.
_SPLITS = {7: {"L": (20, 2), "M": (18, 4), "Q": (18, 6), "H": (26, 5)},
           8: {"L": (24, 2), "M": (22, 4), "Q": (22, 6), "H": (26, 6)},
           9: {"L": (30, 2), "M": (22, 5), "Q": (20, 8), "H": (24, 8)},
           10: {"L": (18, 4), "M": (26, 5), "Q": (24, 8), "H": (28, 8)},
           11: {"L": (20, 4), "M": (30, 5), "Q": (28, 8), "H": (24, 11)},
           12: {"L": (24, 4), "M": (22, 8), "Q": (26, 10), "H": (28, 11)}}
_TOTAL = {7: 196, 8: 242, 9: 292, 10: 346, 11: 404, 12: 466}
for _v, _levels in _SPLITS.items():
    BLOCKS[_v] = {}
    for _lv, (_ec, _nb) in _levels.items():
        _data = _TOTAL[_v] - _nb * _ec
        BLOCKS[_v][_lv] = (_ec, [_data // _nb] * (_nb - _data % _nb) + [_data // _nb + 1] * (_data % _nb))
MASKS = [
    lambda i, j: (i + j) % 2 == 0,
    lambda i, j: i % 2 == 0,
    lambda i, j: j % 3 == 0,
    lambda i, j: (i + j) % 3 == 0,
    lambda i, j: (i // 2 + j // 3) % 2 == 0,
    lambda i, j: (i * j) % 2 + (i * j) % 3 == 0,
    lambda i, j: ((i * j) % 2 + (i * j) % 3) % 2 == 0,
    lambda i, j: ((i + j) % 2 + (i * j) % 3) % 2 == 0,
]


def format_word(level, mask):
    d = (EC_BITS[level] << 3) | mask
    rem = d << 10
    for i in range(14, 9, -1):
        if rem >> i & 1:
            rem ^= 0x537 << (i - 10)
    return ((d << 10) | rem) ^ 0x5412


FORMATS = [(lv, m, format_word(lv, m)) for lv in "LMQH" for m in range(8)]


def alignment_positions(version):
    """Alignment pattern center coordinates along one axis (ISO/IEC 18004 annex E)."""
    if version == 1:
        return []
    n = 17 + 4 * version
    k = version // 7 + 2
    step = (version * 8 + k * 3 + 5) // (k * 4 - 4) * 2
    return [6] + [n - 7 - (k - 2 - i) * step for i in range(k - 1)]


class Layout:
    def __init__(self, version):
        n = self.size = 17 + 4 * version
        self.version = version
        func = np.zeros((n, n), bool)
        func[:9, :9] = func[:9, n - 8:] = func[n - 8:, :9] = True
        func[6, :] = func[:, 6] = True
        pos = alignment_positions(version)
        self.alignment = [(a, b) for a in pos for b in pos
                          if not (a == 6 and b == 6 or a == 6 and b == pos[-1] or a == pos[-1] and b == 6)]
        for a, b in self.alignment:
            func[a - 2:a + 3, b - 2:b + 3] = True
        if version >= 7:  # two 6x3 version-info blocks
            func[0:6, n - 11:n - 8] = func[n - 11:n - 8, 0:6] = True
        self.func = func
        self.fmt1 = [(i, 8) if i < 6 else (7, 8) if i == 6 else (8, 8) if i == 7
                     else (8, 7) if i == 8 else (8, 14 - i) for i in range(15)]
        self.fmt2 = [(8, n - 1 - i) if i < 8 else (n - 15 + i, 8) for i in range(15)]
        order, col, up = [], n - 1, True
        while col > 0:
            if col == 6:
                col = 5
            for r in (range(n - 1, -1, -1) if up else range(n)):
                for c in (col, col - 1):
                    if not func[r, c]:
                        order.append((r, c))
            up, col = not up, col - 2
        self.order = np.array(order)
        self.ncw = len(order) // 8
        self.rr, self.cc = self.order[:, 0], self.order[:, 1]
        self.masks = [np.array([MASKS[m](r, c) for r, c in order]) for m in range(8)]
        self.plans = {lv: self._plan(lv) for lv in "LMQH"}

    def _plan(self, level):
        ec, dl = BLOCKS[self.version][level]
        nb = len(dl)
        idx = [[] for _ in range(nb)]
        pos = 0
        for i in range(max(dl)):
            for b in range(nb):
                if i < dl[b]:
                    idx[b].append(pos)
                    pos += 1
        for i in range(ec):
            for b in range(nb):
                idx[b].append(pos)
                pos += 1
        assert pos == self.ncw, (self.version, level, pos, self.ncw)
        return ec, dl, idx


LAYOUTS = {v: Layout(v) for v in BLOCKS}



# ---------------------------------------------------------------- format info
def format_costs(lay, ev):
    """Disagreement cost of each of the 32 valid format words, both copies summed."""
    out = []
    for lv, m, w in FORMATS:
        cost = 0.0
        for cells in (lay.fmt1, lay.fmt2):
            for i, (r, c) in enumerate(cells):
                l = ev[r, c]
                if l != 0 and (l > 0) != bool(w >> i & 1):
                    cost += abs(l)
        out.append((cost, lv, m))
    return sorted(out)


# ---------------------------------------------------------------- soft block decode
def bit_cost(cw, llr):
    bits = np.unpackbits(np.array(cw, np.uint8)).reshape(-1, 8)
    wrong = (bits == 1) != (llr > 0)
    return float(np.abs(llr)[wrong & (llr != 0)].sum())


BUDGET = 300_000  # most flip patterns a native block search may visit
MARGIN = 3  # symbols of agreement required beyond the information set


def decode_block(llr, nsym, chase=4, step=1):
    """llr: (n, 8) bit evidence, MSB first. Returns (codeword, cost) or None."""
    n = len(llr)
    hard = [int("".join("1" if x > 0 else "0" for x in row), 2) for row in llr]
    rel = np.abs(llr).sum(axis=1)
    mand = [i for i in range(n) if (llr[i] == 0).any()]
    mand_set = set(mand)
    if len(mand) > nsym:
        return None
    free = sorted((i for i in range(n) if i not in set(mand)), key=lambda i: (rel[i], i))
    head, tail = free[:chase], free[chase:]
    seen, best = set(), None
    for r in range(len(head) + 1):
        for sub in itertools.combinations(head, r):
            base = len(mand) + len(sub)
            if base > nsym:
                continue
            for k in range(0, min(len(tail), nsym - base) + 1, step):
                er = frozenset(mand) | frozenset(sub) | frozenset(tail[:k])
                if er in seen:
                    continue
                seen.add(er)
                cw = rs_decode(hard, nsym, sorted(er))
                if cw is None:
                    continue
                # Erasing `nsym` symbols always yields some codeword. Accept only if
                # it agrees with the evidence on MARGIN symbols more than it must.
                changed = sum(1 for i in range(n) if cw[i] != hard[i] and i not in mand_set)
                if changed > nsym - len(mand) - MARGIN:
                    continue
                c = bit_cost(cw, llr)
                if best is None or c < best[1]:
                    best = (cw, c)
    return best


# ---------------------------------------------------------------- binary-image OSD
_GEN = {}


def generator(k, nsym):
    """GF(2) generator of the binary image: row 8j+b encodes byte j = 1 << (7 - b).

    RS encoding is additive over GF(256), hence linear over GF(2), so unit bit vectors
    span the code. Columns are the 8(k+nsym) codeword bits, MSB first per byte.
    """
    if (k, nsym) not in _GEN:
        rows = []
        for j in range(k):
            for b in range(8):
                data = [0] * k
                data[j] = 1 << (7 - b)
                rows.append(np.unpackbits(np.array(rs_encode(data, nsym), np.uint8)))
        _GEN[(k, nsym)] = np.array(rows, np.uint8)
    return _GEN[(k, nsym)]


def _log2_ball(n, d):
    """log2 of the number of binary words within distance d of a point in n bits."""
    from math import comb, log2
    return log2(sum(comb(n, i) for i in range(d + 1)))


def osd_block(llr, k, nsym, order=2, tries=1, rng=None, accept=-16):
    """Ordered-statistics decode of one block at the bit level. Returns (cw, cost)."""
    rng = rng or np.random.default_rng(0)
    flat = llr.reshape(-1)
    K, N = 8 * k, flat.size
    known = flat != 0
    nk = int(known.sum())
    if nk < K + 8:
        return None
    hard = (flat > 0).astype(np.uint8)
    G = generator(k, nsym)
    best = None
    for t in range(tries):
        # Most reliable first; random jitter breaks ties, so tries sample information sets.
        key = -np.abs(flat) - (rng.random(N) * 1e-3 if t else 0)
        cols = np.argsort(key, kind="stable")
        M = G.copy()
        piv, row = [], 0
        for col in cols:
            r = row + int(np.argmax(M[row:, col]))
            if M[r, col] == 0:
                continue
            if r != row:
                M[[row, r]] = M[[r, row]]
            idx = np.nonzero(M[:, col])[0]
            idx = idx[idx != row]
            M[idx] ^= M[row]
            piv.append(col)
            row += 1
            if row == K:
                break
        piv = np.array(piv)
        u = hard[piv].copy()
        c0 = np.bitwise_xor.reduce(M[u == 1], axis=0) if u.any() else np.zeros(N, np.uint8)
        weak = np.argsort(np.abs(flat[piv]))[:min(len(piv), 20)]
        cands = [c0]
        if order >= 1:
            cands += [c0 ^ M[i] for i in weak]
        if order >= 2:
            cands += [c0 ^ M[i] ^ M[j] for a, i in enumerate(weak) for j in weak[a + 1:]]
        C = np.array(cands)
        wrong = (C == 1) != (flat > 0)
        cost = (wrong * np.abs(flat)).sum(axis=1)
        j = int(np.argmin(cost))
        if best is None or cost[j] < best[1]:
            best = (C[j], float(cost[j]), int((wrong[j] & known).sum()))
    c, cost, d = best
    if _log2_ball(nk, d) + K - nk > accept:
        return None
    return np.packbits(c).tolist(), cost


def native_block(llr, k, nsym, order=3, accept=-16):
    """Best codeword from the repo's native regret-sorted OSD, on the block's binary image.

    The search always returns some codeword, so accept it only if the union bound over
    all codewords says a random one is no closer (same rule as `osd_block`).
    """
    from dmrs import rust as rs

    flat = np.ascontiguousarray(llr.reshape(-1), dtype=np.float64)
    K = 8 * k
    known = flat != 0
    nk = int(known.sum())
    if nk < K + 8:
        return None
    # A failing block cannot trigger the stopping rule, so it visits every pattern up to
    # `order`. Cap the order so that count stays near BUDGET (v6-L: order 2, not 3).
    from math import comb
    while order > 0 and sum(comb(K, i) for i in range(order + 1)) > BUDGET:
        order -= 1
    regrets, cws, *_ = rs.regret_decode(flat, generator(k, nsym), order, 1)
    cw = cws[0].tolist()
    bits = np.unpackbits(np.array(cw, np.uint8))
    d = int(((bits == 1) != (flat > 0))[known].sum())
    if _log2_ball(nk, d) + K - nk > accept:
        return None
    return cw, float(regrets[0]) / 2


def decode_symbol(version, ev, top=4, chase=4, step=1, osd=None, native=None):
    """Return (data codewords, level, mask, total cost) or None."""
    lay = LAYOUTS[version]
    fcosts = format_costs(lay, ev)[:top]
    best = None
    for fc, lv, m in fcosts:
        ec, dl, idx = lay.plans[lv]
        raw = ev[lay.rr, lay.cc] * np.where(lay.masks[m], -1.0, 1.0)
        llr = raw[:lay.ncw * 8].reshape(-1, 8)
        total, data, ok = fc, [], True
        for b in range(len(dl)):
            if native is not None:
                res = native_block(llr[idx[b]], dl[b], ec, native)
            else:
                res = decode_block(llr[idx[b]], ec, chase, step)
            if res is None and osd and native is None:
                res = osd_block(llr[idx[b]], dl[b], ec, osd[0], osd[1])
            if res is None:
                ok = False
                break
            total += res[1]
            data.append(res[0][:dl[b]])
        if ok and (best is None or total < best[3]):
            best = ([x for blk in data for x in blk], lv, m, total)
    return best


def _accepts(flat, cw, K):
    """Union-bound acceptance shared by the native paths (see `osd_block`)."""
    known = flat != 0
    nk = int(known.sum())
    bits = np.unpackbits(np.array(cw, np.uint8))
    d = int(((bits == 1) != (flat > 0))[known].sum())
    return nk >= K + 8 and _log2_ball(nk, d) + K - nk <= -16


def native_list(llr, k, nsym, order=3, top_k=20, window=20.0):
    """Regret-ordered codewords of one block within `window` regret of its best.

    Returns ([(regret, codeword bytes)], capped). Candidates that fail the acceptance
    bound are dropped, so an empty list means no plausible codeword.
    """
    from math import comb

    from dmrs import rust as rs

    flat = np.ascontiguousarray(llr.reshape(-1), dtype=np.float64)
    K = 8 * k
    while order > 0 and sum(comb(K, i) for i in range(order + 1)) > BUDGET:
        order -= 1
    regrets, cws, _, _, _, capped = rs.regret_decode(
        flat, generator(k, nsym), order, top_k, 1, window)
    out = [(float(r), c.tolist()) for r, c in zip(regrets, cws) if _accepts(flat, c.tolist(), K)]
    return out, bool(capped)


def decode_list(version, ev, top=4, order=3, margin=10.0, limit=20):
    """Regret-ordered list of whole-symbol codewords, best first.

    Blocks are independent, so a symbol's regret is the sum of its blocks' regrets plus
    twice the format-word cost, and its gap to the best is the sum of block gaps. A
    per-block window of `margin` nats therefore loses nothing inside the joint margin.
    Hypotheses (EC level, mask) are merged on one scale: all measure disagreement with the
    same module evidence. Returns (list of (regret, level, mask, data codewords), capped).
    """
    import heapq

    lay = LAYOUTS[version]
    window = 2 * margin
    found, capped = [], False
    for fc, lv, m in format_costs(lay, ev)[:top]:
        ec, dl, idx = lay.plans[lv]
        llr = (ev[lay.rr, lay.cc] * np.where(lay.masks[m], -1.0, 1.0))[:lay.ncw * 8].reshape(-1, 8)
        lists = []
        for b in range(len(dl)):
            lst, cap = native_list(llr[idx[b]], dl[b], ec, order, limit, window)
            capped |= cap
            if not lst:
                break
            lists.append(lst)
        if len(lists) < len(dl):
            continue
        base = 2 * fc + sum(l[0][0] for l in lists)
        start = (0,) * len(lists)
        heap, seen = [(base, start)], {start}
        while heap and len(found) < 4 * limit:
            tot, ix = heapq.heappop(heap)
            data = [x for blk, i in zip(lists, ix) for x in blk[i][1][:len(blk[i][1]) - ec]]
            found.append((tot, lv, m, data))
            for j in range(len(ix)):
                if ix[j] + 1 < len(lists[j]):
                    nx = ix[:j] + (ix[j] + 1,) + ix[j + 1:]
                    if nx not in seen:
                        seen.add(nx)
                        heapq.heappush(heap, (tot + lists[j][nx[j]][0] - lists[j][ix[j]][0], nx))
    found.sort(key=lambda t: t[0])
    if found:
        found = [f for f in found if f[0] - found[0][0] <= window]
    if len(found) > limit:
        found, capped = found[:limit], True
    return found, capped


def build_modules(version, level, mask, data):
    """Black/white module grid of the symbol with these data codewords (inverse of reading).

    Function patterns come from the caller (they are not data); this fills the codeword
    modules, format and version info, and returns (grid, drawn) where `drawn` marks the
    modules this function set. Combine with the fixed patterns for a whole symbol.
    """
    lay = LAYOUTS[version]
    ec, dl, idx = lay.plans[level]
    stream = [0] * lay.ncw
    pos = 0
    for b in range(len(dl)):
        cw = rs_encode(data[pos:pos + dl[b]], ec)
        pos += dl[b]
        for i, p in enumerate(idx[b]):
            stream[p] = cw[i]
    bits = np.unpackbits(np.array(stream, np.uint8)).astype(bool)
    n = lay.size
    grid = np.zeros((n, n), bool)
    drawn = np.zeros((n, n), bool)
    nbits = lay.ncw * 8
    grid[lay.rr[:nbits], lay.cc[:nbits]] = bits ^ lay.masks[mask][:nbits]
    drawn[lay.rr[:nbits], lay.cc[:nbits]] = True
    word = format_word(level, mask)
    for cells in (lay.fmt1, lay.fmt2):
        for i, (r, c) in enumerate(cells):
            grid[r, c] = bool(word >> i & 1)
            drawn[r, c] = True
    if version >= 7:
        rem = version
        for _ in range(12):
            rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
        vword = version << 12 | rem
        for i in range(18):
            a, b = n - 11 + i % 3, i // 3
            for r, c in ((b, a), (a, b)):
                grid[r, c] = bool(vword >> i & 1)
                drawn[r, c] = True
    return grid, drawn


def parse_bytes(version, data):
    """Parse a data-codeword stream: returns [(mode name, payload bytes)] until the terminator."""
    bits = "".join(f"{b:08b}" for b in data)
    pos, out = 0, []
    cc = {1: (10, 9, 8), 2: (12, 11, 16)}[1 if version < 10 else 2]
    while pos + 4 <= len(bits):
        mode = bits[pos:pos + 4]
        pos += 4
        if mode == "0000":
            break
        if mode == "0100":
            n = int(bits[pos:pos + cc[2]], 2)
            pos += cc[2]
            out.append(("byte", bytes(int(bits[pos + 8 * i:pos + 8 * i + 8], 2) for i in range(n))))
            pos += 8 * n
        elif mode == "0001":
            n = int(bits[pos:pos + cc[0]], 2)
            pos += cc[0]
            out.append(("numeric", bits[pos:pos + 10 * (n // 3) + {0: 0, 1: 4, 2: 7}[n % 3]]))
            break  # not unpacked: not needed for the figure
        else:
            out.append(("mode " + mode, b""))
            break
    return out


def truth_data(version, black):
    """Data codewords of the true symbol, read with its own format info."""
    lay = LAYOUTS[version]
    ev = np.where(black, 1.0, -1.0)
    _, lv, m = format_costs(lay, ev)[0]
    ec, dl, idx = lay.plans[lv]
    bits = (black[lay.rr, lay.cc] ^ lay.masks[m])[:lay.ncw * 8].reshape(-1, 8)
    cws = [int("".join(map(str, row)), 2) for row in bits.astype(int)]
    data = []
    for b in range(len(dl)):
        blk = [cws[i] for i in idx[b]]
        assert not any(syndromes(blk, ec)), "truth block fails RS"
        data.append(blk[:dl[b]])
    return [x for blk in data for x in blk], lv, m


# ---------------------------------------------------------------- evidence sources
def sample_image(path, size, blind):
    img = cv2.imread(str(path), 0)
    c = (4 + np.arange(size)) * 8 + 4
    px = img[np.ix_(c, c)]
    ev = np.where(px < 64, 1.0, np.where(px > 192, -1.0, 0.0))
    return ev


def run_sample(job):
    (root, row, mode, params) = job
    version = (row["size"] - 17) // 4
    truth = np.load(root / "truth.npz")
    black, cover = truth[row["id"]], truth[row["id"] + "_cover"]
    want, _, _ = truth_data(version, black)
    t = time.perf_counter()
    if mode == "blind":
        ev = sample_image(root / "images" / f"{row['id']}.png", row["size"], True)
    elif mode == "told":
        ev = sample_image(root / "images" / f"{row['id']}.png", row["size"], True)
        ev[cover] = 0
    else:  # awgn
        rng = np.random.default_rng(params["seed"] + int(row["id"]))
        x = np.where(black, 1.0, -1.0) + rng.normal(0, params["sigma"], black.shape)
        ev = 2 * x / params["sigma"] ** 2
        hard = np.where(x > 0, 0, 255).astype(np.uint8)
        img = np.pad(np.kron(hard, np.ones((8, 8), np.uint8)), 32, constant_values=255)
        out = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode,
                                     is_pure=True, try_rotate=False, try_invert=False)
        z = out[0].text if out else None
        if params.get("hard"):
            ev = np.sign(x)
    res = decode_symbol(version, ev, params["top"], params["chase"], params["step"],
                        osd=params.get("osd"), native=params.get("native"))
    ms = 1000 * (time.perf_counter() - t)
    status = "none" if res is None else ("ok" if res[0] == want else "wrong")
    out = {"id": row["id"], "status": status, "ms": ms}
    if mode == "awgn":
        out["zxing_pure"] = z == row["text"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "qr-corpus")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--top", type=int, default=4, help="format hypotheses to try")
    ap.add_argument("--chase", type=int, default=4, help="least-reliable symbols to subset")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--osd", type=int, default=0, help="random information sets for OSD")
    ap.add_argument("--native", type=int, help="native regret OSD order (replaces algebraic)")
    ap.add_argument("--awgn", type=float, nargs="*", help="sigmas for the AWGN channel")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    rows = [json.loads(l) for l in open(args.root / "index.jsonl")][:args.n]
    params = {"top": args.top, "chase": args.chase, "step": args.step, "seed": 7,
              "osd": (2, args.osd) if args.osd else None, "native": args.native}
    runs = [("blind", None), ("told", None)]
    if args.awgn:
        runs = [("awgn", s) for s in args.awgn]
    results = {}
    with mp.Pool() as pool:
        for mode, sigma in runs:
            p = dict(params, sigma=sigma)
            jobs = [(args.root, r, mode, p) for r in rows]
            res = pool.map(run_sample, jobs, chunksize=4)
            key = mode if sigma is None else f"awgn{sigma}"
            results[key] = res
            n = len(res)
            ok = sum(r["status"] == "ok" for r in res)
            wrong = sum(r["status"] == "wrong" for r in res)
            line = f"{key}: ok {ok}/{n} wrong {wrong} median {np.median([r['ms'] for r in res]):.0f} ms"
            if mode == "awgn":
                line += f" | zxing pure {sum(r['zxing_pure'] for r in res)}/{n}"
            print(line, flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"))


def selftest():
    rng = np.random.default_rng(1)
    for _ in range(300):
        nsym = int(rng.choice([7, 10, 16, 22, 28]))
        k = int(rng.integers(5, 60))
        cw = rs_encode(list(rng.integers(0, 256, k)), nsym)
        assert not any(syndromes(cw, nsym))
        n = len(cw)
        e = int(rng.integers(0, nsym + 1))
        v = int(rng.integers(0, (nsym - e) // 2 + 1))
        pos = rng.choice(n, e + v, replace=False)
        bad = list(cw)
        for p in pos:
            bad[p] ^= int(rng.integers(1, 256))
        assert rs_decode(bad, nsym, sorted(pos[:e])) == cw, (nsym, e, v)
    # layout: every zxing-generated symbol must pass RS in every block
    import string
    for version in range(1, 13):
        for lv in "LMQH":
            txt = "".join(rng.choice(list(string.ascii_letters), 5))
            b = zxingcpp.create_barcode(txt, zxingcpp.BarcodeFormat.QRCode,
                                        ec_level=lv, version=version)
            black = np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0
            _, lv2, m = truth_data(version, black)
            assert lv2 == lv
    print("selftest ok")


if __name__ == "__main__":
    main()
