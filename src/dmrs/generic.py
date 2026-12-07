"""Encode and reconstruct square ECC200 symbols, 10x10 through 26x26.

Views contain finite signed log-odds: positive white, negative black, zero
neutral. The old measurements below describe the source implementation and
are retained as context, not recalibrated dmrs acceptance guarantees.

A bigger symbol has more Reed-Solomon codewords, so the same label text is
spread over more modules and survives more covering. Everything the 10x10
reader does carries over, parameterised by a `Spec` (side, data and parity
codewords, where each codeword's 8 modules sit):

- `Candidates(spec, texts).top(view)` and `reconstruct(spec, view, cands)`:
  score every candidate text against the view's per-codeword tables. Cost is
  linear in the codeword count (2.5 ms for 120,000 texts at 10x10, 24 ms at 26x26).
- `read_seen(spec, view)`: no candidate list. Reed-Solomon is linear over
  GF(2), so every seen module is one equation on the data bits; with enough
  independent ones, solve. It reads an arbitrary text, which the 10x10
  `AnyText` (11.9 million rivals in 228 slices) cannot do beyond 3 data
  codewords: 12x12 holds about 10^11. It reads no view with a wrong module.
- `search.search` places the grid for any size as it is.

The margin that makes an answer (`margin_for`) grows with the symbol: with
more modules a wrong text has more chances to win by luck, and the gap between
the best and second-best wrong text grows like the square root of the
modules. 14 nats at 10x10 (9 for soft views) becomes 14*sqrt(codewords/8).

Single region and single Reed-Solomon block only: sizes 10 to 26. From 32x32
the data region is split in four with alignment patterns, and from 52x52 the
codewords are interleaved over several blocks; neither is implemented here.
Rectangular symbols are not either.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from .evidence import _BITS, log_scores, validate
from .symbol import MUL, _generator, _placement, mul

# side: (data codewords, parity codewords), ISO/IEC 16022 table 7, symbols with one region and one block
SIZES: dict[int, tuple[int, int]] = {
    10: (3, 5), 12: (5, 7), 14: (8, 10), 16: (12, 12), 18: (18, 14),
    20: (22, 18), 22: (30, 20), 24: (36, 24), 26: (44, 28),
}
MIN_MARGIN = 14.0  # nats ahead of both the runner-up and chance
SOFT_MARGIN = 9.0


@dataclass(frozen=True)
class Reading:
    text: str | None
    score: float
    margin: float
    rival: str | None
    why: str = ""


BASE_CODEWORDS = 8  # the 10x10, where MIN_MARGIN and SOFT_MARGIN were calibrated
CONFIDENT = float(np.log(4.0))  # |log-odds| for at least 80% confidence


class Spec:
    """One symbol size: its codewords, and where each of their modules sits."""

    def __init__(self, size: int):
        if size not in SIZES:
            raise ValueError(f"no {size}x{size} symbol here; sizes are {sorted(SIZES)}")
        self.size = size
        self.region = size - 2
        self.nd, self.ne = SIZES[size]
        self.nc = self.nd + self.ne
        place = _placement(self.region, self.region, residual=True)
        self.cells = np.zeros((self.nc, 8, 2), dtype=np.int64)  # (row, col) of codeword k's bit b, most significant first
        self.residual: list[tuple[int, int, int]] = []  # modules no codeword reaches: fixed, black on the diagonal
        for r in range(self.region):
            for c in range(self.region):
                k, bit = place[r, c]
                if k >= 0:
                    self.cells[k, bit - 1] = (r + 1, c + 1)
                else:
                    self.residual.append((r + 1, c + 1, int(r == c and r >= self.region - 2)))
        if self.region**2 - 8 * self.nc != len(self.residual):
            raise AssertionError(f"{size}x{size}: {len(self.residual)} residual modules")
        self._gen = _generator(self.ne)
        self.parity_rows = np.array([self.parity([int(j == i) for j in range(self.nd)]) for i in range(self.nd)], dtype=np.int64)
        fixed = np.zeros((size, size), dtype=bool)
        fixed[:, 0] = fixed[-1, :] = fixed[0, :] = fixed[:, -1] = True
        self.fixed = fixed
        # Where the grid is placed: the whole border, including the L's left bar.
        self.placing = fixed.copy()
        self.border_black = self.border()[self.placing]
        self._generator_bits: np.ndarray | None = None

    @property
    def generator_bits(self) -> np.ndarray:
        """(8*nd, 8*nc) over GF(2): row 8i+b is the codeword, as bits in codeword-major order, of data symbol i = 1 << (7-b)."""
        if self._generator_bits is None:
            rows = []
            for i in range(self.nd):
                for b in range(8):
                    d = [0] * self.nd
                    d[i] = 1 << (7 - b)
                    rows.append([(c >> (7 - j)) & 1 for c in d + self.parity(d) for j in range(8)])
            self._generator_bits = np.array(rows, dtype=np.uint8)
        return self._generator_bits

    def __repr__(self) -> str:
        return f"Spec({self.size}x{self.size}: {self.nd}+{self.ne} codewords)"

    def border(self) -> np.ndarray:
        g = np.zeros((self.size, self.size), dtype=bool)
        g[:, 0] = True
        g[-1, :] = True
        g[0, ::2] = True
        g[1::2, -1] = True
        return g

    def parity(self, data: list[int]) -> list[int]:
        """Systematic parity: data(x) * x^ne mod the generator."""
        rem = list(data) + [0] * self.ne
        for i in range(len(data)):
            c = rem[i]
            if c:
                for j in range(1, self.ne + 1):
                    rem[i + j] ^= mul(self._gen[j], c)
        return rem[len(data):]

    def data_codewords(self, text: str) -> list[int]:
        """The `nd` data codewords for text in ASCII mode, padded."""
        cw, i = [], 0
        while i < len(text):
            pair = text[i : i + 2]
            if len(pair) == 2 and pair.isdigit():
                cw.append(130 + int(pair))
                i += 2
            else:
                if ord(text[i]) > 127:
                    raise ValueError(f"{text!r}: only ASCII is encoded here")
                cw.append(ord(text[i]) + 1)
                i += 1
        if len(cw) > self.nd:
            raise ValueError(f"{text!r} needs {len(cw)} data codewords; a {self.size}x{self.size} symbol holds {self.nd}")
        if len(cw) < self.nd:
            cw.append(129)
        while len(cw) < self.nd:  # later pads are scrambled (the 253-state algorithm)
            v = 129 + (149 * (len(cw) + 1)) % 253 + 1
            cw.append(v if v <= 254 else v - 254)
        return cw

    def codewords(self, text: str) -> list[int]:
        d = self.data_codewords(text)
        return d + self.parity(d)

    def text_of(self, data: list[int]) -> str | None:
        """Data codewords back to text, or None if they are not valid ASCII-mode data (strict about the pads)."""
        out: list[str] = []
        for i, c in enumerate(data):
            if c == 129:
                if not out:
                    return None
                return "".join(out) if self.data_codewords("".join(out))[i:] == list(data[i:]) else None
            if 1 <= c <= 128:
                out.append(chr(c - 1))
            elif 130 <= c <= 229:
                out.append(f"{c - 130:02d}")
            else:
                return None
        return "".join(out)

    def symbol(self, text: str) -> np.ndarray:
        """The module grid, True = black, row 0 at the top."""
        g = self.border()
        for r, c, v in self.residual:
            g[r, c] = bool(v)
        for k, cw in enumerate(self.codewords(text)):
            for b in range(8):
                r, c = self.cells[k, b]
                g[r, c] = (cw >> (7 - b)) & 1
        return g

    def encode_many(self, texts: list[str]) -> np.ndarray:
        """(n, nc) codewords: the data per text, the parity for all at once."""
        data = np.array([self.data_codewords(t) for t in texts], dtype=np.int64).reshape(-1, self.nd)
        cw = np.zeros((len(texts), self.nc), dtype=np.uint8)
        cw[:, : self.nd] = data
        for k in range(self.ne):
            p = np.zeros(len(texts), dtype=np.int64)
            for i in range(self.nd):
                p ^= MUL[data[:, i], self.parity_rows[i, k]]
            cw[:, self.nd + k] = p
        return cw

    def seen(self, view: np.ndarray) -> np.ndarray:
        """How many of each codeword's 8 modules the view shows."""
        return (validate(view)[self.cells[:, :, 0], self.cells[:, :, 1]] != 0).sum(axis=1)


@cache
def spec(size: int) -> Spec:
    return Spec(size)


def margin_for(sp: Spec, soft: bool = False) -> float:
    """The nats a reading must lead by: the 10x10's, scaled by the square root of the codewords."""
    return (SOFT_MARGIN if soft else MIN_MARGIN) * float(np.sqrt(sp.nc / BASE_CODEWORDS))


def tables(sp: Spec, view: np.ndarray) -> np.ndarray:
    """(nc, 256): each codeword value's log-likelihood ratio against chance (evidence.tables, any size)."""
    s = view[sp.cells[:, :, 0], sp.cells[:, :, 1]]
    one, zero = log_scores(s)
    return zero.sum(axis=1)[:, None] + (one - zero) @ _BITS.T


def border_score(sp: Spec, view: np.ndarray) -> float:
    """How well the view's border modules fit the fixed pattern: evidence for where the grid is."""
    s = view[sp.placing]
    black, white = log_scores(s)
    return float(np.where(sp.border_black, black, white).sum())


class Candidates:
    """A fixed set of texts for one size, ready to be scored against views."""

    def __init__(self, sp: Spec, texts):
        self.spec = sp
        self.texts = list(dict.fromkeys(texts))
        self.cw = sp.encode_many(self.texts)
        self._cwT = np.ascontiguousarray(self.cw.T)  # (nc, n)
        self._at = {t: i for i, t in enumerate(self.texts)}

    def __len__(self) -> int:
        return len(self.texts)

    def __contains__(self, text: str) -> bool:
        return text in self._at

    def scores(self, view: np.ndarray, T: np.ndarray | None = None) -> np.ndarray:
        """Each text's evidence in the view, nats against chance."""
        T = (tables(self.spec, view) if T is None else T).astype(np.float32)
        s = np.take(T[0], self._cwT[0])
        for k in range(1, self.spec.nc):
            s += np.take(T[k], self._cwT[k])
        return s

    def top(self, view: np.ndarray, n: int = 2, without: str | None = None,
            T: np.ndarray | None = None) -> list[tuple[float, str]]:
        """The n best-fitting texts, best first, leaving out `without`."""
        s = self.scores(view, T)
        if without in self._at:
            s[self._at[without]] = -np.inf
        n = min(n, len(s))
        idx = np.argpartition(-s, n - 1)[:n] if n < len(s) else np.arange(len(s))
        idx = idx[np.argsort(-s[idx])]
        return [(float(s[i]), self.texts[i]) for i in idx if np.isfinite(s[i])]


def reconstruct(sp: Spec, view: np.ndarray, cands: Candidates, *, min_margin: float | None = None,
                soft: bool = False) -> Reading:
    """The text, if one candidate beats every other, and chance, by `min_margin` nats (margin_for by default)."""
    if cands.spec is not sp:
        raise ValueError("these candidates were encoded for another symbol size")
    bar = margin_for(sp, soft) if min_margin is None else min_margin
    top = cands.top(view, 2)
    if not top:
        return Reading(None, 0.0, 0.0, None, "no candidates")
    s, t = top[0]
    rs, rival = top[1] if len(top) > 1 else (-np.inf, None)
    margin = s - max(rs, 0.0)
    if margin < bar:
        why = "too little seen" if s < bar else f"{t} only {s - rs:.1f} nats ahead of {rival}"
        return Reading(None, s, margin, rival, why)
    return Reading(t, s, margin, rival, f"{int(sp.seen(view).sum())} of {sp.region**2} data modules seen")


@dataclass(frozen=True)
class Seen:
    text: str | None
    equations: int  # seen, confidently read modules: each is one linear equation on the data bits
    needed: int  # 8 * nd + min_spare
    why: str = ""


def read_seen(sp: Spec, view: np.ndarray, *, min_spare: int = 16) -> Seen:
    """Read with no candidate list, from the seen modules alone.

    Reed-Solomon over GF(256) is linear over GF(2) too, so each seen module,
    even one in a half-hidden codeword, is one linear equation on the 8*nd data
    bits. If the equations have full rank the data is unique: this is erasure
    decoding at bit level (the binary-image parity-check adaptation of
    Jiang and Narayanan, arXiv:cs/0506073, in its erasure limit), and it
    reaches further than solving from whole codewords, since the boundary of a
    cover leaves codewords partly seen. Equations beyond the rank are checks:
    a view with a wrong module contradicts itself and is refused, if the module
    takes part in one of them: a view with a wrong module is accepted as a wrong text about
    0.7 * 2**-e of the time with e spare equations, 0.3% at 8, none seen in 5,000
    at 16 (docs/vision/datamatrix/rs-by-bits.md). Each spare costs cover tolerance. The strict
    ASCII check on the data also rejects most corrupted data.
    """
    s = view[sp.cells[:, :, 0], sp.cells[:, :, 1]].reshape(-1)  # codeword-major, most significant bit first
    s = validate(s)
    sure = np.abs(s) >= CONFIDENT
    seen = np.flatnonzero(sure)
    k = sp.generator_bits.shape[0]
    need = k + min_spare
    if len(seen) < need:
        return Seen(None, len(seen), need, f"{len(seen)} modules read, need {need}")
    A = np.concatenate([sp.generator_bits[:, seen].T, (s[seen] < 0).astype(np.uint8)[:, None]], axis=1)
    r = 0
    for c in range(k):
        p = r + int(np.argmax(A[r:, c]))
        if A[p, c] == 0:
            return Seen(None, len(seen), need, "too few independent equations: the cover hides too much")
        A[[r, p]] = A[[p, r]]
        rows = A[:, c].astype(bool)
        rows[r] = False
        A[rows] ^= A[r]
        r += 1
    if A[k:, k].any():
        return Seen(None, len(seen), need, "the seen modules contradict each other")
    x = A[:k, k]
    data = [int("".join(map(str, x[8 * i : 8 * i + 8])), 2) for i in range(sp.nd)]
    text = sp.text_of(data)
    if text is None:
        return Seen(None, len(seen), need, "not valid ASCII-mode data")
    return Seen(text, len(seen), need, f"{len(seen)} modules read, {k} needed")
