"""The 10x10 Data Matrix (ECC 200), from ISO/IEC 16022: text to codewords to modules.

The symbol is an 8x8 data region inside the finder (solid left column
and bottom row) and the timing edges (alternating top row and right
column). The region holds 8 codewords of 8 modules each: 3 data, then
5 Reed-Solomon parity. In ASCII mode a digit pair is 130 + its value,
any other character its code + 1, and 129 pads.

The 8 codewords are a Reed-Solomon codeword over GF(256), so any 3 of
them fix the other 5: the parity is redundant, which is what lets a
symbol be read with much of it hidden.
"""

from __future__ import annotations

import itertools

import numpy as np

N = 10  # symbol side, modules
R = 8  # data region side
ND, NE = 3, 5  # data and parity codewords
NC = ND + NE

# GF(256) with the standard's polynomial x^8 + x^5 + x^3 + x^2 + 1.
EXP = np.zeros(512, dtype=np.int64)
LOG = np.zeros(256, dtype=np.int64)
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x12D
EXP[255:510] = EXP[:255]


def mul(a: int, b: int) -> int:
    """Multiply in GF(256)."""
    return 0 if a == 0 or b == 0 else int(EXP[LOG[a] + LOG[b]])


def inv(a: int) -> int:
    return int(EXP[255 - LOG[a]])


def _generator(n: int) -> list[int]:
    """Product of (x - alpha^i), i = 1..n, highest degree first."""
    g = [1]
    for i in range(1, n + 1):
        g = [a ^ mul(b, int(EXP[i])) for a, b in itertools.zip_longest(g + [0], [0] + g, fillvalue=0)]
    return g


_GEN = _generator(NE)


def parity(data: list[int]) -> list[int]:
    """Systematic parity: data(x) * x^NE mod the generator."""
    rem = list(data) + [0] * NE
    for i in range(len(data)):
        c = rem[i]
        if c:
            for j in range(1, NE + 1):
                rem[i + j] ^= mul(_GEN[j], c)
    return rem[len(data):]


def data_codewords(text: str) -> list[int]:
    """The 3 data codewords for text in ASCII mode, padded."""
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
    if len(cw) > ND:
        raise ValueError(f"{text!r} needs {len(cw)} data codewords; a 10x10 symbol holds {ND}")
    if len(cw) < ND:
        cw.append(129)
    while len(cw) < ND:  # later pads are scrambled (the 253-state algorithm)
        v = 129 + (149 * (len(cw) + 1)) % 253 + 1
        cw.append(v if v <= 254 else v - 254)
    return cw


def codewords(text: str) -> list[int]:
    """The 8 codewords for text: data, then parity."""
    d = data_codewords(text)
    return d + parity(d)


def text_of(data: list[int]) -> str | None:
    """Data codewords back to text, or None if they are not valid ASCII-mode data.

    Strict: after the first pad, the rest must be the standard's pads, so
    a random codeword triple rarely passes for text.
    """
    out = []
    for i, c in enumerate(data):
        if c == 129:
            rest = codewords("".join(out))[i : ND] if len(out) else None
            return "".join(out) if rest == list(data[i:]) else None
        if 1 <= c <= 128:
            out.append(chr(c - 1))
        elif 130 <= c <= 229:
            out.append(f"{c - 130:02d}")
        else:
            return None
    return "".join(out)


def _placement(nrow: int, ncol: int, residual: bool = False) -> np.ndarray:
    """(nrow, ncol, 2): codeword index and bit (1 = most significant) of each data-region module (Annex F).

    Modules no codeword reaches (4 of them in a region whose side is 2 mod 4, as in 12x12) hold -1
    when `residual` allows it; 10x10 has none, so it must place every module.
    """
    a = np.full((nrow, ncol, 2), -1, dtype=np.int64)

    def module(r, c, k, bit):
        if r < 0:
            r += nrow
            c += 4 - ((nrow + 4) % 8)
        if c < 0:
            c += ncol
            r += 4 - ((ncol + 4) % 8)
        a[r, c] = (k, bit)

    def utah(r, c, k):
        for dr, dc, bit in ((-2, -2, 1), (-2, -1, 2), (-1, -2, 3), (-1, -1, 4), (-1, 0, 5), (0, -2, 6), (0, -1, 7), (0, 0, 8)):
            module(r + dr, c + dc, k, bit)

    def corner(k, cells):
        for bit, (r, c) in enumerate(cells, 1):
            module(r, c, k, bit)

    k, row, col = 0, 4, 0
    while True:
        if row == nrow and col == 0:
            corner(k, [(nrow - 1, 0), (nrow - 1, 1), (nrow - 1, 2), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1), (2, ncol - 1), (3, ncol - 1)])
            k += 1
        if row == nrow - 2 and col == 0 and ncol % 4:
            corner(k, [(nrow - 3, 0), (nrow - 2, 0), (nrow - 1, 0), (0, ncol - 4), (0, ncol - 3), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1)])
            k += 1
        if row == nrow - 2 and col == 0 and ncol % 8 == 4:
            corner(k, [(nrow - 3, 0), (nrow - 2, 0), (nrow - 1, 0), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1), (2, ncol - 1), (3, ncol - 1)])
            k += 1
        if row == nrow + 4 and col == 2 and not ncol % 8:
            corner(k, [(nrow - 1, 0), (nrow - 1, ncol - 1), (0, ncol - 3), (0, ncol - 2), (0, ncol - 1), (1, ncol - 3), (1, ncol - 2), (1, ncol - 1)])
            k += 1
        while True:
            if row < nrow and col >= 0 and a[row, col, 0] < 0:
                utah(row, col, k)
                k += 1
            row -= 2
            col += 2
            if not (row >= 0 and col < ncol):
                break
        row += 1
        col += 3
        while True:
            if row >= 0 and col < ncol and a[row, col, 0] < 0:
                utah(row, col, k)
                k += 1
            row += 2
            col -= 2
            if not (row < nrow and col >= 0):
                break
        row += 3
        col += 1
        if not (row < nrow or col < ncol):
            break
    assert residual or (a[..., 0] >= 0).all()
    return a


# CELLS[k, b] is the symbol (row, col) of codeword k's bit b, most significant first.
CELLS = np.zeros((NC, 8, 2), dtype=np.int64)
_P = _placement(R, R)
for _r in range(R):
    for _c in range(R):
        _k, _bit = _P[_r, _c]
        CELLS[_k, _bit - 1] = (_r + 1, _c + 1)

# The finder and timing edges: the same in every symbol.
FIXED = np.zeros((N, N), dtype=bool)
FIXED[:, 0] = FIXED[-1, :] = FIXED[0, :] = FIXED[:, -1] = True


def symbol(text: str) -> np.ndarray:
    """The module grid, True = black, row 0 at the top."""
    g = np.zeros((N, N), dtype=bool)
    g[:, 0] = True
    g[N - 1, :] = True
    g[0, ::2] = True
    g[1::2, N - 1] = True
    for k, cw in enumerate(codewords(text)):
        for b in range(8):
            r, c = CELLS[k, b]
            g[r, c] = (cw >> (7 - b)) & 1
    return g


# All products, for vectorized work: MUL[a, b] = a * b in GF(256).
MUL = np.zeros((256, 256), dtype=np.uint8)
_nz = np.arange(1, 256)
MUL[1:, 1:] = EXP[(LOG[_nz][:, None] + LOG[_nz][None, :])]


def parity_matrix() -> np.ndarray:
    """(ND, NE): parity_k = XOR_i P[i, k] * data_i. Parity is linear in the data."""
    return np.array([parity([1 if j == i else 0 for j in range(ND)]) for i in range(ND)], dtype=np.int64)
