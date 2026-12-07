"""Side-by-side figures of what the 10-nat list looks like, as SVG with no plotting library.

    python tools/make_cover_figures.py

Writes docs/_static/cover-wrong.svg, cover-levels.svg and margin-codes.svg. The views are synthetic 10x10
labels (digit pairs 130..229), real-valued evidence (+3.42 white, -2.5 black), top rows hidden, and some
visible modules wrong. Every number is computed here by `decode`; nothing is copied from a log.
"""
from pathlib import Path

import numpy as np

from dmrs import spec
from dmrs.regret import bits_of, decode, gb_of, llr_of

ROOT = Path(__file__).resolve().parents[1]
SP = spec(10)
PAIRS = {8 * i: 1 for i in range(SP.nd)}
DIGITS = {8 * i + b: v for i in range(SP.nd) for b, v in enumerate((0, 0, 1, 1))}


def grid(cw):
    g = SP.border()
    for r, c, v in SP.residual:
        g[r, c] = bool(v)
    for k, b in enumerate(cw):
        for i in range(8):
            r, c = SP.cells[k, i]
            g[r, c] = (b >> (7 - i)) & 1
    return g


def view(kind, cover, wrong, seed):
    """-> (codeword, view grid with 0 for hidden, y, indices of the wrong_ids bits)"""
    rng = np.random.default_rng(seed)
    data = (rng.integers(130, 230, SP.nd) if kind == "pairs" else rng.integers(49, 59, SP.nd)).tolist()
    cw = data + SP.parity(data)
    v = np.where(grid(cw), -2.5, 3.42)
    v[:round(cover * 10)] = 0
    y = llr_of(SP, v)
    wrong_ids = []
    if wrong:
        wrong_ids = sorted(rng.choice(np.flatnonzero(y), wrong, replace=False).tolist())
        y[wrong_ids] *= -1
    return cw, v, y, wrong_ids


SCALE = 30.0


# Bytes 0 to 32 are the invalid byte and the ASCII control characters (character = byte - 1, so 0 to 31);
# a table penalty of -1000 nats keeps them out of the list. Digit pairs and printable text are untouched.
NO_CONTROL = np.zeros((SP.nd, 256))
NO_CONTROL[:, :33] = -1000.0


def listing(sp, y, cw, known, margin=SCALE):
    """(extra nats behind the best for each codeword within `margin`, is it the truth), capped, best loss in nats."""
    if isinstance(known, str):  # "no control characters"
        m, _ = decode(sp, y, 6, margin, 1000, codeword_boost=NO_CONTROL)
    else:
        m, _ = decode(sp, y, 6, margin, 1000, known=known)
    best = m[0].regret
    return [((c.regret - best) / 2, c.codeword == tuple(cw)) for c in m], m.capped, best / 2


CELL, BARW, ROWS, RH = 26, 300, 8, 15
FT, FP, FN, FK = 18, 15, 13, 12  # title, panel title, note, tick font sizes


def rects(v, wrong_ids, x0, y0, cell=CELL):
    s = []
    flipcells = {tuple(SP.cells[j // 8, j % 8]) for j in wrong_ids}
    for r in range(SP.size):
        for c in range(SP.size):
            e = v[r, c]
            fill = "#bdbdbd" if e == 0 else ("#fff" if e > 0 else "#222")
            stroke = "#d62728" if (r, c) in flipcells else "#999"
            w = 3.5 if (r, c) in flipcells else 0.5
            s.append(f'<rect x="{x0 + c * cell}" y="{y0 + r * cell}" width="{cell}" height="{cell}" fill="{fill}" '
                     f'stroke="{stroke}" stroke-width="{w}"/>')
    return s


def bars(items, best, x0, y0, title, window=10.0, scale=SCALE, rows=ROWS, rh=RH):
    """One panel: a title, `rows` bars (extra nats behind the best; green = truth), the 10-nat line, an axis, notes."""
    width = BARW
    s = [f'<text x="{x0}" y="{y0}" font-size="{FP}" font-weight="bold">{title}</text>']
    top = y0 + 10
    wx = x0 + width * window / scale
    for i, (extra, truth) in enumerate(items[:rows]):
        col = "#2a9d4b" if truth else ("#9aa5b1" if extra <= window else "#d9dde2")
        s.append(f'<rect x="{x0}" y="{top + i * rh}" width="{max(extra / scale * width, 4):.1f}" height="{rh - 3}" fill="{col}"/>')
    h = rows * rh
    s.append(f'<line x1="{wx:.1f}" x2="{wx:.1f}" y1="{top - 2}" y2="{top + h}" stroke="#d62728" stroke-width="1.5" stroke-dasharray="4 3"/>')
    s.append(f'<line x1="{x0}" x2="{x0}" y1="{top - 2}" y2="{top + h}" stroke="#444"/>')
    for t in (0, 10, 20, 30):
        x = x0 + width * t / scale
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top + h}" y2="{top + h + 5}" stroke="#444"/>')
        s.append(f'<text x="{x:.1f}" y="{top + h + 19}" font-size="{FK}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{x0 + width / 2}" y="{top + h + 36}" font-size="{FK}" text-anchor="middle">nats behind the best</text>')
    n = sum(1 for e, _ in items if e <= window)
    inwin = [t for e, t in items if e <= window]
    rival = next((e for e, _ in items[1:]), None)
    s.append(f'<text x="{x0}" y="{top + h + 58}" font-size="{FN}" font-weight="bold">{n:,} within 10 nats' +
             (" (list capped)" if n >= 1000 else "") + "</text>")
    s.append(f'<text x="{x0}" y="{top + h + 76}" font-size="{FN}" fill="#444">best loss {best:.1f} nats; ' +
             ("truth listed" if any(inwin) else "truth not listed") +
             (f"; next +{rival:.1f}" if rival is not None and n < 1000 else "") + "</text>")
    return s


ROWSPEC = (("plain (any bytes)", None), ("excluding control characters", "ctl"), ("digit pairs known", PAIRS))


def cover_figure(cases, name):
    colw = BARW + 60
    W = 30 + colw * len(cases)
    gh = CELL * SP.size
    top = 70 + gh + 28
    pitch = 10 + ROWS * RH + 106
    H = top + pitch * len(ROWSPEC) + 10
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for k, (title, cover, wrong, seed) in enumerate(cases):
        x0 = 20 + k * colw
        cw, v, y, fl = view("pairs", cover, wrong, seed)
        s.append(f'<text x="{x0}" y="30" font-size="{FT}" font-weight="bold">{title}</text>')
        s += rects(v, fl, x0, 44)
        s.append(f'<text x="{x0}" y="{44 + gh + 20}" font-size="{FN}" fill="#444">gray: hidden. red outline: wrong module</text>')
        for j, (label, known) in enumerate(ROWSPEC):
            items, capped, best = listing(SP, y, cw, known)
            s += bars(items, best, x0, top + j * pitch, label)
            if "--summary" in __import__("sys").argv:
                n = sum(1 for e, _ in items if e <= 10)
                print(title, "|", label, "|", n, "best loss", round(best, 1), "next",
                      round(items[1][0], 1) if len(items) > 1 else None, "truth", any(t for e, t in items if e <= 10))
    s.append("</svg>")
    (ROOT / "docs" / "_static" / name).write_text("\n".join(s))


CASES_WRONG = [("30% cover, 1 wrong module", 0.3, 1, 1), ("30% cover, 4 wrong modules", 0.3, 4, 1)]
CASES_COVER = [("50% cover, 1 wrong module", 0.5, 1, 3), ("70% cover, 1 wrong module", 0.7, 1, 5)]


def cover_cases():
    cover_figure(CASES_WRONG, "cover-wrong.svg")
    cover_figure(CASES_COVER, "cover-levels.svg")


def margin_codes():
    W, H = 720, 340
    cw, v, y, fl = view("pairs", 0.5, 2, 3)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         '<text x="20" y="22" font-size="18" font-weight="bold">One view (50% cover, 2 wrong): the list at each margin, by code</text>']
    for k, (label, known) in enumerate((("plain (any bytes)", None), ("digit pairs known", PAIRS))):
        items, capped, best = listing(SP, y, cw, known, 14.0)
        x0 = 20 + k * 350
        s.append(f'<text x="{x0}" y="54" font-size="15" font-weight="bold">{label}</text>')
        counts = {m: sum(1 for e, _ in items if e <= m) for m in (2, 5, 10, 14)}
        top, rh, rows = 66, 8, 26
        for i, (extra, truth) in enumerate(items[:rows]):
            s.append(f'<rect x="{x0}" y="{top + i * rh}" width="{max(extra, 0.15) / 14 * 250:.1f}" height="{rh - 1.5}" '
                     f'fill="{"#2a9d4b" if truth else "#9aa5b1"}"/>')
        for m in (2, 5, 10, 14):
            x = x0 + 250 * m / 14
            s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{top + rows * rh}" stroke="#d62728" stroke-dasharray="3 2"/>')
            s.append(f'<text x="{x:.1f}" y="{top + rows * rh + 12}" font-size="12" text-anchor="middle">{m}</text>')
        s.append(f'<text x="{x0}" y="{top + rows * rh + 30}" font-size="13">listed: ' +
                 ", ".join(f"{counts[m]} at {m}" for m in (2, 5, 10, 14)) + "</text>")
        s.append(f'<text x="{x0}" y="{top + rows * rh + 44}" font-size="12" fill="#555">top 26 shown, green = truth</text>')
    s.append("</svg>")
    (ROOT / "docs" / "_static" / "margin-codes.svg").write_text("\n".join(s))


def survey():
    """Print what each candidate view gives, to pick seeds."""
    for cover, wrong in ((0.3, 1), (0.5, 2), (0.7, 2)):
        for seed in range(8):
            cw, v, y, fl = view("pairs", cover, wrong, seed)
            p, pc, _ = listing(SP, y, cw, None)
            d, dc, _ = listing(SP, y, cw, PAIRS)
            n = lambda it: sum(1 for e, _ in it if e <= 10)
            t = lambda it: any(tr for e, tr in it if e <= 10)
            print(cover, wrong, seed, "plain", n(p), t(p), "pairs", n(d), t(d))


if __name__ == "__main__":
    import sys
    if "--survey" in sys.argv:
        survey()
    else:
        cover_cases()
        margin_codes()
