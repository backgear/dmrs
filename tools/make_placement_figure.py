"""Where each codeword's eight modules sit in a 10x10 Data Matrix, and in the smallest QR code.

    python tools/make_placement_figure.py

Writes docs/_static/placement-10x10.svg from `spec(10).cells` and docs/_static/placement-qr-21x21.svg from the
QR version 1 level M layout. Both use the same module size, so the two symbols compare by physical size. Fixed
patterns are black and white, each data module is tinted by the codeword that owns it (d = data, p = parity),
and a heavy outline surrounds each codeword's modules. Most Data Matrix codewords form the ECC200 "utah"
shape; ones that run off an edge of the data region wrap to the opposite edge, so their outline comes in
pieces. QR codewords run in two-module-wide columns, and their format modules are grey (f).
"""
from pathlib import Path

from dmrs import spec

STATIC = Path(__file__).resolve().parents[1] / "docs" / "_static"
CELL, FN, FL = 24, 13, 10  # module size, note and module-label font sizes
# data warm, parity cool; adjacent codewords differ in hue
WARM = ["#f4a582", "#fdd49e", "#e7b3d6", "#f2e279", "#f7b6b6"]
COOL = ["#9ecae1", "#a1d99b", "#c6b4e3", "#7fcdbb", "#bcd5f0"]
FORMAT = "#ccc"


def datamatrix():
    sp = spec(10)
    border = sp.border()
    owner = {tuple(sp.cells[k, b]): k for k in range(sp.nc) for b in range(8)}
    fixed = {(r, c): "#222" if border[r, c] else "#fff"
             for r in range(sp.size) for c in range(sp.size) if (r, c) not in owner}
    return sp.size, sp.nd, owner, fixed


def qr():
    """Version 1, level M: 21x21, 16 data and 10 parity codewords, one Reed-Solomon block."""
    n, nd = 21, 16
    fixed = {}
    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):  # finders and their white separators
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                if 0 <= r0 + dr < n and 0 <= c0 + dc < n:
                    ring = max(abs(dr - 3), abs(dc - 3))
                    fixed[r0 + dr, c0 + dc] = "#222" if ring in (0, 1, 3) else "#fff"
    for i in range(8, n - 8):  # timing patterns
        fixed[6, i] = fixed[i, 6] = "#222" if i % 2 == 0 else "#fff"
    fixed[n - 8, 8] = "#222"  # the dark module
    for i in range(9):  # two copies of the format bits: error level and mask
        for cell in ((8, i), (i, 8), (8, n - 1 - i), (n - 1 - i, 8)):
            if i < 8 or cell in ((8, i), (i, 8)):
                fixed.setdefault(cell, FORMAT)
    # bits fill column pairs from the right, alternately up and down, stepping over the vertical timing column
    order = []
    for pair, right in enumerate((20, 18, 16, 14, 12, 10, 8, 5, 3, 1)):
        for r in range(n) if pair % 2 else reversed(range(n)):
            order += [(r, c) for c in (right, right - 1) if (r, c) not in fixed]
    return n, nd, {cell: i // 8 for i, cell in enumerate(order)}, fixed


def colors(nd, owner):
    """One tint per codeword, differing from every neighbor already tinted."""
    out = {}
    for k in sorted(set(owner.values())):
        near = {out.get(owner.get((r + dr, c + dc)))
                for (r, c), j in owner.items() if j == k
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
        palette = WARM if k < nd else COOL
        start = (k if k < nd else k - nd) % len(palette)
        turn = palette[start:] + palette[:start]
        out[k] = next((col for col in turn if col not in near), turn[0])
    return out


def draw(name, title, note, layout):
    n, nd, owner, fixed = layout
    tint = colors(nd, owner)
    x0, y0 = 10, 10
    s = []
    for r in range(n):
        for c in range(n):
            x, y = x0 + c * CELL, y0 + r * CELL
            if (r, c) in owner:
                k = owner[(r, c)]
                fill, text = tint[k], f"d{k}" if k < nd else f"p{k - nd}"
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{fill}"/>')
            else:
                fill = fixed[(r, c)]
                text = "f" if fill == FORMAT else ""
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{fill}" stroke="#999" stroke-width="0.5"/>')
            if text:
                s.append(f'<text x="{x + CELL / 2}" y="{y + CELL / 2 + 3.5}" font-size="{FL}" font-family="monospace" '
                         f'text-anchor="middle">{text}</text>')
    # thin lines between modules of one codeword, heavy lines where the owner changes
    for r, c in sorted(owner):
        k = owner[(r, c)]
        x, y = x0 + c * CELL, y0 + r * CELL
        for (dr, dc, x1, y1, x2, y2) in ((0, 1, x + CELL, y, x + CELL, y + CELL), (1, 0, x, y + CELL, x + CELL, y + CELL),
                                         (0, -1, x, y, x, y + CELL), (-1, 0, x, y, x + CELL, y)):
            other = owner.get((r + dr, c + dc))
            if other == k and (dr, dc) in ((0, -1), (-1, 0)):
                continue  # drawn once, from the other side
            w, col = (0.5, "#fff") if other == k else (2, "#333")
            s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}"/>')
    W, H = 2 * x0 + n * CELL, y0 + n * CELL + 26
    s.append(f'<text x="{x0}" y="{H - 8}" font-size="{FN}" fill="#444">{note}</text>')
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="sans-serif" role="img">',
           f'<title>{title}</title>',
           f'<rect width="{W}" height="{H}" fill="white"/>'] + s + ["</svg>"]
    (STATIC / name).write_text("\n".join(svg) + "\n")


def main():
    draw("placement-10x10.svg", "Codeword placement in a 10x10 ECC200 symbol", "d: data, p: parity", datamatrix())
    draw("placement-qr-21x21.svg", "Codeword placement in a 21x21 version 1-M QR code",
         "d: data, p: parity, f: format", qr())


if __name__ == "__main__":
    main()
