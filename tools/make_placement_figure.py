"""Where each codeword's eight modules sit in a 10x10 symbol.

    python tools/make_placement_figure.py

Writes docs/_static/placement-10x10.svg from `spec(10).cells`: the fixed border in black and white, each
interior module tinted by the codeword that owns it (d = data, p = parity), and a heavy outline around each
codeword's modules. Most codewords form the ECC200 "utah" shape; ones that run off an edge of the data region
wrap to the opposite edge, so their outline comes in pieces.
"""
from pathlib import Path

from dmrs import spec

ROOT = Path(__file__).resolve().parents[1]
SP = spec(10)
CELL, FN, FL = 24, 13, 10  # module size, note and module-label font sizes
# data warm, parity cool; adjacent codewords differ in hue
COLORS = ["#f4a582", "#fdd49e", "#e7b3d6",
          "#9ecae1", "#a1d99b", "#c6b4e3", "#7fcdbb", "#bcd5f0"]


def label(k):
    return f"d{k}" if k < SP.nd else f"p{k - SP.nd}"


def main():
    n = SP.size
    owner = {}
    for k in range(SP.nc):
        for b in range(8):
            owner[tuple(SP.cells[k, b])] = k
    x0, y0 = 10, 10
    border = SP.border()
    s = []
    for r in range(n):
        for c in range(n):
            x, y = x0 + c * CELL, y0 + r * CELL
            if (r, c) in owner:
                k = owner[(r, c)]
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{COLORS[k]}"/>')
                s.append(f'<text x="{x + CELL / 2}" y="{y + CELL / 2 + 3.5}" font-size="{FL}" font-family="monospace" '
                         f'text-anchor="middle">{label(k)}</text>')
            else:
                fill = "#222" if border[r, c] else "#fff"
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{fill}" stroke="#999" stroke-width="0.5"/>')
    # thin lines between modules of one codeword, heavy lines where the owner changes
    for r in range(1, n - 1):
        for c in range(1, n - 1):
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
    s.append(f'<text x="{x0}" y="{H - 8}" font-size="{FN}" fill="#444">d: data, p: parity</text>')
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="sans-serif" role="img">',
           f'<title>Codeword placement in a 10x10 ECC200 symbol</title>',
           f'<rect width="{W}" height="{H}" fill="white"/>'] + s + ["</svg>"]
    (ROOT / "docs" / "_static" / "placement-10x10.svg").write_text("\n".join(svg) + "\n")


main()
