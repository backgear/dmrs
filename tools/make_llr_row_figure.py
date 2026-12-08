"""The top-border row from the weighted-disagreement example in docs/llr-regret.md.

    python tools/make_llr_row_figure.py

Writes docs/_static/llr-top-row.svg: ten modules, each shaded by its sample's P(white) = 1 / (1 + exp(-L)),
with the column above and the LLR below. Column 4 is outlined in red: the border prints it black, but its
sample prefers white. A second row, labeled "regret = 2 × sum(", is blank except for column 4's abs(L).
Keep LLR in step with the example in the page.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRINTED = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])  # 1 = black
LLR = np.array([-3, +3, -3, +3, +1, +3, -3, +3, -3, +3.0])
CELL, FN, FL = 32, 13, 11  # module size, note and label font sizes


def main():
    x0, y0 = 164, 22  # x0 leaves room for the "regret = 2 × sum(" label on the second row
    y1 = y0 + CELL + 30  # second row: each column's charge, abs(L) where the sample disagrees
    s = []
    for c, (black, e) in enumerate(zip(PRINTED, LLR)):
        x = x0 + c * CELL
        v = round(255 / (1 + np.exp(-e)))
        wrong = (e < 0) != bool(black)
        s.append(f'<text x="{x + CELL / 2}" y="{y0 - 7}" font-size="{FL}" fill="#444" text-anchor="middle">{c}</text>')
        s.append(f'<rect x="{x}" y="{y0}" width="{CELL}" height="{CELL}" fill="rgb({v},{v},{v})" '
                 f'stroke="#999" stroke-width="0.5"/>')
        if wrong:
            s.append(f'<rect x="{x + 1.5}" y="{y0 + 1.5}" width="{CELL - 3}" height="{CELL - 3}" fill="none" '
                     f'stroke="#d62728" stroke-width="3"/>')
        s.append(f'<text x="{x + CELL / 2}" y="{y0 + CELL + 16}" font-size="{FL}" font-family="monospace" '
                 f'fill="{"#d62728" if wrong else "#333"}" text-anchor="middle">{e:+g}</text>')
        s.append(f'<rect x="{x}" y="{y1}" width="{CELL}" height="{CELL}" fill="#fff" stroke="#999" stroke-width="0.5"/>')
        if wrong:
            s.append(f'<text x="{x + CELL / 2}" y="{y1 + CELL / 2 + 5}" font-size="{FN + 1}" font-family="monospace" '
                     f'fill="#d62728" text-anchor="middle">{abs(e):g}</text>')
    mid = y1 + CELL / 2 + 5
    s.append(f'<text x="{x0 - 6}" y="{mid}" font-size="{FN + 1}" font-family="monospace" text-anchor="end">regret = 2 × sum(</text>')
    s.append(f'<text x="{x0 + len(LLR) * CELL + 4}" y="{mid}" font-size="{FN + 1}" font-family="monospace">)</text>')
    W = x0 + len(LLR) * CELL + 24
    H = y1 + CELL + 30
    s.append(f'<text x="10" y="{H - 8}" font-size="{FN}" fill="#444">shade: P(white); red: disagrees with a real top border</text>')
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="sans-serif" role="img">',
           '<title>Top border row: column 4 prints black but its sample prefers white</title>',
           f'<rect width="{W}" height="{H}" fill="white"/>'] + s + ["</svg>"]
    (ROOT / "docs" / "_static" / "llr-top-row.svg").write_text("\n".join(svg) + "\n")


main()
