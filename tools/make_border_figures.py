"""Figures and printed return values for the border search page.

    python tools/make_border_figures.py

Writes docs/_static/border-views.svg and prints what `Border.score` and `search` return for the same views.
Synthetic 10x10 label, +3.42 white / -2.5 black evidence, zero for hidden modules.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_cover_figures import SP, grid, ROOT  # noqa: E402

from dmrs.border import border  # noqa: E402
from dmrs.search import search  # noqa: E402

B = border(10)
CELL, FT, FN = 28, 18, 14
rng = np.random.default_rng(4)
data = rng.integers(130, 230, SP.nd).tolist()
CW = data + SP.parity(data)
TRUE = np.where(grid(CW), -2.5, 3.42)


def classify(v):
    """per border module: 'gray' (zero evidence), 'wrong' (sign disagrees with the border), 'ok'"""
    out = []
    for r, c, black in zip(B.rows, B.cols, B.black):
        e = v[r, c]
        out.append("gray" if e == 0 else ("ok" if (e < 0) == bool(black) else "wrong"))
    return out


def example_a():
    """Cover over the top three rows; one visible border module is wrong."""
    v = TRUE.copy()
    v[:3] = 0
    v[6, 0] *= -1  # left bar, a module the cover did not touch
    return v


def example_b():
    """Nothing hidden, but the grid is placed one module too far right: the border reads the wrong modules."""
    pad = np.full((14, 14), 3.42)  # white quiet zone around the label
    pad[2:12, 3:13] = TRUE
    return pad[2:12, 2:12]  # a one-module shift from the true place


def example_c():
    """Example B's one-module-off view with the top three rows hidden and the same left-bar module wrong."""
    v = example_b().copy()
    v[:3] = 0
    v[6, 0] *= -1
    return v


def panel(v, x0, y0, title):
    cls = classify(v)
    mark = {(int(r), int(c)): k for r, c, k in zip(B.rows, B.cols, cls)}
    s = [f'<text x="{x0}" y="{y0 - 14}" font-size="{FT}" font-weight="bold">{title}</text>']
    for r in range(10):
        for c in range(10):
            e = v[r, c]
            fill = "#bdbdbd" if e == 0 else ("#fff" if e > 0 else "#222")
            k = mark.get((r, c))
            op = 1.0
            stroke, w = ("#d62728", 4) if k == "wrong" else (("#1f77b4", 2.5) if k else ("#bbb", 0.5))
            s.append(f'<rect x="{x0 + c * CELL}" y="{y0 + r * CELL}" width="{CELL}" height="{CELL}" fill="{fill}" '
                     f'opacity="{op}" stroke="{stroke}" stroke-width="{w}"/>')
    n = {k: cls.count(k) for k in ("gray", "wrong", "ok")}
    s.append(f'<text x="{x0}" y="{y0 + 10 * CELL + 22}" font-size="{FN}">{len(cls)} border: '
             f'{n["ok"]} agree, {n["gray"]} gray, {n["wrong"]} wrong</text>')
    s.append(f'<text x="{x0}" y="{y0 + 10 * CELL + 42}" font-size="{FN}" fill="#444">'
             f'border score {B.score(v):.1f} nats (perfect view: {B.score(TRUE):.1f})</text>')
    return s, n


def main():
    cols = [("Cover over the top, one wrong", example_a()), ("Placed one module off", example_b()),
            ("Off, same cover and wrong module", example_c())]
    W, H = 20 + 370 * len(cols), 40 + 10 * CELL + 90
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for k, (title, v) in enumerate(cols):
        p, n = panel(v, 20 + 370 * k, 56, title)
        s += p
        print(title, n, "score", round(B.score(v), 2), "perfect", round(B.score(TRUE), 2))
    s.append(f'<text x="20" y="{H - 8}" font-size="{FN}" fill="#444">blue outline: border module; red: wrong; '
             'gray: hidden</text>')
    s.append("</svg>")
    (ROOT / "docs" / "_static" / "border-views.svg").write_text("\n".join(s))

    # search: a canvas with the label placed at (6, 5) modules; module_px = 1, so positions are modules
    canvas = np.full((20, 24), 3.42)
    canvas[5:15, 6:16] = example_a_on(canvas)

    def sample(x, y, scale):
        i, j = int(round(y)), int(round(x))
        return canvas[i:i + 10, j:j + 10]

    f = search(sample, lambda w, floor: (B.score(w), None), x=5.0, y=4.0, scale=1.0, module_px=1.0,
               reach=2.0, step=1.0, scales=(1.0,))
    print("search:", f)
    print("true place x=6.0 y=5.0; best view border breakdown:", {k: classify(sample(*f.at)).count(k) for k in ("ok", "gray", "wrong")})


def example_a_on(canvas):
    return example_a()


main()
