"""Draw the benchmark figures as SVG from the logs, with no plotting library.

    python tools/make_benchmark_figures.py

Reads logs/native_wrong.md and logs/native_window.md; writes docs/_static/bench-*.svg.
"""
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COL = {"plain": "#1f77b4", "pairs": "#d95f02", "digits": "#2a9d4b"}


def wrong():
    """{(code, wrong): (ms at margin 2, 5, 10)}"""
    out = {}
    for line in (ROOT / "logs" / "native_wrong.md").read_text().splitlines():
        m = re.match(r"(\w+)\s+(\d)\s+[\d.]+\s+([\d.]+) / +([\d.]+) / +([\d.]+)", line)
        if m:
            out[(m[1], int(m[2]))] = tuple(float(m[i]) for i in (3, 4, 5))
    return out


def window():
    """{(code, cover): (mean ms, mean list size, truth best of 100)} at margin 10."""
    out, key = {}, None
    for line in (ROOT / "logs" / "native_window.md").read_text().splitlines():
        m = re.match(r"(\w+), cover ([\d.]+), (\d) wrong", line)
        if m:
            key = (m[1], float(m[2]))
        m = re.match(r"\s+10 nat\s+([\d.]+)/[\d.]+\s+([\d.]+)/\d+\s+\d+\s+\d+/\d+\s+(\d+)/", line)
        if m and key:
            out[key] = (float(m[1]), float(m[2]), int(m[3]))
    return out


def covers():
    """{(code, hidden rows): (mean ms, mean list, truth best, truth in list, one = truth)} from native_cover.md."""
    out = {}
    for line in (ROOT / "logs" / "native_cover.md").read_text().splitlines():
        m = re.match(r"(\w+), (\d) \| ([\d.]+) \| ([\d.]+) \| (\d+) \| (\d+) \| (\d+)", line)
        if m:
            out[(m[1], int(m[2]))] = tuple(float(m[i]) for i in range(3, 8))
    return out


def chart(title, xlabel, ylabel, xs, series, log=False, ymin=None, ymax=None, xfmt=str):
    W, H, L, R, T, B = 640, 380, 64, 150, 40, 54
    vals = [v for _, pts, _ in series for v in pts]
    lo = ymin if ymin is not None else min(vals)
    hi = ymax if ymax is not None else max(vals)
    if log:
        lo, hi = math.log10(lo), math.log10(hi)
    f = (lambda v: math.log10(max(v, 10 ** lo))) if log else (lambda v: v)
    px = lambda i: L + (W - L - R) * i / (len(xs) - 1)
    py = lambda v: T + (H - T - B) * (1 - (f(v) - lo) / (hi - lo))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{L}" y="22" font-size="14" font-weight="bold">{title}</text>']
    ticks = [10 ** k for k in range(math.ceil(lo), math.floor(hi) + 1)] if log else [lo + (hi - lo) * k / 4 for k in range(5)]
    for t in ticks:
        y = py(t)
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>')
        s.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{t:g}</text>')
    for i, x in enumerate(xs):
        s.append(f'<text x="{px(i):.1f}" y="{H - B + 18}" text-anchor="middle">{xfmt(x)}</text>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="14" y="{(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 14 {(T + H - B) / 2})">{ylabel}</text>')
    for k, (name, pts, style) in enumerate(series):
        c, dash = style
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(i):.1f},{py(v):.1f}" for i, v in enumerate(pts))
        s.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
        for i, v in enumerate(pts):
            s.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3" fill="{c}"/>')
        y = T + 14 + 18 * k
        s.append(f'<line x1="{W - R + 12}" x2="{W - R + 36}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
        s.append(f'<text x="{W - R + 42}" y="{y + 4}">{name}</text>')
    s.append("</svg>")
    return "\n".join(s)


def main():
    out = ROOT / "docs" / "_static"
    L, Wd = wrong(), window()
    n_wrong = list(range(7))
    series = [(f"{c}, margin 10", [max(L[(c, w)][2], 0.01) for w in n_wrong], (COL[c], None)) for c in COL]
    series += [("plain, margin 5", [max(L[("plain", w)][1], 0.01) for w in n_wrong], (COL["plain"], "5 4")),
               ("plain, margin 2", [max(L[("plain", w)][0], 0.01) for w in n_wrong], (COL["plain"], "2 3"))]
    (out / "bench-time-by-wrong.svg").write_text(chart(
        "Time to answer by wrong modules (10×10, no cover, order 6)", "wrong visible modules", "ms (mean of 100)",
        n_wrong, series, log=True, ymin=0.01, ymax=100))
    Cv = covers()
    rows = list(range(10))
    pct = lambda v: f"{int(v * 10)}%"
    series = [(c, [Cv[(c, r)][1] for r in rows], (COL[c], None)) for c in COL]
    (out / "bench-list-by-cover.svg").write_text(chart(
        "Codewords within 10 nats, by cover (2 wrong, capped at 1000)", "rows hidden", "list size (mean of 100, log)",
        rows, series, log=True, ymin=1, ymax=1000, xfmt=pct))
    series = [(c, [Cv[(c, r)][2] for r in rows], (COL[c], None)) for c in COL]
    (out / "bench-truth-first-by-cover.svg").write_text(chart(
        "Views where the true codeword is first (2 wrong)", "rows hidden", "views of 100",
        rows, series, ymin=0, ymax=100, xfmt=pct))
    series = [(c, [Cv[(c, r)][4] for r in rows], (COL[c], None)) for c in COL]
    (out / "bench-clear-winner-by-cover.svg").write_text(chart(
        "Views with one result, and it is the truth (2 wrong)", "rows hidden", "views of 100",
        rows, series, ymin=0, ymax=100, xfmt=pct))


if __name__ == "__main__":
    main()
