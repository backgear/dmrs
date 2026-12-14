"""Theoretical QR recovery under random module damage, as SVG with no plotting library.

    python tools/make_qr_recovery_figure.py            # writes docs/_static/qr-recovery.svg
    python tools/make_qr_recovery_figure.py --table    # prints the markdown table for docs/qr-codes.md

Nothing here is measured. Three closed forms, per symbol (versions 1-6, levels L/M/Q/H):

* Bounded-distance Reed-Solomon, random bit flips at rate p. A byte is wrong with
  q = 1 - (1-p)^8; a block with n bytes and e parity bytes decodes when at most e//2 bytes
  are wrong; the symbol decodes when every block does.
* Covered modules, two ways. Scattered: each module is covered independently, a byte is
  lost with q = 1 - (1-c)^8, and a block decodes when at most e bytes are lost (a reader
  that knows the cover) or e//2 bytes are wrong (one that does not; a covered module is
  then wrong half the time, so this is the flips curve at c/2). One patch: the cover
  removes whole bytes, a fraction c of each block, because interleaving spreads a
  contiguous region across the blocks. The block decodes while c*n <= e (knows) or
  c*n <= e//2 (does not). That is a step, not a curve: it ignores the few edge bytes
  a patch half-covers.
* The limit no decoder beats on long blocks: a binary symmetric channel carries rate R
  only if p < H^-1(1 - R); an erasure channel only if c < 1 - R. R is data bits over all
  codeword bits.

make_qr_recovery_figure.py --bits also writes docs/_static/qr-recovery-bits.svg, the same damage seen by a
decoder that works on bits instead of bytes. A flip or a covered module then costs one bit, not a byte.
These are bounds and approximations for the best possible decoder on blocks of this length, not what any
decoder in this repository achieves:

* Scattered cover: a block of N bits and K data bits survives up to N - K erased bits, so it decodes when
  Binomial(N, c) <= N - K. No code does better (Singleton bound).
* Flips, and Gaussian noise: the finite-length normal approximation, error probability about
  Q((C - R) sqrt(N) / sqrt(V)) for capacity C, rate R and dispersion V of the channel. Flips are a binary
  symmetric channel. Noise is +-1 per module plus Gaussian noise of standard deviation sigma, read two ways:
  hard (each module thresholded, so flips at rate Q(1/sigma)) or soft (the real value kept).

The model damages only the codeword modules, spread uniformly. Finder, timing, alignment
and format modules are assumed intact, and a covered rectangle is not independent across
bytes the way this assumes.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# ISO/IEC 18004 table 9, versions 1-6: version -> level -> (parity bytes per block, data bytes per block).
BLOCKS = {
    1: {"L": (7, [19]), "M": (10, [16]), "Q": (13, [13]), "H": (17, [9])},
    2: {"L": (10, [34]), "M": (16, [28]), "Q": (22, [22]), "H": (28, [16])},
    3: {"L": (15, [55]), "M": (26, [44]), "Q": (18, [17] * 2), "H": (22, [13] * 2)},
    4: {"L": (20, [80]), "M": (18, [32] * 2), "Q": (26, [24] * 2), "H": (16, [9] * 4)},
    5: {"L": (26, [108]), "M": (24, [43] * 2), "Q": (18, [15, 15, 16, 16]), "H": (22, [11, 11, 12, 12])},
    6: {"L": (18, [68] * 2), "M": (16, [27] * 4), "Q": (24, [19] * 4), "H": (28, [15] * 4)},
}
LEVELS = "LMQH"
COL = {"L": "#1f77b4", "M": "#2a9d4b", "Q": "#d95f02", "H": "#8c2d9c"}


def binom_cdf(n, t, q):
    return sum(math.comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(t + 1))


def symbol_ok(version, level, damage, erasures):
    """P(every block decodes) when each codeword module is damaged independently at `damage`."""
    e, data = BLOCKS[version][level]
    q = 1 - (1 - damage) ** 8
    out = 1.0
    for k in data:
        out *= binom_cdf(k + e, e if erasures else e // 2, q)
    return out


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def blocks(version, level):
    """[(N bits, K bits)] per block."""
    e, data = BLOCKS[version][level]
    return [(8 * (k + e), 8 * k) for k in data]


def normal_ok(C, V, N, K):
    """Success probability of one block of N bits, K data bits, by the normal approximation."""
    if V <= 0:
        return 1.0 if C > K / N else 0.0
    return 1.0 - Q((C - K / N) * math.sqrt(N) / math.sqrt(V))


def bsc(p):
    if p <= 0:
        return 1.0, 0.0
    return 1 - entropy(p), p * (1 - p) * math.log2((1 - p) / p) ** 2


def biawgn(sigma, steps=1600):
    """(capacity, dispersion) of +-1 inputs with Gaussian noise, by quadrature over the noise."""
    mean = m2 = 0.0
    for i in range(steps + 1):
        z = -8 + 16 * i / steps
        w = math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * 16 / steps
        x = -2 * (1 + sigma * z) / sigma ** 2        # minus the log-likelihood ratio
        f = (x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))) / math.log(2)
        mean += w * f
        m2 += w * f * f
    return 1 - mean, m2 - mean * mean


def bit_flips_ok(version, level, p):
    C, V = bsc(p)
    out = 1.0
    for N, K in blocks(version, level):
        out *= normal_ok(C, V, N, K)
    return out


def bit_cover_ok(version, level, c):
    out = 1.0
    for N, K in blocks(version, level):
        out *= binom_cdf(N, N - K, c)
    return out


def bit_noise_ok(version, level, sigma, soft):
    C, V = biawgn(sigma) if soft else bsc(Q(1 / sigma))
    out = 1.0
    for N, K in blocks(version, level):
        out *= normal_ok(C, V, N, K)
    return out


def patch_limit(version, level, knows):
    """Largest fraction of bytes a contiguous patch may remove, from the tightest block."""
    e, data = BLOCKS[version][level]
    return min((e if knows else e // 2) / (k + e) for k in data)


def rate(version, level):
    e, data = BLOCKS[version][level]
    return sum(data) / (sum(data) + e * len(data))


def entropy(p):
    return 0.0 if p in (0, 1) else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def bsc_limit(R):
    """Largest flip rate whose binary symmetric channel still carries rate R."""
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 1 - entropy(mid) > R else (lo, mid)
    return lo


def half_point(f, hi=0.6):
    """Damage where f drops through 0.5 (f falls with damage)."""
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) >= 0.5 else (lo, mid)
    return lo


def table():
    print("| Version | Level | Blocks | Data / parity bytes | Flips, byte decoder | Flips, any decoder |"
          " Patch, knows | Patch, does not | Scattered, knows |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in BLOCKS:
        for lv in LEVELS:
            e, data = BLOCKS[v][lv]
            print(f"| {v} ({17 + 4 * v}×{17 + 4 * v}) | {lv} | {len(data)} | {sum(data)} / {e * len(data)} | "
                  f"{half_point(lambda p: symbol_ok(v, lv, p, False)):.1%} | {bsc_limit(rate(v, lv)):.1%} | "
                  f"{patch_limit(v, lv, True):.1%} | {patch_limit(v, lv, False):.1%} | "
                  f"{half_point(lambda c: symbol_ok(v, lv, c, True)):.1%} |")


def axes(s, x0, y0, w, h, xmax, step, title, xlabel, fmt=lambda x: f"{x:.0%}"):
    s.append(f'<text x="{x0}" y="{y0 - 14}" font-size="13" font-weight="bold">{title}</text>')
    for t in (0, 0.25, 0.5, 0.75, 1):
        y = y0 + h * (1 - t)
        s.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>')
        s.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{t:.0%}</text>')
    for k in range(int(round(xmax / step)) + 1):
        s.append(f'<text x="{x0 + w * k * step / xmax:.1f}" y="{y0 + h + 16}" text-anchor="middle">{fmt(k * step)}</text>')
    s.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 36}" text-anchor="middle">{xlabel}</text>')


def line(s, pts, col, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{col}" stroke-width="2"{d}/>')


def figure(version=4):
    W, H, w, h, y0 = 900, 370, 220, 200, 52
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    xs = [i / 200 for i in range(201)]
    panels = [(50, 0.10, 0.02, "Flipped modules", "flipped codeword modules"),
              (340, 0.40, 0.10, "Scattered cover", "covered codeword modules"),
              (630, 0.70, 0.10, "One covered patch", "bytes covered")]
    for n, (x0, xmax, step, title, xlabel) in enumerate(panels):
        axes(s, x0, y0, w, h, xmax, step, title, xlabel)
        px = lambda x: x0 + w * x / xmax
        py = lambda y: y0 + h * (1 - y)
        for lv in LEVELS:
            c = COL[lv]
            if n == 0:
                line(s, [(px(x * xmax), py(symbol_ok(version, lv, x * xmax, False))) for x in xs], c)
                lim = bsc_limit(rate(version, lv))
            elif n == 1:
                line(s, [(px(x * xmax), py(symbol_ok(version, lv, x * xmax, True))) for x in xs], c)
                line(s, [(px(x * xmax), py(symbol_ok(version, lv, x * xmax / 2, False))) for x in xs], c, True)
                lim = 1 - rate(version, lv)
            else:
                for knows, dash in ((True, False), (False, True)):
                    t = patch_limit(version, lv, knows)
                    line(s, [(px(0), py(1)), (px(t), py(1)), (px(t), py(0))], c, dash)
                lim = 1 - rate(version, lv)
            if lim <= xmax and n < 2:  # in the patch panel the limit is the solid line
                s.append(f'<path d="M{px(lim):.1f},{y0 + h} l-5,-9 h10 z" fill="{c}"/>')
    for i, lv in enumerate(LEVELS):
        x = 50 + 90 * i
        s.append(f'<line x1="{x}" x2="{x + 22}" y1="{H - 38}" y2="{H - 38}" stroke="{COL[lv]}" stroke-width="2"/>')
        s.append(f'<text x="{x + 28}" y="{H - 34}">level {lv}</text>')
    s.append(f'<text x="50" y="{H - 10}">Version {version} ({17 + 4 * version}×{17 + 4 * version}). Solid: reader that knows what is '
             f'covered. Dashed: it does not. ▼: limit for any decoder (equal to the solid patch line).</text>')
    s.append("</svg>")
    return "\n".join(s)


def figure_bits(version=4, noise_level="Q"):
    W, H, w, h, y0 = 900, 370, 220, 200, 52
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    xs = [i / 160 for i in range(161)]
    faint = lambda pts, c: s.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" '
        f'stroke-width="1.5" opacity="0.35"/>')
    panels = [(50, 0.20, 0.05, "Flipped modules", "flipped codeword modules"),
              (340, 0.70, 0.10, "Scattered cover", "covered codeword modules"),
              (630, 1.10, 0.20, f"Gaussian noise (level {noise_level})", "noise σ per module (±1 signal)")]
    for n, (x0, xmax, step, title, xlabel) in enumerate(panels):
        axes(s, x0, y0, w, h, xmax, step, title, xlabel, (lambda x: f"{x:.1f}") if n == 2 else (lambda x: f"{x:.0%}"))
        px = lambda x: x0 + w * x / xmax
        py = lambda y: y0 + h * (1 - y)
        if n < 2:
            for lv in LEVELS:
                c = COL[lv]
                if n == 0:
                    faint([(px(x * xmax), py(symbol_ok(version, lv, x * xmax, False))) for x in xs], c)
                    line(s, [(px(x * xmax), py(bit_flips_ok(version, lv, x * xmax))) for x in xs], c)
                else:
                    faint([(px(x * xmax), py(symbol_ok(version, lv, x * xmax, True))) for x in xs], c)
                    line(s, [(px(x * xmax), py(bit_cover_ok(version, lv, x * xmax))) for x in xs], c)
        else:
            lv = noise_level
            sig = [0.25 + (xmax - 0.25) * i / 160 for i in range(161)]
            curves = [("#7f7f7f", lambda t: symbol_ok(version, lv, Q(1 / t), False), False),
                      ("#1f77b4", lambda t: bit_noise_ok(version, lv, t, False), False),
                      ("#2a9d4b", lambda t: bit_noise_ok(version, lv, t, True), False)]
            for col, f, dash in curves:
                line(s, [(px(t), py(f(t))) for t in sig], col, dash)
            for i, (col, label) in enumerate([("#7f7f7f", "bytes, hard modules"), ("#1f77b4", "bits, hard modules"),
                                              ("#2a9d4b", "bits, soft modules")]):
                s.append(f'<line x1="{x0 + 8}" x2="{x0 + 30}" y1="{y0 + 14 + 16 * i}" y2="{y0 + 14 + 16 * i}" stroke="{col}" stroke-width="2"/>'
                         f'<text x="{x0 + 36}" y="{y0 + 18 + 16 * i}">{label}</text>')
    for i, lv in enumerate(LEVELS):
        x = 50 + 90 * i
        s.append(f'<line x1="{x}" x2="{x + 22}" y1="{H - 38}" y2="{H - 38}" stroke="{COL[lv]}" stroke-width="2"/>')
        s.append(f'<text x="{x + 28}" y="{H - 34}">level {lv}</text>')
    s.append(f'<text x="50" y="{H - 10}">Version {version} ({17 + 4 * version}×{17 + 4 * version}). Faint: the byte decoder of the figure above. '
             f'Solid: best possible decoder working on bits.</text>')
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    if "--table" in sys.argv:
        table()
    else:
        out = ROOT / "docs" / "_static" / "qr-recovery.svg"
        out.write_text(figure())
        print(f"wrote {out}")
        out = ROOT / "docs" / "_static" / "qr-recovery-bits.svg"
        out.write_text(figure_bits())
        print(f"wrote {out}")
