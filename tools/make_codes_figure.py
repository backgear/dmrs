"""What the pipeline gets from two phone photos: the sampled grid on the photo, and the signed module evidence.

    python tools/make_codes_figure.py PHOTO_RX PHOTO_TAPE

Writes docs/_static/codes-real.svg in the style of docs/_static/covered-label.png: photo with the sampled grid on the
left, the module evidence on the right (border as blue crosses, each interior module labeled with the codeword it
belongs to: d = data, p = parity), orange outline where the module disagrees with the best codeword, hatch for low
confidence, and a flat tint for modules the image could not judge. The photos are crops of just the code.
The text the label encodes is not printed.
"""
import base64
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from dmrs import spec  # noqa: E402
from dmrs.orient import straighten  # noqa: E402
from dmrs.regret import decode, llr_of  # noqa: E402
from dmrs.sampling import Maps, soft_sampler  # noqa: E402

src = (Path(__file__).resolve().parents[1] / "benchmarks" / "border_real.py").read_text().replace("\nmain()\n", "\n")
ns = {}
exec(compile(src, "border_real", "exec"), ns)
CASES, crop = ns["CASES"], ns["crop"]
ROOT = Path(__file__).resolve().parents[1]
SP = spec(18)
CELL = 22

# (case, turn to straighten, grid center x, y, module pitch (x, y), maps pitch, kwargs for Maps, caption, crop box override)
ROWS = [
    ("rx", -2.7, 111.0, 108.0, (9.6, 9.6), 12.0, {}, "label R: grid from the border search", None),
    ("tape", -2.3, 91.6, 89.8, (8.736, 8.5), 10.0, dict(white_span=9, chroma_max=28.0), "label T (blue tape): grid placed by hand", (540, 340, 960, 740)),
]


def png64(img):
    return base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def cell_of(k, i):
    return tuple(SP.cells[k, i])


def evidence(maps, cx, cy, px, py, m):
    n = SP.size
    cols, rows = np.meshgrid(np.arange(n) - n / 2 + 0.5, np.arange(n) - n / 2 + 0.5)
    x = np.round(cx + cols * px).astype(int)
    y = np.round(cy + rows * py).astype(int)
    return maps.read(x, y, m)


def row(name, turn, cx, cy, pitch, mp, kw, caption, box, path, y0):
    c = dict(CASES[name])
    if box:
        c['box'] = box
    px, py = pitch
    img = straighten(crop(path, c), turn)
    maps = Maps(img, mp, **kw)
    v = evidence(maps, cx, cy, px, py, (px + py) / 2)
    m, _ = decode(SP, llr_of(SP, v), 3, 10.0, 1000, 8)
    best = m[0].codeword
    bits = np.zeros((SP.size, SP.size), int)
    owner = {}
    for k, b in enumerate(best):
        for i in range(8):
            r, cc = cell_of(k, i)
            bits[r, cc] = (b >> (7 - i)) & 1
            owner[(r, cc)] = ("d%d" % k) if k < SP.nd else ("p%d" % (k - SP.nd))
    s = 400 / img.shape[1]
    ph, pw = int(img.shape[0] * s), 400
    big = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_CUBIC)
    out = [f'<text x="20" y="{y0 + 18}" font-size="16">{caption}</text>',
           f'<image x="20" y="{y0 + 30}" width="{pw}" height="{ph}" href="data:image/png;base64,{png64(big)}"/>']
    # sampled grid: lines through the module corners of the grid centered at (cx, cy)
    for t in range(SP.size + 1):
        ax, ay = (t - SP.size / 2) * px, (t - SP.size / 2) * py
        for (x1, y1, x2, y2) in ((cx + ax, cy - SP.size / 2 * py, cx + ax, cy + SP.size / 2 * py),
                                 (cx - SP.size / 2 * px, cy + ay, cx + SP.size / 2 * px, cy + ay)):
            out.append(f'<line x1="{20 + x1 * s:.1f}" y1="{y0 + 30 + y1 * s:.1f}" x2="{20 + x2 * s:.1f}" '
                       f'y2="{y0 + 30 + y2 * s:.1f}" stroke="#e03030" stroke-width="0.8"/>')
    gx = 460
    out.append(f'<text x="{gx}" y="{y0 + 18}" font-size="16">signed module evidence: data / parity</text>')
    n = SP.size
    out.append(f'<rect x="{gx}" y="{y0 + 30}" width="{n * CELL}" height="{n * CELL}" fill="#cfe2f3"/>')
    border_cells = {(r, cc) for r in range(n) for cc in range(n) if r in (0, n - 1) or cc in (0, n - 1)}
    zero = low = dis = bgray = bwrong = 0
    for r in range(n):
        for cc in range(n):
            x, y = gx + cc * CELL, y0 + 30 + r * CELL
            if (r, cc) in border_cells:
                e = v[r, cc]
                black = bool(SP.border()[r, cc])
                if e == 0:
                    color = "#9aa5b1"
                    bgray += 1
                elif (e < 0) == black:
                    color = "#1f6fd0"
                else:
                    color = "#d62728"
                    bwrong += 1
                    out.append(f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{CELL - 3}" height="{CELL - 3}" fill="#fff" stroke="#d62728" stroke-width="2"/>')
                out.append(f'<text x="{x + CELL / 2}" y="{y + CELL / 2 + 5}" font-size="14" fill="{color}" text-anchor="middle">✕</text>')
                continue
            e = v[r, cc]
            if e == 0:
                fill, txt, hatch = "#fff0a8", "#333", False
                zero += 1
            elif abs(e) < 0.6:
                fill, txt, hatch = ("#fff" if e > 0 else "#222"), ("#333" if e > 0 else "#fff"), True
                low += 1
            elif e >= 1.9:
                fill, txt, hatch = "#fff", "#333", False
            elif e > 0:
                fill, txt, hatch = "#c8c8c8", "#333", False
            elif e > -1.7:
                fill, txt, hatch = "#444", "#fff", False
            else:
                fill, txt, hatch = "#000", "#fff", False
            out.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{fill}"/>')
            if hatch:
                out.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="url(#hatch)"/>')
            if e != 0 and (e > 0) == bool(bits[r, cc]):
                dis += 1
                out.append(f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{CELL - 3}" height="{CELL - 3}" fill="none" stroke="#f28c1c" stroke-width="2.5"/>')
            out.append(f'<text x="{x + CELL / 2}" y="{y + CELL / 2 + 3.5}" font-size="9" font-family="monospace" fill="{txt}" text-anchor="middle">{owner[(r, cc)]}</text>')
    inner = (n - 2) ** 2
    result = ("one codeword within 10 nats" if len(m) == 1 else f"{len(m)} codewords within 10 nats" + (" (list capped)" if m.capped else ""))
    ty = y0 + 30 + n * CELL + 22
    out.append(f'<text x="{gx}" y="{ty}" font-size="13">{inner} interior modules: {zero} set aside, {low} low confidence,</text>')
    out.append(f'<text x="{gx}" y="{ty + 18}" font-size="13">{dis} disagree with the best codeword. Border: {bwrong} wrong, {bgray} gray.</text>')
    out.append(f'<text x="{gx}" y="{ty + 36}" font-size="13" font-weight="bold">Decode: {result}.</text>')
    if kw:
        v0 = evidence(Maps(img, mp), cx, cy, px, py, (px + py) / 2)
        out.append(f'<text x="{gx}" y="{ty + 54}" font-size="12" fill="#555">white_span=9, chroma_max=28 (default Maps: {int((v0[1:-1, 1:-1] == 0).sum())} set aside)</text>')
    return out, y0 + 30 + max(ph, n * CELL) + 110


def main():
    paths = {"rx": sys.argv[1], "tape": sys.argv[2]}
    parts, y = [], 0
    for name, turn, cx, cy, pitch, mp, kw, cap, box in ROWS:
        o, y = row(name, turn, cx, cy, pitch, mp, kw, cap, box, paths[name], y)
        parts += o
    W = 900
    legend = [("#fff", "+3.4 to +1.9", False), ("#c8c8c8", "+1.9 to +0.6", False), ("#fff", "low confidence", True),
              ("#444", "-0.5 to -1.7", False), ("#000", "-1.7 to -2.5", False), ("#fff0a8", "set aside (no evidence)", False)]
    parts.append(f'<text x="20" y="{y}" font-size="13" fill="#1f6fd0">Red grid: sampled geometry. Border crosses: blue agrees, red wrong, gray no evidence.</text>')
    parts.append(f'<text x="20" y="{y + 18}" font-size="13" fill="#1f6fd0">Orange outline: interior module disagrees with the best codeword.</text>')
    lx = 20
    for fill, lab, h in legend:
        parts.append(f'<rect x="{lx}" y="{y + 34}" width="22" height="22" fill="{fill}" stroke="#888"/>')
        if h:
            parts.append(f'<rect x="{lx}" y="{y + 34}" width="22" height="22" fill="url(#hatch)"/>')
        parts.append(f'<text x="{lx + 30}" y="{y + 50}" font-size="12">{lab}</text>')
        lx += 30 + 7 * len(lab) + 18
    H = y + 74
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Rubik, sans-serif">',
           '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           '<line x1="0" y1="0" x2="0" y2="6" stroke="#888" stroke-width="2"/></pattern></defs>',
           f'<rect width="{W}" height="{H}" fill="white"/>'] + parts + ["</svg>"]
    (ROOT / "docs" / "_static" / "codes-real.svg").write_text("\n".join(svg))


main()
