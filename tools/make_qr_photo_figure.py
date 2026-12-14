"""Figures for reading a damaged QR photo: the rectified photo, the module evidence, and the layout.

    python tools/make_qr_photo_figure.py PHOTO [--version 11]

Writes three SVGs to docs/_static/, all with the same module size and canvas so they sit side
by side at one scale:

  qr-photo-warp.svg      the photo warped onto the fitted grid, with the grid drawn on it
  qr-photo-evidence.svg  signed evidence per module: black is positive, white negative; hatched
                         where it is weak; orange outline where the decoded symbol disagrees
                         with a confident module
  qr-layout.svg          the same symbol's layout: finders, timing, alignment, format and
                         version info, and each codeword's modules tinted and outlined, drawn like
                         placement-qr-21x21.svg

The decoded text is not printed, only checked. Everything is computed here from the photo.
"""
import argparse
import base64
import colorsys
import sys
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "tools"))
import qr_photo as qp  # noqa: E402
import qr_soft as qs  # noqa: E402

CELL, MARGIN, LEGEND = 10, 20, 96
WEAK = 0.25  # |evidence| below this is drawn hatched


def canvas(n):
    return n * CELL + 2 * MARGIN, n * CELL + 2 * MARGIN + LEGEND


def header(n):
    W, H = canvas(n)
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
            f'<rect width="{W}" height="{H}" fill="white"/>']


def decoded_grid(version, level, mask, data, known):
    """Whole decoded symbol: fixed patterns from the standard, the rest from the codewords."""
    g, drawn = qs.build_modules(version, level, mask, data)
    return np.where(known != 0, known > 0, g)


def evidence_svg(ev, decoded, n):
    s = header(n)
    s.append('<defs><pattern id="weak" width="4" height="4" patternUnits="userSpaceOnUse" '
             'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="4" stroke="#c0392b" '
             'stroke-width="1.2"/></pattern></defs>')
    outlines = []
    for r in range(n):
        for c in range(n):
            e = float(np.clip(ev[r, c] / 1.5, -1, 1))
            g = int(round(128 - 127 * e))
            x, y = MARGIN + c * CELL, MARGIN + r * CELL
            s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="rgb({g},{g},{g})"/>')
            if abs(ev[r, c]) < WEAK:
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="url(#weak)" opacity="0.55"/>')
            if abs(ev[r, c]) >= WEAK and (ev[r, c] > 0) != bool(decoded[r, c]):
                outlines.append(f'<rect x="{x + 1}" y="{y + 1}" width="{CELL - 2}" height="{CELL - 2}" '
                                f'fill="none" stroke="#ff7f0e" stroke-width="2"/>')
    s += outlines
    ly = MARGIN + n * CELL + 28
    s.append(f'<text x="{MARGIN}" y="{ly}">Signed evidence per module: black is positive, white negative.</text>')
    s.append(f'<rect x="{MARGIN}" y="{ly + 12}" width="{CELL}" height="{CELL}" fill="#808080"/>'
             f'<rect x="{MARGIN}" y="{ly + 12}" width="{CELL}" height="{CELL}" fill="url(#weak)" opacity="0.55"/>'
             f'<text x="{MARGIN + 18}" y="{ly + 22}">weak evidence (gray, hatched)</text>')
    s.append(f'<rect x="{MARGIN + 1}" y="{ly + 33}" width="{CELL - 2}" height="{CELL - 2}" fill="white" '
             f'stroke="#ff7f0e" stroke-width="2"/>'
             f'<text x="{MARGIN + 18}" y="{ly + 42}">a confident module that disagrees with the decoded symbol</text>')
    s.append("</svg>")
    return "\n".join(s)


def warp_svg(image, Hm, n, corners=None):
    S = np.diag([1 / CELL, 1 / CELL, 1.0])
    w = cv2.warpPerspective(image, Hm @ S, (n * CELL, n * CELL), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    b64 = base64.b64encode(cv2.imencode(".jpg", w, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()).decode()
    s = header(n)
    s.append(f'<image x="{MARGIN}" y="{MARGIN}" width="{n * CELL}" height="{n * CELL}" '
             f'href="data:image/jpeg;base64,{b64}"/>')
    for k in range(n + 1):
        p = MARGIN + k * CELL
        s.append(f'<line x1="{p}" x2="{p}" y1="{MARGIN}" y2="{MARGIN + n * CELL}" stroke="#00b7ff" stroke-width="0.4" opacity="0.6"/>')
        s.append(f'<line y1="{p}" y2="{p}" x1="{MARGIN}" x2="{MARGIN + n * CELL}" stroke="#00b7ff" stroke-width="0.4" opacity="0.6"/>')
    ly = MARGIN + n * CELL + 28
    s.append(f'<text x="{MARGIN}" y="{ly}">The photo warped onto the fitted grid. The grid is fitted to the</text>')
    s.append(f'<text x="{MARGIN}" y="{ly + 16}">fixed modules only (finders, timing, alignment), not to the data.</text>')
    s.append("</svg>")
    return "\n".join(s)


def layout_svg(version, level):
    """Codeword placement in the style of placement-qr-21x21.svg (tools/make_placement_figure.py).

    Fixed patterns are drawn as printed, black and white; format and version bits are grey; each
    codeword's modules are tinted (warm data, cool parity) and outlined. A codeword's number is its
    place in the interleaved stream, so neighbors in the stream belong to different RS blocks.
    """
    import make_placement_figure as mp

    lay = qs.LAYOUTS[version]
    n = lay.size
    ec, dl, idx = lay.plans[level]
    nd = sum(dl)
    owner = {(int(r), int(c)): k // 8 for k, (r, c) in enumerate(lay.order[:lay.ncw * 8])}
    known = qp.known_modules(version)
    grey = {}
    for cells in (lay.fmt1, lay.fmt2):
        grey.update({cell: mp.FORMAT for cell in cells})
    if version >= 7:
        for r in range(6):
            for c in range(n - 11, n - 8):
                grey[(r, c)] = grey[(c, r)] = "#a9a9a9"
    tint = mp.colors(nd, owner)
    s = header(n)
    for r in range(n):
        for c in range(n):
            x, y = MARGIN + c * CELL, MARGIN + r * CELL
            if (r, c) in owner:
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{tint[owner[(r, c)]]}"/>')
            else:
                fill = grey.get((r, c)) or ("#222" if known[r, c] > 0 else "#fff")
                s.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{fill}" '
                         f'stroke="#999" stroke-width="0.5"/>')
    for (r, c), k in sorted(owner.items()):  # thin between a codeword's modules, heavy where the owner changes
        x, y = MARGIN + c * CELL, MARGIN + r * CELL
        for dr, dc, x1, y1, x2, y2 in ((0, 1, x + CELL, y, x + CELL, y + CELL), (1, 0, x, y + CELL, x + CELL, y + CELL),
                                       (0, -1, x, y, x, y + CELL), (-1, 0, x, y, x + CELL, y)):
            other = owner.get((r + dr, c + dc))
            if other == k and (dr, dc) in ((0, -1), (-1, 0)):
                continue
            w, col = (0.5, "#fff") if other == k else (1.6, "#333")
            s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}"/>')
    ly = MARGIN + n * CELL + 26
    for i, (fill, label) in enumerate([("#222", "fixed black"), ("#fff", "fixed white"), (mp.FORMAT, "format bits"),
                                       ("#a9a9a9", "version bits"), (mp.WARM[0], "data byte"), (mp.COOL[0], "parity byte")]):
        x = MARGIN + (i % 3) * 150
        y = ly + (i // 3) * 18
        s.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" fill="{fill}" stroke="#999" stroke-width="0.5"/>'
                 f'<text x="{x + 18}" y="{y}">{label}</text>')
    s.append(f'<text x="{MARGIN}" y="{ly + 52}" fill="#444">Version {version}, level {level}: {nd} data and '
             f'{ec * len(dl)} parity bytes in {len(dl)} interleaved blocks.</text>')
    s.append("</svg>")
    return "\n".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--version", type=int, default=11)
    ap.add_argument("--order", type=int, default=3)
    args = ap.parse_args()
    r = qp.read(args.photo, args.version)
    n, ev = r["n"], r["ev"]
    res = qs.decode_symbol(args.version, ev, top=4, native=args.order)
    if res is None:
        raise SystemExit("no decode; evidence figure needs a decoded symbol to compare against")
    data, level, mask, cost = res
    dec = decoded_grid(args.version, level, mask, data, r["known"])
    out = ROOT / "docs" / "_static"
    (out / "qr-photo-warp.svg").write_text(warp_svg(r["image"], r["H"], n))
    (out / "qr-photo-evidence.svg").write_text(evidence_svg(ev, dec, n))
    (out / "qr-layout.svg").write_text(layout_svg(args.version, level))
    conf = np.abs(ev) >= WEAK
    dis = conf & ((ev > 0) != dec)
    sel = r["known"] != 0
    parts = qs.parse_bytes(args.version, data)
    print(f"version {args.version} level {level} mask {mask}; {len(data)} data bytes; "
          f"{[(k, len(v)) for k, v in parts]}")
    print(f"modules {n * n}: weak {int((~conf).sum())}, confident disagreeing {int(dis.sum())} "
          f"({dis.sum() / conf.sum():.1%} of confident); fixed-pattern disagreeing "
          f"{int((dis & sel).sum())} of {int(sel.sum())}")
    # What a plain reader gets from the same rectified evidence, hard-thresholded.
    img = np.where(ev > 0, 0, 255).astype(np.uint8)
    img = np.pad(np.kron(img, np.ones((8, 8), np.uint8)), 32, constant_values=255)
    for pure in (True, False):
        z = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode, is_pure=pure,
                                   try_rotate=False, try_invert=False)
        print(f"zxing on the hard-thresholded rectified grid (is_pure={pure}):", [bool(x.valid) for x in z] or "nothing")
    z = zxingcpp.read_barcodes(r["image"], formats=zxingcpp.BarcodeFormat.QRCode | zxingcpp.BarcodeFormat.DataMatrix,
                               try_denoise=True)
    print("zxing on the original photo, valid QR results:", [x.text[:6] for x in z if "QR" in str(x.format)] or "none")


if __name__ == "__main__":
    main()
