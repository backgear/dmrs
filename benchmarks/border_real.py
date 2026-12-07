"""Border placement on two phone photos whose Data Matrix would not scan (border partly missing).

    python benchmarks/border_real.py PHOTO_RX PHOTO_TAPE [--out DIR]

Crops the code from each photo, scales it down, scans every place (1 px steps, a range of module sizes and
turns up to 6 degrees) with the native border scorer at the known symbol size, and writes an overlay of the best
place: border modules outlined green (agree), red (wrong) or blue (gray, no evidence).
The crop boxes and sizes were set by eye from the photos (rx: 18x18; tape: 18x18, judged from the size of its smallest modules).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from dmrs.border import border
from dmrs.orient import dominant_angle, straighten
from dmrs.borderscan import BorderScan, similarity
from dmrs.sampling import Maps

F = 2.915  # preview px to photo px
CASES = {
    "rx": dict(box=(410, 750, 600, 935), scale=0.4, size=18, maps=12.0, pitch=(8.0, 13.0)),
    "tape": dict(blue=True, box=(540, 340, 960, 740), scale=0.15, size=18, maps=10.0, pitch=(6.0, 11.0)),
}


def crop(path, c):
    img = cv2.imread(str(path))
    x0, y0, x1, y1 = (int(v * F) for v in c["box"])
    return cv2.resize(img[y0:y1, x0:x1], None, fx=c["scale"], fy=c["scale"], interpolation=cv2.INTER_AREA)


def blue(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.erode(((hsv[..., 0] > 85) & (hsv[..., 0] < 135) & (hsv[..., 1] > 90)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def scan(img, c, straight=False):
    """Best place by native scan. straight=True: turn the photo upright first, then scan only position and size."""
    size = c["size"]
    turned = 0.0
    if straight:
        turned = dominant_angle(img, ignore=blue(img) if c.get("blue") else None)
        img = straighten(img, turned)
    maps = Maps(img, c["maps"])
    native = maps.native()
    h, w = img.shape[:2]
    xs, ys = np.meshgrid(np.arange(-10, w + 10, 1.0), np.arange(-10, h + 10, 1.0), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    best, rows = None, []
    for pitch in np.arange(*c["pitch"], 0.4):
        for deg in ((0,) if straight else (-6, -4, -2, 0, 2, 4, 6)):
            s = native.scores_affine(similarity(xs, ys, pitch, deg), size=size, left_bar=True, threads=8)
            i = int(np.argmax(s))
            rows.append((s[i], pitch, deg, xs[i], ys[i]))
    rows.sort(reverse=True)
    score, pitch, deg, x, y = rows[0]
    far = [r for r in rows if np.hypot(r[3] - x, r[4] - y) >= pitch]
    margin = score - far[0][0] if far else float("nan")
    scanner = BorderScan(img, c["maps"], size, maps=maps)
    A = similarity(x, y, pitch, deg)
    e = scanner.samples_affine(A)[0]
    edge = border(size)
    kind = np.where(e == 0, "gray", np.where((e < 0) == edge.black, "ok", "wrong"))
    return dict(img=img, turned=turned, tried=len(xs) * len(rows), score=score, pitch=pitch, deg=deg, x=x, y=y, margin=margin, kind=kind, A=A[0], edge=edge, rows=rows)


def overlay(img, r, size, up=4):
    big = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    color = {"ok": (60, 180, 60), "wrong": (40, 40, 220), "gray": (230, 140, 30)}
    u, v = r["edge"].cols - size / 2 + 0.5, r["edge"].rows - size / 2 + 0.5
    A = r["A"]
    px, py = A[0, 0] * u + A[0, 1] * v + A[0, 2], A[1, 0] * u + A[1, 1] * v + A[1, 2]
    for x, y, k in zip(px, py, r["kind"]):
        cv2.circle(big, (int(x * up), int(y * up)), int(r["pitch"] * up * 0.3), color[k], 2)
    return big


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(".")
    paths = [a for a in sys.argv[1:] if not a.startswith("--") and a != str(out)]
    print("| Photo | Search | Places tried | Best score | Margin | Border: agree / gray / wrong | Pitch px | Turn |")
    print("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |")
    for (name, c), path in zip(CASES.items(), paths):
        img = crop(path, c)
        for straight in (False, True):
            r = scan(img, c, straight)
            k = r["kind"]
            turn = f"{r['turned']:+.1f}° (straightened)" if straight else f"{r['deg']:+.0f}°"
            print(f"| {name} | {'upright, position and size' if straight else 'rotation -6..6, position and size'} | "
                  f"{r['tried']:,} | {r['score']:.1f} | {r['margin']:.1f} | "
                  f"{(k == 'ok').sum()} / {(k == 'gray').sum()} / {(k == 'wrong').sum()} | {r['pitch']:.1f} | {turn} |", flush=True)
            if straight:
                cv2.imwrite(str(out / f"border-real-{name}-found.png"), overlay(r["img"], r, c["size"]))


main()
