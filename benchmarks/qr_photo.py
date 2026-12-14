"""Read a damaged QR photo from module evidence: place the grid, sample evidence, decode.

    python benchmarks/qr_photo.py PHOTO [--version 12]

1. Start from the corners zxing-cpp reports for its (failed) read, if any.
2. Fit a homography by maximizing agreement between the sampled evidence and the modules
   whose value is fixed by the standard: finders, separators, timing, alignment, the dark
   module. That score uses no data module, so it cannot reward an accidental fit of the
   text, the same rule as the Data Matrix border score.
3. Sample one signed evidence value per module, normalized by local contrast so a dim or
   washed-out patch gets small evidence, not wrong evidence.
4. Rank (EC level, mask) by format-info evidence, then decode each Reed-Solomon block
   with the native regret-sorted search.

Evidence is positive for black, negative for white, zero when unknown.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

sys.path.insert(0, str(Path(__file__).parent))
import qr_soft as qs  # noqa: E402

PX = 8  # warp resolution, pixels per module


def known_modules(version):
    """Return (values, mask): +1/-1 for modules the standard fixes, else 0."""
    lay = qs.LAYOUTS[version]
    n = lay.size
    k = np.zeros((n, n))

    def box(r, c, rows):
        for dr, row in enumerate(rows):
            for dc, ch in enumerate(row):
                k[r + dr, c + dc] = 1 if ch == "#" else -1

    finder = ["#######", "#.....#", "#.###.#", "#.###.#", "#.###.#", "#.....#", "#######"]
    for r, c in ((0, 0), (0, n - 7), (n - 7, 0)):
        box(r, c, finder)
    k[7, :8] = k[:8, 7] = -1                                # separators
    k[7, n - 8:] = k[:8, n - 8] = -1
    k[n - 8, :8] = k[n - 8:, 7] = -1
    for i in range(8, n - 8):                               # timing
        k[6, i] = k[i, 6] = 1 if i % 2 == 0 else -1
    for a, b in lay.alignment:
        box(a - 2, b - 2, ["#####", "#...#", "#.#.#", "#...#", "#####"])
    k[n - 8, 8] = 1                                         # dark module
    return k


def module_evidence(gray, H, n):
    """Warp `gray` to a grid of n*PX pixels, return an (n, n) signed evidence array.

    H maps module coordinates (module centers at i + 0.5) to image pixels.
    """
    S = np.diag([1 / PX, 1 / PX, 1.0])
    w = cv2.warpPerspective(gray, H @ S, (n * PX, n * PX), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    m = w.reshape(n, PX, n, PX)[:, 2:6, :, 2:6].mean(axis=(1, 3))
    return contrast_normalize(m)


def contrast_normalize(m, win=7):
    """Signed evidence from module means: (local midpoint - value) over local half-contrast.

    The local white and black levels are a windowed max and min. Where a patch has lost
    its contrast (dim or washed out), the half-contrast has a floor taken from the
    whole symbol, so evidence shrinks toward zero instead of being amplified.
    """
    k = np.ones((win, win), np.uint8)
    hi = cv2.GaussianBlur(cv2.dilate(m.astype(np.float32), k), (0, 0), win / 2)
    lo = cv2.GaussianBlur(cv2.erode(m.astype(np.float32), k), (0, 0), win / 2)
    span = hi - lo
    floor = 0.6 * np.percentile(span, 75)
    mid = (hi + lo) / 2
    return 2 * (mid - m) / np.maximum(span, floor)


def fit_score(gray, H, n, known):
    ev = module_evidence(gray, H, n)
    sel = known != 0
    return float((np.clip(ev[sel], -1.5, 1.5) * known[sel]).mean())


def homography(corners, n):
    """Module space (0,0),(n,0),(n,n),(0,n) -> image corners (TL, TR, BR, BL)."""
    dst = np.float32(corners)
    src = np.float32([(0, 0), (n, 0), (n, n), (0, n)])
    return cv2.getPerspectiveTransform(src, dst)


def refine(gray, corners, n, known, steps=(8.0, 4.0, 2.0, 1.0, 0.5), rounds=3):
    """Coordinate descent on the eight corner coordinates, maximizing fit_score."""
    c = np.array(corners, float)
    best = fit_score(gray, homography(c, n), n, known)
    for step in steps:
        for _ in range(rounds):
            moved = False
            for i in range(4):
                for j in range(2):
                    for d in (step, -step):
                        t = c.copy()
                        t[i, j] += d
                        sc = fit_score(gray, homography(t, n), n, known)
                        if sc > best:
                            best, c, moved = sc, t, True
            if not moved:
                break
    return c, best


def zxing_corners(image):
    """Outer corners of the QR zxing locates, even when its decode fails (else None)."""
    for binarizer in (zxingcpp.Binarizer.FixedThreshold, zxingcpp.Binarizer.LocalAverage,
                      zxingcpp.Binarizer.GlobalHistogram):
        for r in zxingcpp.read_barcodes(image, binarizer=binarizer, try_denoise=True, return_errors=True):
            if "QR" in str(r.format) and "rMQR" not in str(r.format) and "Micro" not in str(r.format):
                p = r.position
                return [(q.x, q.y) for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
    return None


def version_costs(version_range, ev):
    """Disagreement cost of each version-info word (versions 7 and up), both copies."""
    n = ev.shape[0]
    out = {}
    for v in version_range:
        rem = v
        for _ in range(12):
            rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
        word = v << 12 | rem
        cost = 0.0
        for i in range(18):
            a, b = n - 11 + i % 3, i // 3
            for r, c in ((b, a), (a, b)):
                x = ev[r, c]
                if x != 0 and (x > 0) != bool(word >> i & 1):
                    cost += abs(x)
        out[v] = cost
    return out


def read(path, version, native=2, top=4):
    image = cv2.imread(str(path))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = 17 + 4 * version
    known = known_modules(version)
    corners = zxing_corners(image)
    if corners is None:
        raise SystemExit("zxing did not locate a QR; pass corners another way")
    c, score = refine(gray, corners, n, known)
    H = homography(c, n)
    ev = module_evidence(gray, H, n)
    return {"image": image, "gray": gray, "H": H, "corners": c, "score": score, "ev": ev, "n": n,
            "known": known, "initial": corners,
            "initial_score": fit_score(gray, homography(corners, n), n, known)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--version", type=int, default=12)
    ap.add_argument("--order", type=int, default=2)
    args = ap.parse_args()
    r = read(args.photo, args.version)
    ev, n, known = r["ev"], r["n"], r["known"]
    sel = known != 0
    wrong = (np.sign(ev[sel]) != known[sel]) & (np.abs(ev[sel]) > 0.25)
    print(f"fit score {r['initial_score']:.3f} -> {r['score']:.3f}; fixed modules disagreeing: "
          f"{wrong.sum()} of {sel.sum()} ({wrong.mean():.1%})")
    print("corners", np.round(r["corners"], 1).tolist())
    print("version costs", {v: round(c, 1) for v, c in version_costs(range(7, 13), ev).items()})
    lay = qs.LAYOUTS[args.version]
    for fc, lv, m in qs.format_costs(lay, ev)[:4]:
        print(f"format {lv} mask {m}: cost {fc:.1f}")
    res = qs.decode_symbol(args.version, ev, top=4, native=args.order)
    print("decode:", None if res is None else (res[1], res[2], f"cost {res[3]:.1f}", len(res[0]), "data bytes"))


if __name__ == "__main__":
    main()
