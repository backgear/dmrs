"""Profile exact and approximate Maps preparation variants on z0.

Experimental only: production Maps and image expectations are not changed.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from dmrs import spec
from dmrs.borderscan import BorderScan, similarity
from dmrs.sampling import Maps
from dmrs.regret import decode, llr_of

ROOT = Path(__file__).resolve().parents[1]


def kernel(sigma):
    size = int(round(sigma * 8 + 1)) | 1
    return cv2.getGaussianKernel(size, sigma, cv2.CV_32F).ravel()


def blur(src, sigma, variant):
    if variant in ("baseline", "reuse") or variant.startswith("rust-morph"):
        return cv2.GaussianBlur(src, (0, 0), sigma)
    if variant.startswith("rust-blur") or variant.startswith("rust-all"):
        from dmrs._native import separable_filter
        return separable_filter(src, kernel(sigma), threads=int(variant[-1]))
    if variant.startswith("reuse-box"):
        variant = variant.removeprefix("reuse-")
    k = kernel(sigma)
    if variant == "separable":
        return cv2.sepFilter2D(src, -1, k, k)
    if variant == "dft":
        return cv2.filter2D(src, -1, np.outer(k, k))
    if variant == "numpy-fft":
        r = len(k) // 2
        padded = np.pad(src, ((r, r), (r, r)), mode="reflect")
        shape = tuple(cv2.getOptimalDFTSize(s + len(k) - 1) for s in padded.shape)
        transformed = np.fft.rfft2(padded, s=shape)
        filt = np.fft.rfft2(np.outer(k, k), s=shape)
        result = np.fft.irfft2(transformed * filt, s=shape)
        offset = len(k) - 1
        return result[offset:offset + src.shape[0], offset:offset + src.shape[1]].astype(np.float32)
    if variant in ("box3", "box5"):
        count = int(variant[-1])
        width = int(np.floor(np.sqrt(12 * sigma * sigma / count + 1)))
        if width % 2 == 0:
            width -= 1
        upper = width + 2
        small = round((12 * sigma * sigma - count * width * width - 4 * count * width - 3 * count) / (-4 * width - 4))
        result = src
        for i in range(count):
            w = width if i < small else upper
            result = cv2.blur(result, (w, w))
        return result
    raise ValueError(variant)


def prepare(image, pitch, variant):
    stages = {}
    start = time.perf_counter()

    def mark(name):
        nonlocal start
        now = time.perf_counter()
        stages[name] = 1000 * (now - start)
        start = now

    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32), (0, 0), 2.0)
    mark("color")
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    mark("ink_blur")
    size = int(round(3 * pitch)) | 1
    box = np.ones((size, size), np.uint8)
    native_morph = variant.startswith("rust-morph") or variant.startswith("rust-all")
    if native_morph:
        from dmrs._native import minmax_filter
        low_g, peak = minmax_filter(gs, size, threads=int(variant[-1]))
    else:
        peak = cv2.dilate(gs, box)
    mark("white_dilate")
    white = blur(peak, 0.75 * pitch, variant)
    mark("white_blur")
    normalized = np.clip(gs / np.maximum(white, 1.0), 0, 1.3)
    lw = np.log(np.maximum(white, 1.0))
    if native_morph:
        low_lw, high_lw = minmax_filter(lw, size, threads=int(variant[-1]))
        steady = (high_lw - low_lw) <= 0.35
    else:
        steady = (cv2.dilate(lw, box) - cv2.erode(lw, box)) <= 0.35
    mark("normalization_step")
    colored = (sat >= 80) & (gs > 0.45 * white)
    if native_morph:
        contrast = peak - low_g
    elif variant.startswith("reuse"):
        contrast = peak - cv2.erode(gs, box)
    else:
        contrast = cv2.dilate(gs, box) - cv2.erode(gs, box)
    judgeable = (white > 55) & ~colored & (contrast > 0.2 * white)
    mark("contrast_masks")
    result = Maps.__new__(Maps)
    result.module_px = pitch
    result.ii_n = cv2.integral(normalized)
    result.ii_bad = cv2.integral((~judgeable).astype(np.float32))
    result.ii_step = cv2.integral((~steady).astype(np.float32))
    result.H, result.W = g.shape
    mark("integrals")
    return result, white, judgeable, steady, stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="baseline", choices=["baseline", "separable", "dft", "numpy-fft", "box3", "box5", "reuse", "reuse-box3", "reuse-box5", "rust-blur-1", "rust-blur-4", "rust-morph-1", "rust-morph-4", "rust-all-4"])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cv-threads", type=int, default=1)
    parser.add_argument("--crop", action="store_true", help="prepare only queried bounds plus the full filter halo")
    args = parser.parse_args()
    cv2.setNumThreads(args.cv_threads)
    source = cv2.imread(str(ROOT / "docs" / "_static" / "label-f.png"))
    canvas = np.full((480, 640, 3), 235, np.uint8)
    canvas[127:127 + source.shape[0], 15:15 + source.shape[1]] = source
    factor = args.width / 640
    image = cv2.resize(canvas, None, fx=factor, fy=factor)
    pitch = 10.5 * factor
    baseline, ref_white, ref_good, ref_steady, _ = prepare(image, pitch, "baseline")
    from soft_match import hypotheses
    matrices = hypotheses(179 * factor, 226 * factor, pitch, 5)
    cols, rows = np.meshgrid(np.arange(10) - 4.5, np.arange(10) - 4.5)
    xx = matrices[:, 0, 0:1] * cols.ravel() + matrices[:, 0, 1:2] * rows.ravel() + matrices[:, 0, 2:3]
    yy = matrices[:, 1, 0:1] * cols.ravel() + matrices[:, 1, 1:2] * rows.ravel() + matrices[:, 1, 2:3]
    patch = max(1, int(pitch * 0.25))
    qx0 = max(0, int(np.floor(xx.min())) - patch)
    qy0 = max(0, int(np.floor(yy.min())) - patch)
    qx1 = min(image.shape[1], int(np.ceil(xx.max())) + patch + 1)
    qy1 = min(image.shape[0], int(np.ceil(yy.max())) + patch + 1)
    halo = len(kernel(0.75 * pitch)) // 2 + 2 * ((int(round(3 * pitch)) | 1) // 2) + 4
    x0, y0, x1, y1 = 0, 0, image.shape[1], image.shape[0]
    if args.crop:
        x0, y0 = max(0, qx0 - halo), max(0, qy0 - halo)
        x1, y1 = min(image.shape[1], qx1 + halo), min(image.shape[0], qy1 + halo)
    work = image[y0:y1, x0:x1]
    records, durations = [], []
    prepare(work, pitch, args.variant)
    for _ in range(args.rounds):
        start = time.perf_counter()
        maps, white, good, steady, stages = prepare(work, pitch, args.variant)
        durations.append(1000 * (time.perf_counter() - start))
        records.append(stages)
    # Rank the same 1,125 hypotheses outside the timed region.
    if args.crop:
        local = maps
        class CroppedMaps:
            def read(self, x, y, m):
                return local.read(x - x0, y - y0, m)
        maps = CroppedMaps()
    region = np.s_[qy0-y0:qy1-y0, qx0-x0:qx1-x0]
    reference_region = np.s_[qy0:qy1, qx0:qx1]
    if not args.crop:
        region = reference_region = np.s_[:, :]
    ref_scan = BorderScan(image, pitch, maps=baseline)
    scan = BorderScan(image, pitch, maps=maps)
    ref_scores, scores = ref_scan.scores_affine(matrices), scan.scores_affine(matrices)
    best = int(scores.argmax())
    # Full-grid samples at the reference winner, not a newly optimized expectation.
    a = matrices[int(ref_scores.argmax())]
    col, row = np.meshgrid(np.arange(10) - 4.5, np.arange(10) - 4.5)
    x = np.round(a[0, 0] * col + a[0, 1] * row + a[0, 2]).astype(int)
    y = np.round(a[1, 0] * col + a[1, 1] * row + a[1, 2]).astype(int)
    ref_view, view = baseline.read(x, y, pitch), maps.read(x, y, pitch)
    ranked, _ = decode(spec(10), llr_of(spec(10), view), max_order=2, margin=None, limit=5)
    result = {"variant": args.variant, "width": args.width, "crop": args.crop,
              "prepared_shape": list(work.shape[:2]), "cv_threads": args.cv_threads,
              "ms": statistics.median(durations),
              "stages_ms": {key: statistics.median([r[key] for r in records]) for key in records[0]},
              "white_max_delta": float(np.max(np.abs(white[region] - ref_white[reference_region]))),
              "mask_changed": int(np.count_nonzero(good[region] != ref_good[reference_region]) + np.count_nonzero(steady[region] != ref_steady[reference_region])),
              "sample_llr_max_delta": float(np.max(np.abs(view - ref_view))),
              "scores_max_delta": float(np.max(np.abs(scores - ref_scores))),
              "same_winner": best == int(ref_scores.argmax()),
              "decoded": spec(10).text_of(list(ranked[0][1][:3]))}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
