"""Compare locate strategies across canvas sizes, symbol sizes and artificial covers.

uv run python benchmarks/phase_occlusion.py --views 12 --output /tmp/phase-occlusion.jsonl

Times include locate only, not rendering or quality measurement. A strict hit
requires center error <=0.25 module, pitch error <=3%, and correct quarter turn.
Visible-module agreement counts neutral samples as missing, not correct. All
covers are applied after printing, in symbol coordinates, with blurred edges.
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from dmrs import locate
from phase_search import photo


PATTERNS = ("clean", "top25", "top50", "left25", "bottom25", "middle30",
            "diagonal", "blocks", "dark30", "paper30")


def cover(image, center, size, pitch, angle, pattern, rng):
    """Return covered image and the cover mask; color rejection is left to Maps."""
    mask = np.zeros(image.shape[:2], np.uint8)
    h = size / 2
    polygons = []
    if pattern.startswith("top"):
        fraction = int(pattern[3:]) / 100
        polygons = [[(-h-1, -h-1), (h+1, -h-1), (h+1, -h+size*fraction), (-h-1, -h+size*fraction)]]
    elif pattern == "left25":
        polygons = [[(-h-1, -h-1), (-h+size*.25, -h-1), (-h+size*.25, h+1), (-h-1, h+1)]]
    elif pattern == "bottom25":
        polygons = [[(-h-1, h-size*.25), (h+1, h-size*.25), (h+1, h+1), (-h-1, h+1)]]
    elif pattern in ("middle30", "dark30", "paper30"):
        polygons = [[(-h-1, -size*.15), (h+1, -size*.15), (h+1, size*.15), (-h-1, size*.15)]]
    elif pattern == "diagonal":
        d = size * .15
        polygons = [[(-h-1, -h-1-d), (h+1, h+1-d), (h+1, h+1+d), (-h-1, -h-1+d)]]
    elif pattern == "blocks":
        for _ in range(8):
            x, y = rng.uniform(-h, h, 2)
            d = size * .10
            polygons.append([(x-d, y-d), (x+d, y-d), (x+d, y+d), (x-d, y+d)])
    elif pattern != "clean":
        raise ValueError(pattern)
    radians = np.radians(angle)
    rotation = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
    for polygon in polygons:
        points = np.round(np.array(polygon) @ rotation.T * pitch + center).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)
    alpha = cv2.GaussianBlur(mask.astype(float) / 255, (0, 0), .8)
    color = (25, 25, 25) if pattern == "dark30" else ((235, 235, 235) if pattern == "paper30" else (90, 230, 245))
    covered = image * (1 - alpha[..., None]) + np.array(color) * alpha[..., None]
    return np.clip(covered, 0, 255).astype(np.uint8), alpha


def visible_modules(alpha, center, size, pitch, angle):
    u = np.arange(size) - size / 2 + .5
    x, y = np.meshgrid(u, u)
    t = np.radians(angle)
    px = np.round(center[0] + pitch * (np.cos(t)*x + np.sin(t)*y)).astype(int)
    py = np.round(center[1] + pitch * (-np.sin(t)*x + np.cos(t)*y)).astype(int)
    radius = max(1, int(pitch * .25))
    blurred = cv2.boxFilter(alpha, -1, (2*radius+1, 2*radius+1))
    return blurred[py, px] < .1


def cases(suite):
    if suite in ("all", "canvas"):
        for width, height in ((320, 240), (640, 480), (1280, 720), (1920, 1080)):
            for size in (10, 16, 26):
                yield dict(suite="canvas", width=width, height=height, size=size, pitch=8., pattern="clean")
    if suite in ("all", "covers"):
        for size in (10, 16, 26):
            for pitch in (4., 10.):
                for pattern in PATTERNS:
                    yield dict(suite="covers", width=640, height=480, size=size, pitch=pitch, pattern=pattern)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--suite", choices=("all", "canvas", "covers"), default="all")
    ap.add_argument("--output", type=Path, required=True, help="raw per-trial JSONL results")
    ap.add_argument("--pattern", choices=PATTERNS)
    args = ap.parse_args()
    if args.views < 1:
        ap.error("--views must be positive")
    cv2.setNumThreads(1)
    print(f"# {args.views} paired views/case; angle 5deg; blur .8px; noise sigma 3; pitch guess +2%")
    print("# Start +/-1.5 modules/axis. Covers suite cycles four quarter turns; canvas suite stays upright.")
    print("case | strategy | hits | center/pitch/turn misses | median/p95 ms | visible agreement % | gray % | misses with positive border", flush=True)
    with args.output.open("w") as output:
        for case in cases(args.suite):
            if args.pattern and args.pattern != case["pattern"]:
                continue
            width, height, size, pitch, pattern = (case[k] for k in ("width", "height", "size", "pitch", "pattern"))
            rows = {"phase": [], "grid": []}
            for seed in range(args.views):
                rng = np.random.default_rng(seed)
                image, center, symbol = photo(rng, size, pitch, .8, 0, 5., 3., False, shape=(height, width))
                image, alpha = cover(image, center, size, pitch, 5., pattern, rng)
                visible = visible_modules(alpha, center, size, pitch, 5.)
                quarter = seed % 4 if case["suite"] == "covers" else 0
                for _ in range(quarter):
                    center = np.array([center[1], image.shape[1] - 1 - center[0]])
                    image = np.rot90(image).copy()
                start = center + rng.uniform(-1.5, 1.5, 2) * pitch
                for strategy in (("phase", "grid") if seed % 2 else ("grid", "phase")):
                    t = time.perf_counter()
                    place = locate(image, size, tuple(start), pitch*1.02, strategy=strategy)
                    ms = (time.perf_counter() - t)*1000
                    weights = place.weights()
                    center_error = float(np.linalg.norm(np.array(place.center) - center) / pitch)
                    pitch_error = abs(place.module_px / pitch - 1)
                    center_hit, pitch_hit, turn_hit = center_error <= .25, pitch_error <= .03, place.turn == quarter
                    hit = center_hit and pitch_hit and turn_hit
                    correct = ((weights < 0) == symbol) & (weights != 0)
                    result = dict(case, seed=seed, strategy=strategy, ms=ms, hit=hit,
                                  center_error=center_error, pitch_error=pitch_error,
                                  center_hit=center_hit, pitch_hit=pitch_hit, turn_hit=turn_hit,
                                  border_positive=bool(place.border.worth_decoding),
                                  border_score=place.border.score,
                                  border_agree=place.border.agree, border_gray=place.border.gray, border_wrong=place.border.wrong,
                                  visible_fraction=float(visible.mean()),
                                  visible_agreement=float(correct[visible].mean()) if visible.any() else None,
                                  gray_fraction=float((weights == 0).mean()))
                    rows[strategy].append(result)
                    output.write(json.dumps(result) + "\n")
                output.flush()
            label = f"{case['suite']} {width}x{height} n{size} p{pitch:g} {pattern}"
            for strategy, rs in rows.items():
                times = [r["ms"] for r in rs]
                misses = [sum(not r[k] for r in rs) for k in ("center_hit", "pitch_hit", "turn_hit")]
                visible = np.median([r["visible_agreement"] for r in rs])*100
                gray = np.median([r["gray_fraction"] for r in rs])*100
                positive_misses = sum(not r["hit"] and r["border_positive"] for r in rs)
                print(f"{label} | {strategy} | {sum(r['hit'] for r in rs)}/{args.views} | "
                      f"{'/'.join(map(str, misses))} | {np.median(times):.2f}/{np.percentile(times,95):.2f} | "
                      f"{visible:.1f} | {gray:.1f} | {positive_misses}", flush=True)
    print(f"# Raw results: {args.output}")


if __name__ == "__main__":
    main()
