"""Measure phase placement against a border-scored grid on matched synthetic photos.

Run: uv run python benchmarks/phase_search.py --views 20
Times exclude shared sampling-map preparation, but include phase extraction.
The grid covers +/-2 modules in quarter-module steps and +/-6% pitch in 2% steps.
A hit requires center error <=0.25 module and pitch error <=3%. Module accuracy
checks the whole sampled symbol, not just its border; this is not a decode test.
"""

import argparse
import statistics
import time

import cv2
import numpy as np

from dmrs import spec
from dmrs.border import border
from dmrs.phase import place_by_phase
from dmrs.sampling import soft_sampler
from dmrs.search import search


def photo(rng, size, pitch, blur, hidden, angle, noise, clutter, *, shape=(480, 640)):
    sp = spec(size)
    text = f"{rng.integers(0, 10000):04d}"
    symbol = sp.symbol(text)
    tile = np.where(np.kron(symbol, np.ones((40, 40), bool)), 25, 235).astype(np.uint8)
    height, width = shape
    center = np.array([width / 2, height / 2]) + rng.uniform(-0.5, 0.5, 2)
    a = cv2.getRotationMatrix2D(((tile.shape[1] - 1) / 2, (tile.shape[0] - 1) / 2), angle, pitch / 40)
    a[:, 2] += center - (np.array(tile.shape[::-1]) - 1) / 2
    image = cv2.warpAffine(tile, a, (width, height), borderValue=235)
    if clutter:
        for _ in range(35):
            x = int(rng.integers(round(center[0]) - 90, round(center[0]) + 90))
            y = int(rng.integers(round(center[1]) - 90, round(center[1]) + 90))
            cv2.line(image, (x, y), (x + int(rng.integers(-40, 40)), y + int(rng.integers(-40, 40))), 80, 2)
    image = cv2.GaussianBlur(image, (0, 0), blur)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).astype(float)
    image += rng.normal(0, noise, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if hidden:
        x, y = np.round(center - size / 2 * pitch).astype(int)
        image[y:y + round(hidden * pitch), x:x + round(size * pitch)] = (90, 230, 245)
    return image, center, symbol


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--case", help="run only case names containing this string")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cases = [
        ("clean", {}),
        ("blur 2px", {"blur": 2.}),
        ("noise 20", {"noise": 20.}),
        ("2 covered rows", {"hidden": 2}),
        ("4 covered rows", {"hidden": 4}),
        ("pitch guess +5%", {"pitch_error": .05}),
        ("pitch guess +10%", {"pitch_error": .10}),
        ("rotation 2deg", {"angle": 2.}),
        ("rotation 5deg", {"angle": 5.}),
        ("crossing lines", {"clutter": True}),
        ("small: 4px", {"pitch": 4.}),
        ("size 16", {"size": 16}),
        ("stress: rotation 10deg", {"angle": 10.}),
        ("stress: 7 covered rows", {"hidden": 7}),
        ("stress: pitch guess -10%", {"pitch_error": -.10}),
        ("stress: 3px pitch", {"pitch": 3.}),
    ]
    print(f"# {args.views} matched trials/case, VGA, OpenCV single-threaded; seed = trial index")
    print("# Start error uniform +/-1.5 modules per axis. No deadline. Times exclude shared Maps.")
    print("case | method | hits | median ms | p95 ms | calls | center p50/p95 (modules) | pitch p50 (%) | module agreement (%) | coherence p50", flush=True)
    for name, opts in cases:
        if args.case and args.case not in name:
            continue
        rows = {"phase": [], "grid": []}
        prep = []
        for seed in range(args.views):
            rng = np.random.default_rng(seed)
            size, pitch = opts.get("size", 10), opts.get("pitch", 10.)
            image, center, symbol = photo(rng, size, pitch, opts.get("blur", .8), opts.get("hidden", 0),
                                           opts.get("angle", 0.), opts.get("noise", 3.), opts.get("clutter", False))
            nominal = pitch * (1 + opts.get("pitch_error", 0))
            start = (* (center + rng.uniform(-1.5, 1.5, 2) * pitch), 1.)
            t = time.perf_counter()
            sample = soft_sampler(image, nominal, size)
            prep.append(1000 * (time.perf_counter() - t))
            edge = border(size)
            # Alternate execution order to reduce warm-cache bias.
            for method in (("phase", "grid") if seed % 2 else ("grid", "phase")):
                calls = 0

                def judge(view, floor):
                    nonlocal calls
                    calls += 1
                    return edge.score(view), None

                t = time.perf_counter()
                coherence = float("nan")
                if method == "phase":
                    found, coherence = place_by_phase(image, sample, judge, start, nominal, size=size)
                else:
                    found = search(sample, judge, *start, nominal, reach=2, step=.25,
                                   scales=(1., .98, 1.02, .96, 1.04, .94, 1.06))
                ms = 1000 * (time.perf_counter() - t)
                error = np.linalg.norm(np.array(found.at[:2]) - center) / pitch
                pitch_error = abs(found.at[2] * nominal / pitch - 1)
                view = sample(*found.at)
                agreement = np.mean(((view > 0) == symbol) & (view != 0)) * 100
                rows[method].append((error <= .25 and pitch_error <= .03, ms, calls, error, pitch_error * 100, agreement, coherence))
        for method, results in rows.items():
            a = np.array(results)
            print(f"{name} | {method} | {int(a[:, 0].sum())}/{args.views} | {np.median(a[:, 1]):.2f} | "
                  f"{np.percentile(a[:, 1], 95):.2f} | {np.median(a[:, 2]):.0f} | "
                  f"{np.median(a[:, 3]):.3f}/{np.percentile(a[:, 3], 95):.3f} | "
                  f"{np.median(a[:, 4]):.2f} | {np.median(a[:, 5]):.1f} | {np.median(a[:, 6]):.3f}", flush=True)
        print(f"# {name}: shared Maps median {statistics.median(prep):.2f} ms", flush=True)


if __name__ == "__main__":
    main()
