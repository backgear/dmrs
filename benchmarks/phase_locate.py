"""Compare native phase placement with locate's default grid, end to end.

uv run python benchmarks/phase_locate.py --views 30

Both paths crop, estimate orientation, straighten, prepare Maps, choose a quarter
turn, and return a Place. Timings include all that work, but exclude weights and
decoding. Images and starting estimates are identical; execution order alternates.
"""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from dmrs import locate
from phase_search import photo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=int, default=30)
    ap.add_argument("--case", help="run names containing this string")
    ap.add_argument("--real", action="store_true", help="also time the repository's obscured label photo")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cases = [
        ("clean", {}),
        ("blur 2px", {"blur": 2.}),
        ("noise 20", {"noise": 20.}),
        ("2 covered rows", {"hidden": 2}),
        ("4 covered rows", {"hidden": 4}),
        ("7 covered rows", {"hidden": 7}),
        ("pitch +5%", {"pitch_error": .05}),
        ("pitch +10%", {"pitch_error": .10}),
        ("pitch -10%", {"pitch_error": -.10}),
        ("rotation 5deg", {"angle": 5.}),
        ("rotation 10deg", {"angle": 10.}),
        ("rotation 20deg", {"angle": 20.}),
        ("quarter turn", {"quarter": 1}),
        ("crossing lines", {"clutter": True}),
        ("small: 4px", {"pitch": 4.}),
        ("size 16", {"size": 16}),
    ]
    print(f"# {args.views} matched views/case; VGA; OpenCV single-threaded; seeds 0..{args.views-1}")
    print("# Hit: center <=0.25 module, pitch error <=3%, correct quarter turn.")
    print("# Start error +/-1.5 modules/axis; default locate search settings; no deadline.")
    print("case | strategy | hits | median ms | p95 ms | center p50/p95 (modules) | pitch p50 (%) | module agreement p50 (%)", flush=True)
    for name, opts in cases:
        if args.case and args.case not in name:
            continue
        rows = {"phase": [], "grid": []}
        for seed in range(args.views):
            rng = np.random.default_rng(seed)
            size, pitch = opts.get("size", 10), opts.get("pitch", 10.)
            image, center, symbol = photo(rng, size, pitch, opts.get("blur", .8), opts.get("hidden", 0),
                                           opts.get("angle", 0.), opts.get("noise", 3.), opts.get("clutter", False))
            quarter = opts.get("quarter", 0)
            if quarter:
                center = np.array([center[1], image.shape[1] - 1 - center[0]])
                image = np.rot90(image).copy()
            start = center + rng.uniform(-1.5, 1.5, 2) * pitch
            nominal = pitch * (1 + opts.get("pitch_error", 0))
            for strategy in (("phase", "grid") if seed % 2 else ("grid", "phase")):
                t = time.perf_counter()
                place = locate(image, size, tuple(start), nominal, strategy=strategy)
                ms = (time.perf_counter() - t) * 1000
                error = np.linalg.norm(np.array(place.center) - center) / pitch
                pitch_error = abs(place.module_px / pitch - 1)
                weights = place.weights()
                agreement = np.mean(((weights < 0) == symbol) & (weights != 0)) * 100
                hit = error <= .25 and pitch_error <= .03 and place.turn == quarter
                rows[strategy].append((hit, ms, error, pitch_error * 100, agreement))
        for strategy, results in rows.items():
            a = np.array(results)
            print(f"{name} | {strategy} | {int(a[:, 0].sum())}/{args.views} | {np.median(a[:, 1]):.2f} | "
                  f"{np.percentile(a[:, 1], 95):.2f} | {np.median(a[:, 2]):.3f}/{np.percentile(a[:, 2], 95):.3f} | "
                  f"{np.median(a[:, 3]):.2f} | {np.median(a[:, 4]):.1f}", flush=True)
    if args.real:
        image = cv2.imread(str(Path(__file__).resolve().parents[1] / "docs/_static/label-f.png"))
        timings = {"phase": [], "grid": []}
        places = {}
        for i in range(args.views):
            for strategy in (("phase", "grid") if i % 2 else ("grid", "phase")):
                t = time.perf_counter()
                places[strategy] = locate(image, 10, (164, 99), 10.5, strategy=strategy)
                timings[strategy].append((time.perf_counter() - t) * 1000)
        print("# Real label-f.png: fixed start (164,99), nominal pitch 10.5; no ground-truth placement")
        for strategy in timings:
            p = places[strategy]
            print(f"# {strategy}: median {np.median(timings[strategy]):.2f} ms; "
                  f"center {p.center}; pitch {p.module_px:.3f}; border {p.border}")


if __name__ == "__main__":
    main()
