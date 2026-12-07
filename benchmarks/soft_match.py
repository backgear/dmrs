"""Time shared image preparation and Python/Rust geometric trials, on z0.

The real label photograph is padded to VGA, then doubled for the larger case.
No decoder or text prior participates in these placement timings.
"""

import json
from pathlib import Path
import platform
import statistics
import time

import cv2
import numpy as np

from dmrs.border import border
from dmrs.borderscan import BorderScan, similarity
from dmrs.sampling import Maps, soft_sampler
from dmrs.search import search

ROOT = Path(__file__).resolve().parents[1]


def median_ms(call):
    call()
    durations = []
    for _ in range(5):
        start = time.perf_counter()
        call()
        durations.append(1000 * (time.perf_counter() - start))
    return statistics.median(durations)


def hypotheses(cx, cy, pitch, offset_steps):
    dx, dy, scale, degrees, shear = np.meshgrid(
        np.linspace(-0.5, 0.5, offset_steps) * pitch,
        np.linspace(-0.5, 0.5, offset_steps) * pitch,
        [0.98, 1.0, 1.02], [-4, -2, 0, 2, 4], [-0.05, 0.0, 0.05],
        indexing="ij",
    )
    return similarity(cx + dx.ravel(), cy + dy.ravel(), pitch * scale.ravel(),
                      degrees.ravel(), shear.ravel())


def main():
    cv2.setNumThreads(1)
    image = cv2.imread(str(ROOT / "docs" / "_static" / "label-f.png"))
    canvas = np.full((480, 640, 3), 235, np.uint8)
    canvas[127:127 + image.shape[0], 15:15 + image.shape[1]] = image
    print(json.dumps({"host": platform.node(), "python": platform.python_version(),
                      "numpy": np.__version__, "opencv": cv2.__version__,
                      "opencv_threads": cv2.getNumThreads(), "rust_threads": 1,
                      "rounds": 5, "size": 10, "left_bar": True}), flush=True)
    print("| Image | Pitch px | Shared Maps ms | Copy into Rust ms | Python 1,125 ms | Rust 1,125 ms | Python 3,645 ms | Rust 3,645 ms |", flush=True)
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    full_rows = []
    for factor in (1, 2):
        rect = cv2.resize(canvas, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
        pitch, cx, cy = 10.5 * factor, 179 * factor, 226 * factor
        maps_ms = median_ms(lambda: Maps(rect, pitch))
        maps = Maps(rect, pitch)
        copy_ms = median_ms(maps.native)
        native = maps.native()
        scan = BorderScan(rect, pitch, size=10, maps=maps)
        edge = border(10)
        sample = soft_sampler(rect, pitch, size=10, maps=maps)
        offset_ms = median_ms(lambda: search(sample, lambda v, f: (edge.score(v), None),
                                             cx, cy, 1.0, pitch))

        def border_trials(steps, backend):
            a = hypotheses(cx, cy, pitch, steps)
            if backend == "python":
                return int(np.argmax(scan.scores_affine(a)))
            return int(np.argmax(native.scores_affine(a, size=10, threads=1)))

        timings = []
        for steps in (5, 9):
            a = hypotheses(cx, cy, pitch, steps)
            expected = scan.scores_affine(a)
            got = native.scores_affine(a, size=10, threads=1)
            np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-8)
            assert got.argmax() == expected.argmax()
            for backend in ("python", "rust"):
                timings.append(median_ms(lambda: border_trials(steps, backend)))
        cols, rows = np.meshgrid(np.arange(10) - 4.5, np.arange(10) - 4.5)
        cols, rows = cols.ravel(), rows.ravel()

        def full_trials():
            a = hypotheses(cx, cy, pitch, 5)
            x = a[:, 0, 0:1] * cols + a[:, 0, 1:2] * rows + a[:, 0, 2:3]
            y = a[:, 1, 0:1] * cols + a[:, 1, 1:2] * rows + a[:, 1, 2:3]
            weights = maps.read(np.round(x).astype(int), np.round(y).astype(int), pitch)
            weights = weights.reshape(-1, 10, 10)
            return int(np.argmax(edge.score_samples(weights[:, edge.rows, edge.cols])))

        full_1125 = median_ms(full_trials)
        image_label = f"{rect.shape[1]}×{rect.shape[0]}"
        print(f"| {image_label} | {pitch:g} | {maps_ms:.3f} | {copy_ms:.3f} | " +
              " | ".join(f"{ms:.3f}" for ms in timings) + " |", flush=True)
        full_rows.append((image_label, offset_ms, full_1125))
    print("\n| Image | Python 243 full-grid offset trials ms | Python 1,125 full-grid affine trials ms |", flush=True)
    print("| --- | ---: | ---: |", flush=True)
    for label, offsets, affine in full_rows:
        print(f"| {label} | {offsets:.3f} | {affine:.3f} |", flush=True)


if __name__ == "__main__":
    main()
