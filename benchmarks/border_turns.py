"""Find each copy's quarter turn inside the search: sample the border ring once, score four expected patterns.

    python benchmarks/border_turns.py PHOTO_UNCOVERED

The photo is straightened modulo 90 degrees (`dmrs.orient`), which leaves the quarter turn open. Every position and
module size is then scored with `BorderScan.scores_affine_turns`: one read of the border modules, four dot products.
Prints, per code, the turn the best place prefers, its score, how far ahead it is of the best place for any other
turn, and the time per place with and without the four turns (Python scorer, one thread).
"""
import sys
import time

import cv2
import numpy as np

from dmrs.borderscan import BorderScan, similarity
from dmrs.orient import dominant_angle, straighten
from dmrs.sampling import Maps

img = cv2.imread(sys.argv[1])
f = 4080 / 2000
print("| Code | Best turn (counter-clockwise quarter turns) | Score | Ahead of best other turn | Places scored |")
print("| --- | ---: | ---: | ---: | ---: |")
for name, (x0, x1) in {"code 2": (100, 580), "code 3": (580, 1060), "code 4": (1060, 1540)}.items():
    crop = img[int(570 * f):int(1040 * f), int(x0 * f):int(x1 * f)]
    c = cv2.resize(crop, None, fx=0.2, fy=0.2, interpolation=cv2.INTER_AREA)
    c = straighten(c, dominant_angle(c))
    maps = Maps(c, 10.0)
    scan = BorderScan(c, 10.0, 18, maps=maps)
    h, w = c.shape[:2]
    xs, ys = np.meshgrid(np.arange(0, w, 2.0), np.arange(0, h, 2.0), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    best = np.full(4, -np.inf)
    n = 0
    for pitch in np.arange(7.0, 13.0, 0.5):
        s = scan.scores_affine_turns(similarity(xs, ys, pitch, 0.0))
        best = np.maximum(best, s.max(axis=1))
        n += s.shape[1]
    k = int(np.argmax(best))
    print(f"| {name} | {k} | {best[k]:.1f} | {best[k] - np.sort(best)[-2]:.1f} | {n:,} |", flush=True)

A = similarity(xs, ys, 9.0, 0.0)
t = time.perf_counter(); scan.scores_affine(A); one = time.perf_counter() - t
t = time.perf_counter(); scan.scores_affine_turns(A); four = time.perf_counter() - t
print(f"\nper place: one orientation {1e6 * one / len(xs):.1f} us, four {1e6 * four / len(xs):.1f} us ({four / one:.2f}x)")
