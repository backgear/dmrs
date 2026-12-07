"""Border placement on a synthetic VGA photo: does the search find the place, and how many places per 100 ms?

    python benchmarks/border_search.py [--views 30]

Needs OpenCV (Maps), so run it where cv2 is installed. A 10x10 digit-pair label at 10.5 px per module is drawn
on a 640x480 paper-colored image (blurred, with noise), at a random sub-pixel place. Hidden rows are drawn over
with a flat colored cover; wrong modules are border modules drawn the wrong color. Every place within
2 modules of the truth (0.25-module steps) at scales 0.96, 1.00, 1.04 is scored with the native scorer.

Hit: the best place is within half a module of the truth, at any of the three scales (a 4% scale step moves
the far edge by about 2 px at this size, so scales tie). Positive: its border score is above 0 (also counted for misses: a bad place that would pass the gate).
Margin: its score minus the best place at least 1 module away from it.
"""
import argparse
import statistics
import threading
import time

import cv2
import numpy as np

from dmrs import spec
from dmrs.border import border
from dmrs.borderscan import BorderScan, similarity
from dmrs.sampling import Maps

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=30)
a = ap.parse_args()
cv2.setNumThreads(1)
SP, EDGE, PITCH, SS = spec(10), border(10), 10.5, 4


def label(rng):
    data = rng.integers(130, 230, SP.nd).tolist()
    cw = data + SP.parity(data)
    g = SP.border()
    for r, c, v in SP.residual:
        g[r, c] = bool(v)
    for k, b in enumerate(cw):
        for i in range(8):
            r, c = SP.cells[k, i]
            g[r, c] = (b >> (7 - i)) & 1
    return g  # True = black


def photo(black, cx, cy, hidden, wrong, rng):
    """640x480 BGR image with the label centered at (cx, cy)."""
    g = black.copy()
    border_cells = list(zip(EDGE.rows, EDGE.cols))
    visible = [(r, c) for r, c in border_cells if r >= hidden]
    for j in rng.choice(len(visible), min(wrong, len(visible)), replace=False):
        r, c = visible[j]
        g[r, c] = ~g[r, c]
    big = np.full((480 * SS, 640 * SS), 235, np.uint8)
    m = int(PITCH * SS)
    x0, y0 = int(round((cx - 5 * PITCH) * SS)), int(round((cy - 5 * PITCH) * SS))
    big[y0:y0 + 10 * m, x0:x0 + 10 * m] = np.where(np.kron(g, np.ones((m, m), bool)), 40, 235)
    img = cv2.GaussianBlur(cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA), (0, 0), 0.8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32) + rng.normal(0, 3, (480, 640, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if hidden:
        x1, y1 = int(cx - 5 * PITCH) - 4, int(cy - 5 * PITCH) - 4
        img[y1:int(cy - 5 * PITCH + hidden * PITCH) + 1, x1:x1 + int(10 * PITCH) + 9] = (90, 230, 245)  # yellow sticky note
    return img


def candidates(cx, cy):
    d = np.arange(-8, 9) * 0.25 * PITCH
    dx, dy, sc = np.meshgrid(d, d, [0.96, 1.0, 1.04], indexing="ij")
    A = similarity(cx + dx.ravel(), cy + dy.ravel(), PITCH * sc.ravel(), 0.0)
    return A, dx.ravel(), dy.ravel(), sc.ravel()


def trial(hidden, wrong, seed):
    rng = np.random.default_rng(seed)
    cx, cy = 320 + rng.uniform(-1, 1), 240 + rng.uniform(-1, 1)
    img = photo(label(rng), cx, cy, hidden, wrong, rng)
    maps = Maps(img, PITCH)
    native = maps.native()
    A, dx, dy, sc = candidates(round(cx), round(cy))
    s = native.scores_affine(A, size=10, left_bar=True, threads=1)
    i = int(np.argmax(s))
    tx, ty = cx - round(cx), cy - round(cy)
    hit = np.hypot(dx[i] - tx, dy[i] - ty) <= 0.5 * PITCH
    far = np.hypot(dx - dx[i], dy - dy[i]) >= PITCH
    margin = s[i] - s[far].max()
    gray = float((BorderScan(img, PITCH, 10, maps=maps).samples_affine(A[i:i + 1]) == 0).sum())
    return hit, s[i], margin, gray


def main():
    print(f"# {a.views} views per row, VGA, 10x10 at {PITCH} px per module, 867 places each\n")
    print("| Hidden rows | Wrong border modules | Hit | Hit and score > 0 | Missed but score > 0 | Mean score | Mean margin | Mean gray border modules |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for wrong in (0, 3):
        for hidden in range(10):
            rs = [trial(hidden, wrong, s) for s in range(a.views)]
            hit = sum(r[0] for r in rs)
            pos = sum(r[0] and r[1] > 0 for r in rs)
            fp = sum((not r[0]) and r[1] > 0 for r in rs)
            print(f"| {hidden} | {wrong} | {hit}/{a.views} | {pos}/{a.views} | {fp}/{a.views} | {statistics.mean(r[1] for r in rs):.1f} | "
                  f"{statistics.mean(r[2] for r in rs):.1f} | {statistics.mean(r[3] for r in rs):.1f} |", flush=True)
    throughput()


def throughput():
    rng = np.random.default_rng(0)
    img = photo(label(rng), 320, 240, 0, 0, rng)
    t0 = time.perf_counter()
    maps = Maps(img, PITCH)
    prep = 1e3 * (time.perf_counter() - t0)
    native = maps.native()

    def run(n, threads):
        d = rng.uniform(-3, 3, (2, n)) * PITCH
        A = similarity(320 + d[0], 240 + d[1], PITCH * rng.uniform(0.95, 1.05, n), rng.uniform(-4, 4, n))
        t = time.perf_counter()
        native.scores_affine(A, size=10, left_bar=True, threads=threads)
        return 1e3 * (time.perf_counter() - t)

    print(f"\nImage preparation (Maps, once per image): {prep:.1f} ms\n")
    print("| Places | threads | ms | places per 100 ms |\n| ---: | ---: | ---: | ---: |")
    for threads in (1, 4, 8):
        for n in (1000, 10000, 100000):
            run(n, threads)
            ms = statistics.median(run(n, threads) for _ in range(5))
            print(f"| {n:,} | {threads} | {ms:.2f} | {100 * n / ms:,.0f} |", flush=True)

    # GIL: two Python threads each scoring 100,000 places on one thread, against the same work back to back.
    d = rng.uniform(-3, 3, (2, 100000)) * PITCH
    A = similarity(320 + d[0], 240 + d[1], PITCH, 0.0)
    f = lambda: native.scores_affine(A, size=10, left_bar=True, threads=1)
    f()
    t = time.perf_counter(); f(); f(); serial = 1e3 * (time.perf_counter() - t)
    ths = [threading.Thread(target=f) for _ in range(2)]
    t = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    two = 1e3 * (time.perf_counter() - t)
    print(f"\nGIL: two scorings back to back {serial:.1f} ms; in two Python threads {two:.1f} ms")


main()
