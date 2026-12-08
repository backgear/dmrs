"""Estimate grid pitch and phase from image edges before scoring whole-module offsets.

Every module boundary has the same pitch, whatever the encoded text. The edge
phase fixes the fractional offset; a border judge must still choose the integer
offset. These helpers expect an upright image. `locate(strategy="phase")`
straightens the image first, then uses native phase estimation and border search.
The default `locate` strategy remains the dense grid.
"""

import time

import cv2
import numpy as np

from .generic import spec
from .search import search


def phases(image: np.ndarray, cx: float, cy: float, module_px: float, *, half: float = 6.0,
           spread: float = 0.06, steps: int = 31, native: bool = False) -> tuple[float, float, float, float]:
    """Return (pitch, x boundary, y boundary, strength) near an estimated grid.

    `native=True` runs the pitch/phase scan in Rust; OpenCV still prepares edges.
    Boundaries are image coordinates modulo one module. Strength is edge
    coherence, not a probability of a valid symbol. A blank patch returns zero
    strength. `half` is the half-width of the inspected patch in modules.
    """
    if (not np.isfinite([cx, cy, module_px, half, spread]).all()
            or module_px <= 0 or half <= 0 or not 0 < spread < 1
            or not isinstance(steps, int) or steps < 3):
        raise ValueError("finite center, positive pitch/half, 0 < spread < 1 and steps >= 3 required")
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lg = cv2.GaussianBlur(np.log(g + 10.0), (0, 0), 1.0)
    gx = np.abs(cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3))
    H, W = g.shape
    x0, x1 = max(0, round(cx - half * module_px)), min(W, round(cx + half * module_px))
    y0, y1 = max(0, round(cy - half * module_px)), min(H, round(cy + half * module_px))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("phase patch does not intersect the image")
    wx, wy = gx[y0:y1, x0:x1].sum(axis=0), gy[y0:y1, x0:x1].sum(axis=1)
    if native:
        from ._native import edge_phases

        return edge_phases(wx.astype(float), wy.astype(float), x0, y0, module_px, spread, steps)
    if wx.sum() + wy.sum() == 0:
        return float(module_px), 0.0, 0.0, 0.0
    xs, ys = np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float)
    ms = module_px * np.linspace(1 - spread, 1 + spread, steps)
    P = np.abs((wx * np.exp(2j * np.pi * xs / ms[:, None])).sum(1)) ** 2 + np.abs(
        (wy * np.exp(2j * np.pi * ys / ms[:, None])).sum(1)) ** 2
    k = int(np.argmax(P))
    m = ms[k]
    if 0 < k < steps - 1 and (d := P[k - 1] - 2 * P[k] + P[k + 1]) < 0:
        m += 0.5 * (P[k - 1] - P[k + 1]) / d * (ms[1] - ms[0])
    sx = (wx * np.exp(2j * np.pi * xs / m)).sum()
    sy = (wy * np.exp(2j * np.pi * ys / m)).sum()
    strength = (abs(sx) + abs(sy)) / (wx.sum() + wy.sum() + 1e-9)
    return float(m), float(np.angle(sx) / (2 * np.pi) * m), float(np.angle(sy) / (2 * np.pi) * m), float(strength)


def place_by_phase(image, sample, judge, start, module_px, *, size=10, deadline=None, reach=2):
    """Return (Found, coherence) after integer-offset search and local refinement.

    `sample(cx, cy, scale)` returns signed evidence; `judge(view, floor)` has the
    same contract as `dmrs.search.search`. Use a border judge rather than the
    best decoded text: choosing among many texts at many positions rewards luck.
    At least one integer offset is tried even with a spent deadline. The result
    then records the timeout; the caller decides whether to decode it.
    """
    spec(size)
    if (not np.isfinite([*start, module_px]).all() or module_px <= 0 or start[2] <= 0
            or not isinstance(reach, int) or reach < 0):
        raise ValueError("finite start, positive scale/pitch and nonnegative integer reach required")
    cx, cy, sc = start
    m, bx, by, strength = phases(image, cx, cy, module_px * sc, half=size / 2 + 1)
    left = bx + round((cx - size / 2 * m - bx) / m) * m
    top = by + round((cy - size / 2 * m - by) / m) * m
    centers = [(left + size / 2 * m + i * m, top + size / 2 * m + j * m)
               for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)]
    centers.sort(key=lambda p: np.hypot(p[0] - cx, p[1] - cy))
    best, best_at = -np.inf, None
    for x, y in centers:
        if deadline is not None and best_at is not None and time.monotonic() > deadline:
            break
        at = (x, y, m / module_px)
        score, _ = judge(sample(*at), best)
        if best_at is None or score > best:
            best, best_at = score, at
    found = search(sample, judge, *best_at, m, deadline=deadline, reach=0.25, step=0.125,
                   scales=(1.0, 0.98, 1.02))
    return found, strength
