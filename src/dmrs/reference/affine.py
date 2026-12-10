"""Affine border search in NumPy: the reference for `NativeMaps.affine_places`.

A grid seen at an angle is sheared and squashed, not just turned. This search starts from many
rotated, scaled, squashed and sheared grids around the caller's center, keeps the best few whose
centers are spread apart, and lets each climb: every step tries nudging one of the six affine entries
up or down and keeps the best border score, halving the step sizes when nothing improves.

Both implementations enumerate starts in the same order, break ties by that order, and stop after the
same number of halvings, so they visit the same grids. Scores agree to rounding (about 1e-8), not
bit for bit, so two grids whose scores differ by less than that could be ranked differently.
"""

from __future__ import annotations

import numpy as np

HALVINGS = 6  # step halvings before a climb stops
ITERATIONS = 60  # most climbing steps per start
LINEAR_STEP = 0.03  # first step of the linear entries, in module_px
SHIFT_STEP = 0.25  # first step of the translation, in module_px


def start_grids(center, module_px, *, reach, step, degrees, scales, aspects, shears) -> np.ndarray:
    """Start affines (K, 2, 3) in the order both implementations use: dv, du, degree, scale, aspect, shear.

    The linear part is m R(theta) [[1/sqrt(a), h sqrt(a)], [0, sqrt(a)]] with m = module_px * scale:
    aspect a below 1 squashes rows, and shear h slants columns.
    """
    cx, cy = center
    offs = np.arange(-reach, reach + 1e-9, step)
    rows = []
    for dv in offs:
        for du in offs:
            for deg in degrees:
                t = np.radians(deg)
                c, s = np.cos(t), np.sin(t)
                for sc in scales:
                    m = module_px * sc
                    for a in aspects:
                        r = np.sqrt(a)
                        for h in shears:
                            k00, k01, k11 = 1 / r, h * r, r
                            rows.append([m * c * k00, m * (c * k01 - s * k11), cx + du * module_px,
                                         m * s * k00, m * (s * k01 + c * k11), cy + dv * module_px])
    return np.array(rows, float).reshape(-1, 2, 3)


def _best_turns(scan, A, left_bar):
    """(score, turn) arrays: the best quarter turn per grid, or turn 0 without the left bar."""
    if left_bar:
        s = scan.scores_affine_turns(A)
        k = np.argmax(s, axis=0)
        return s[k, np.arange(s.shape[1])], k
    s = scan.scores_affine(A)
    return s, np.zeros(len(s), int)


def _spread(A, order, count, apart):
    """Indices from `order` whose centers are at least `apart` px from every earlier pick."""
    picked = []
    for i in order:
        if all(np.hypot(A[i, 0, 2] - A[j, 0, 2], A[i, 1, 2] - A[j, 1, 2]) >= apart for j in picked):
            picked.append(int(i))
            if len(picked) == count:
                break
    return picked


def climb(scan, A, module_px, left_bar):
    """Coordinate ascent on the six affine entries from A; returns (score, turn, A)."""
    A = np.array(A, float)
    steps = np.array([[LINEAR_STEP, LINEAR_STEP, SHIFT_STEP]] * 2) * module_px
    s, k = _best_turns(scan, A[None], left_bar)
    best, turn = float(s[0]), int(k[0])
    halvings = 0
    for _ in range(ITERATIONS):
        cand = [A]
        for i in range(2):
            for j in range(3):
                for sign in (-1.0, 1.0):
                    C = A.copy()
                    C[i, j] += sign * steps[i, j]
                    cand.append(C)
        s, k = _best_turns(scan, np.array(cand), left_bar)
        j = int(np.argmax(s))
        if s[j] > best:
            A, best, turn = cand[j], float(s[j]), int(k[j])
        else:
            steps = steps * 0.5
            halvings += 1
            if halvings == HALVINGS:
                break
    return best, turn, A


def affine_places(scan, center, module_px, *, left_bar=True, reach=2.5, step=0.25, degrees=(0.0,),
                  scales=(1.0,), aspects=(1.0,), shears=(0.0,), starts=25, keep=10):
    """Best distinct grids near `center` after climbing: list of (score, turn, A), best first.

    `scan` is a `dmrs.borderscan.BorderScan` on the prepared image. Starts are ranked by border score and
    picked at least half a module apart; after climbing, results closer than half a module to a better
    one are dropped, and at most `keep` are returned.
    """
    A = start_grids(center, module_px, reach=reach, step=step, degrees=degrees, scales=scales,
                    aspects=aspects, shears=shears)
    s, _ = _best_turns(scan, A, left_bar)
    order = np.argsort(-s, kind="stable")
    out = [climb(scan, A[i], module_px, left_bar) for i in _spread(A, order, starts, 0.5 * module_px)]
    out.sort(key=lambda r: -r[0])  # stable: ties keep start order
    found = np.array([r[2] for r in out])
    return [out[i] for i in _spread(found, range(len(out)), keep, 0.5 * module_px)]

