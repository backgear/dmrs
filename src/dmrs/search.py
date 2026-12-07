"""Find the module grid: try positions near a first guess, keep the one that reads best.

A module is under 1 mm across, and a grid placed a third of a module off
reads neighbors' halves. The caller's first estimate (from the label's
outline, say) is rarely that good. But only on the grid do the modules
form a valid symbol, so the reading's own evidence says where the grid
is. Positions are tried nearest first, so a deadline that cuts the
search short still leaves the likeliest ones done.

Picking the best position is a search over many views, and the best of
many has a better score by luck alone. The margin needed for an answer
(14 nats, about 1.2 million to 1) is set high enough to cover that.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

STEP = 0.125  # modules
REACH = 0.5  # modules either way
SCALES = (1.0, 0.98, 1.02)


@dataclass(frozen=True)
class Found:
    result: Any  # the judge's result at the best position
    score: float
    at: tuple[float, float, float]  # x, y, scale
    tried: int
    timed_out: bool


def search(sample: Callable[[float, float, float], np.ndarray], judge: Callable[[np.ndarray, float], tuple[float, Any]],
           x: float, y: float, scale: float, module_px: float, *, deadline: float | None = None,
           reach: float = REACH, step: float = STEP, scales=SCALES) -> Found:
    """sample(x, y, scale) gives a view; judge(view, floor) gives (score, result). Keeps the best score.

    `floor` is the best score so far: a judge that can tell cheaply that
    a view cannot beat it may return (-inf, None) without the full work.
    """
    scales = tuple(scales)
    if not np.isfinite([x, y, scale, module_px, reach, step]).all():
        raise ValueError("search parameters must be finite")
    if step <= 0 or reach < 0 or module_px <= 0 or scale <= 0:
        raise ValueError("step, module_px and scale must be positive; reach must be nonnegative")
    if not scales or not np.isfinite(scales).all() or any(s <= 0 for s in scales):
        raise ValueError("scales must contain positive finite factors")
    offs = np.arange(-reach, reach + 1e-9, step) * module_px
    grid = sorted(((dx, dy, ds) for ds in scales for dx in offs for dy in offs),
                  key=lambda p: (abs(p[2] - 1.0), np.hypot(p[0], p[1])))
    best: Found | None = None
    for i, (dx, dy, ds) in enumerate(grid):
        if deadline is not None and i and time.monotonic() > deadline:
            return Found(best.result, best.score, best.at, i, True)
        at = (x + dx, y + dy, scale * ds)
        s, r = judge(sample(*at), best.score if best is not None else -np.inf)
        if best is None or s > best.score:
            best = Found(r, s, at, i + 1, False)
    return Found(best.result, best.score, best.at, len(grid), False)
