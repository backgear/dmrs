"""Score the border of a symbol straight from an image, at as many grid positions as you like.

Placing a grid needs only the fixed border, not the codewords. `BorderScan`
prepares the image once (`sampling.Maps`: brightness against the local white,
the color and flat-cover rejections, the illumination-step rejection), then
reads just the border modules, at any number of candidate grids in one call.
A module the image cannot judge (a cover's color, a flat dark patch, a
shadow's edge, paper too dim) has zero evidence and adds nothing.

Cost: the per-image preparation dominates (about the cost of `soft_sampler`'s
setup); each position then costs 4 * (size - 1) lookups instead of size ** 2.
"""

from __future__ import annotations

import numpy as np

from .border import border
from .sampling import Maps


class BorderScan:
    def __init__(self, rect: np.ndarray, module_px: float, size: int = 10, *, left_bar: bool = True, maps: Maps | None = None):
        self.maps = Maps(rect, module_px) if maps is None else maps
        self.module_px = module_px
        self.size = size
        self.border = border(size, left_bar)

    def samples(self, cx, cy, sc=1.0) -> np.ndarray:
        """Signed evidence at border modules for grids centered at (cx, cy) px.

        cx, cy and sc broadcast to shape (K,); the result is (K, border modules), zero where unseen.
        """
        cx, cy, sc = np.broadcast_arrays(np.asarray(cx, float), np.asarray(cy, float), np.asarray(sc, float))
        cx, cy, sc = (a.reshape(-1, 1) for a in (cx, cy, sc))
        m = self.module_px * sc
        x = np.round(cx + (self.border.cols[None, :] - self.size / 2 + 0.5) * m).astype(int)
        y = np.round(cy + (self.border.rows[None, :] - self.size / 2 + 0.5) * m).astype(int)
        return self.maps.read(x, y, m)

    def scores(self, cx, cy, sc=1.0) -> np.ndarray:
        """Nats of border evidence for each grid, shape (K,)."""
        return self.border.score_samples(self.samples(cx, cy, sc))

    def score(self, cx: float, cy: float, sc: float = 1.0) -> float:
        return float(self.scores(cx, cy, sc)[0])

    def samples_affine(self, A: np.ndarray) -> np.ndarray:
        """Signed evidence at border modules for grids given by affine maps, shape (K, 2, 3).

        A[k] sends a module's (column, row) index, centered so the symbol's middle is (0, 0), to image pixels:
        (x, y) = A[k] @ (col - size / 2 + 0.5, row - size / 2 + 0.5, 1). Rotation, skew, scale and shift
        are all in A. The module's sampling patch stays an axis-aligned square of the nominal module size,
        which is fine for a few degrees of turn: its corners then move by well under a quarter module.
        """
        A = np.asarray(A, float).reshape(-1, 2, 3)
        u = self.border.cols.astype(float) - self.size / 2 + 0.5
        v = self.border.rows.astype(float) - self.size / 2 + 0.5
        x = A[:, 0, 0:1] * u + A[:, 0, 1:2] * v + A[:, 0, 2:3]
        y = A[:, 1, 0:1] * u + A[:, 1, 1:2] * v + A[:, 1, 2:3]
        return self.maps.read(np.round(x).astype(int), np.round(y).astype(int), self.module_px)

    def scores_affine(self, A: np.ndarray) -> np.ndarray:
        return self.border.score_samples(self.samples_affine(A))

    def scores_affine_turns(self, A: np.ndarray) -> np.ndarray:
        """Scores of each place against the border turned 0 to 3 quarter turns, shape (4, K); samples are read once."""
        return self.border.turn_scores(self.samples_affine(A))


def similarity(cx, cy, scale, degrees, shear=0.0) -> np.ndarray:
    """Affine maps (K, 2, 3) for grids centered at (cx, cy), module size `scale` px, turned by `degrees`; `shear` skews x by y."""
    cx, cy, scale, degrees, shear = np.broadcast_arrays(*(np.asarray(a, float) for a in (cx, cy, scale, degrees, shear)))
    t = np.radians(degrees)
    c, s_ = np.cos(t) * scale, np.sin(t) * scale
    A = np.zeros(cx.shape + (2, 3))
    A[..., 0, 0], A[..., 0, 1], A[..., 0, 2] = c, -s_ + shear * c, cx
    A[..., 1, 0], A[..., 1, 1], A[..., 1, 2] = s_, c + shear * s_, cy
    return A.reshape(-1, 2, 3)
