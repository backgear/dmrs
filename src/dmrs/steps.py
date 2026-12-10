"""Module evidence from dark-light transitions across module boundaries.

`Maps` judges each module against a local white. A translucent cover such as blue tape breaks that judgment:
it dims and tints everything under it and scatters light into the ink, so the local white is wrong and the
cover's color makes those modules unjudgeable. Most of them are then set aside.

The boundary between two neighboring modules carries different evidence. In log brightness, a tint that
multiplies both sides cancels out of their difference, so the step across the boundary still says "same",
"darker after", or "brighter after" under the cover. The steps only relate neighbors; the fixed border anchors
them to absolute colors.

The path from image to evidence:

1. For every boundary of the placed grid, take the step in log brightness in each color channel, from the
   middle of one module's edge band to the other's.
2. Find the cover (color far from the paper's, as `Maps` does with `chroma_max`). A module the cover's edge cuts
   is occluded: it and its boundaries say nothing. A boundary between a covered and an uncovered module says
   nothing either.
3. Project each boundary's three channel steps onto their local principal color direction, so a cover that
   hides the transitions in one channel (red, under blue tape) does not drown the others.
4. Scale each step by the contrast of nearby boundaries on the same side of the cover. Where the transitions do
   not stand `contrast` noise widths above the flat boundaries, the steps say nothing: under an opaque cover
   the "steps" are noise, and rescaling would turn that noise into evidence.
5. Combine the boundaries with the known border by loopy belief propagation, and return per-module log-odds.

The result has the same contract as `Place.weights`: positive white, negative black, exactly zero for a module
with no evidence. The per-module values come from shared boundaries, so they are not independent; the decoder
treats them as if they were, which makes the margins optimistic. Steps also need an accurate grid: a boundary
sampled a quarter module off measures the inside of a module, not its edge.

OpenCV prepares the image planes; the per-boundary work runs in Rust (`dmrs.rust.step_evidence`) when
the extension is built and in NumPy (`dmrs.reference.steps`) otherwise.
"""

from __future__ import annotations

import numpy as np

from .reference.steps import CHROMA_MAX, STEP_CLIP, _edges, _ring_expectation

try:
    from .rust import step_border, step_evidence
except ImportError:
    from .reference.steps import step_border, step_evidence


def cover_mask(image: np.ndarray, chroma_max: float = CHROMA_MAX) -> np.ndarray:
    """True where the color is far from the paper's (Lab a, b distance), as `Maps(chroma_max=...)` judges it."""
    import cv2

    lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 2.0)
    bright = lab[..., 0] >= np.percentile(lab[..., 0], 80)
    paper = np.median(lab[bright][:, 1:], axis=0)
    return np.hypot(lab[..., 1] - paper[0], lab[..., 2] - paper[1]) > chroma_max


def _prepare(image, chroma_max):
    """The whole-image planes both paths share, made with OpenCV: blurred log brightness per channel, and
    the cover mask as float32 0/1."""
    return _planes(image), cover_mask(image, chroma_max).astype(np.float32)


def _planes(image):
    import cv2

    logs = np.log(image.astype(np.float32) + 10.0)
    return [cv2.GaussianBlur(np.ascontiguousarray(logs[..., i]), (0, 0), 0.7) for i in range(3)]


def _evidence(image, A, n, border, contrast, chroma_max):
    if not np.isfinite(contrast) or contrast <= 0:
        raise ValueError("contrast must be positive and finite")
    planes, cov = _prepare(image, chroma_max)
    border = np.zeros((n, n), bool) if border is None else np.asarray(border, bool)
    return step_evidence(np.stack(planes), cov, np.asarray(A, float), n, border, contrast)


def boundary_steps(image: np.ndarray, A: np.ndarray, size: int, *, contrast: float = 2.0,
                   chroma_max: float = CHROMA_MAX):
    """Measured steps for every boundary, for inspection and figures.

    -> (pairs, midpoints, step, scale, noise, kept, region): `pairs` (boundaries, 2) module indices (before,
    after, row-major), `midpoints` in (row, col) module units, `step` the projected log-brightness step
    (positive: brighter after), `scale` the local contrast, `noise` the local noise width, `kept` whether the
    boundary counts as evidence, `region` per module 1 under the cover, 0 clear, -1 cut by its edge. `A` maps
    centered grid coordinates (column, row) to image pixels, as `Place` stores it.
    """
    pairs, mid = _edges(size)
    s, scale, noise, keep, region, _ = _evidence(image, A, size, None, contrast, chroma_max)
    return pairs, mid, s, scale, noise, keep, region.astype(int)


def step_weights(image: np.ndarray, A: np.ndarray, size: int, border: np.ndarray, *, contrast: float = 2.0,
                 chroma_max: float = CHROMA_MAX) -> np.ndarray:
    """(size, size) signed log-odds from boundary steps, in the grid's own orientation.

    `border` is the fixed border pattern in that orientation (True = black). `contrast` is how many noise
    widths the local transitions must stand above flat boundaries before any step there counts: lower reads
    fainter covers, higher sets more aside. Positive white, negative black, zero where nothing was measured.
    """
    return _evidence(image, A, size, border, contrast, chroma_max)[-1]


def border_scores(image: np.ndarray, A: np.ndarray, size: int, *, left_bar: bool = True,
                  clip: float = STEP_CLIP) -> np.ndarray:
    """Border evidence from boundary steps for grids A (K, 2, 3) on `image`: (4, K) nats, one row per
    quarter turn of the pattern (only row 0 without the left bar; the others are -inf).

    Each boundary between two modules of known color, the quiet zone and the border ring, votes by how
    much better its step fits the expected colors than the average color pair, clipped to +-`clip` nats.
    Where `Maps` judges a module's level, this reads the transition, so a blurred thin bar that is gray at
    its middle still counts. The scale is set by the grid's own strongest steps, so the scores of one grid
    are comparable across turns and nearby placements, not across images.
    """
    return step_border(np.stack(_planes(image)), np.asarray(A, float).reshape(-1, 2, 3), size, left_bar=left_bar, clip=clip)


STEP_BAR = 0.45  # nats per boundary of known colors: the suggested bar for spending a decode


def border_bar(size: int, left_bar: bool = True) -> float:
    """The suggested least `border_scores` value worth decoding: `STEP_BAR` nats per boundary of known colors.

    On one photo of 13 codes, with estimates off by 0.7-1.45x in module size and up to 4.2 modules in
    center (637 trials), the right grids scored at least 41.6 and the 110 unique wrong decodes at most 50.2,
    against a bar of 54 for 10x10. The bar was chosen after seeing those numbers; it is a measured split on
    one photo, not a guarantee.
    """
    e = _ring_expectation(size, 0, left_bar)
    pairs, _ = _edges(size + 2)
    return STEP_BAR * int(((e[pairs[:, 0]] >= 0) & (e[pairs[:, 1]] >= 0)).sum())
