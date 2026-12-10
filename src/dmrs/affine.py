"""Place a grid that the camera saw at an angle: sheared and squashed, not only turned.

A code photographed off-axis is an affine image of a square, to a good approximation over its small
area. On one photo of bins, the codes were sheared 5-25 degrees and squashed to about 0.7 of their width,
and a turned-square grid could not fit them however it was shifted or scaled.

`affine_places` starts from many grids around the caller's center, turned, scaled, squashed and sheared,
ranks them by the fixed border (`dmrs.borderscan`), and lets the best few that are spread apart climb on
all six affine entries. It returns the best distinct results; `dmrs.place.locate(strategy="affine")`
then re-ranks those by boundary steps (`dmrs.steps.border_scores`), which read a blurred thin border
bar as an edge where `Maps` reads it as gray.

Cost: the default start set is about 276,000 grids, each scoring the border's 36 modules (for 10x10), and
60 climbs of up to 60 steps. Ranking the starts dominates. On a laptop, one `locate` took about 1.8 s on
one thread and 0.35 s with `threads=8`; the NumPy reference is several times slower.

The search reaches about 2.5 modules from the center estimate and 0.8-1.25 times the module size. On
one photo of 13 codes, estimates within those bounds read most codes; at 0.7x or 1.45x none read, and
at 3-4 modules off few did.
"""

from __future__ import annotations

import numpy as np

DEGREES = (-4.0, -2.0, 0.0, 2.0, 4.0)  # after straightening, so the residual turn is small
SCALES = (0.8, 0.9, 1.0, 1.1, 1.25)
ASPECTS = (0.7, 0.84, 1.0, 1.19, 1.43)  # row spacing over column spacing
SHEARS = (-0.3, -0.15, 0.0, 0.15, 0.3)  # column slant, tangent of the angle
REACH = 2.5  # modules either way from the center estimate
STEP = 0.25  # modules between start centers
STARTS = 60
KEEP = 20


def affine_places(maps, size: int, center, *, left_bar: bool = True, reach: float = REACH, step: float = STEP,
                  degrees=DEGREES, scales=SCALES, aspects=ASPECTS, shears=SHEARS, starts: int = STARTS,
                  keep: int = KEEP, threads: int = 1) -> list[tuple[float, int, np.ndarray]]:
    """Distinct grids near `center` (x, y px on the maps' image), best border first: (score, turn, A).

    `maps` is a prepared `dmrs.sampling.Maps`; its module size is the estimate the search is built
    around, and the sampling patch size. A is (2, 3): (x, y) = A @ (col - size/2 + 0.5, row - size/2 + 0.5, 1).
    `turn` is the quarter turn of the border pattern, as in `Place.turn`. `threads` is used only by the
    native search.
    """
    opts = dict(reach=reach, step=step, degrees=tuple(map(float, degrees)), scales=tuple(map(float, scales)),
                aspects=tuple(map(float, aspects)), shears=tuple(map(float, shears)), starts=starts, keep=keep)
    try:
        from .rust import NativeMaps  # noqa: F401
    except ImportError:
        from .borderscan import BorderScan
        from .reference.affine import affine_places as reference

        scan = BorderScan(np.zeros((1, 1, 3), np.uint8), maps.module_px, size, left_bar=left_bar, maps=maps)
        return reference(scan, center, maps.module_px, left_bar=left_bar, **opts)
    rows = maps.native().affine_places(tuple(map(float, center)), size=size, left_bar=left_bar,
                                       threads=threads, **{k: list(v) if isinstance(v, tuple) else v
                                                           for k, v in opts.items()})
    return [(score, turn, np.array(a, float).reshape(2, 3)) for score, turn, a in rows]
