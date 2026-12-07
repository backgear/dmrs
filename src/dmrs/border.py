"""Rank grid hypotheses by fixed-border evidence, independent of the text.

Every view uses signed log-odds: positive white, negative black, zero neutral.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from .evidence import log_scores, validate
from .generic import spec


class Border:
    """Store the positions and expected colors of a symbol's fixed border."""

    def __init__(self, size: int, left_bar: bool = True):
        sp = spec(size)
        self.size = size
        self.left_bar = left_bar
        self._pattern = sp.border()
        keep = sp.placing.copy()
        if not left_bar:
            keep[:, 0] = False
        self.rows, self.cols = np.nonzero(keep)
        self.black = sp.border()[keep]

    def __len__(self):
        return len(self.rows)

    def score_samples(self, samples):
        """Score evidence of shape (..., border modules); zero contributes nothing."""
        black, white = log_scores(samples)
        return np.where(self.black, black, white).sum(axis=-1)

    def turn_scores(self, samples):
        """Score the same border samples against the pattern turned 0, 1, 2 and 3 quarter turns: shape (4, ...).

        The ring of border positions is the same square whichever way the label is turned, so one set of samples
        scores all four: only the expected colors move. Entry k is the score if the view shows the label turned by
        k counter-clockwise quarter turns (as `np.rot90(label, k)` would); straighten that view with
        `np.rot90(view, -k)`. Needs the full border (`left_bar=True`): without it the ring is not symmetric.
        """
        if not self.left_bar:
            raise ValueError("turn_scores needs the full border (left_bar=True)")
        black, white = log_scores(samples)
        out = []
        for k in range(4):
            expect = np.rot90(self._pattern, k)[self.rows, self.cols]
            out.append(np.where(expect, black, white).sum(axis=-1))
        return np.stack(out)

    def score(self, view):
        return float(self.score_samples(validate(view)[self.rows, self.cols]))

    def scores(self, canvas, dy, dx):
        """Score top-left offsets in a canvas; out-of-bounds samples are neutral."""
        canvas = validate(canvas)
        r = self.rows[None, :] + np.asarray(dy)[:, None]
        c = self.cols[None, :] + np.asarray(dx)[:, None]
        inside = (r >= 0) & (r < canvas.shape[0]) & (c >= 0) & (c < canvas.shape[1])
        samples = np.where(inside, canvas[np.clip(r, 0, canvas.shape[0] - 1), np.clip(c, 0, canvas.shape[1] - 1)], 0.0)
        return self.score_samples(samples)


@cache
def border(size: int, left_bar: bool = True):
    return Border(size, left_bar)


def border_score(size: int, view):
    return border(size).score(view)
