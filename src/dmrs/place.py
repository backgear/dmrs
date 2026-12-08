"""The short path from a photo to a reading: find the grid, check its border, decode, verify.

A caller usually knows roughly where the label is and how big a module is. `locate` takes that
estimate and does the rest of the placing: the turn (any angle, including a quarter turn), small
errors in center and module size, and a report on the border. `Place.decode` returns a `Reading`;
`Reading.verify` answers "is this the printed text?" with yes, no or cannot tell.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .generic import Spec, spec

SCALES = (0.92, 0.96, 1.0, 1.04, 1.08)  # module-size factors tried around the estimate
REACH = 1.5  # modules, center error tried either way
STEP = 0.125  # modules
TURN_SLACK = (-1.0, 0.0, 1.0)  # degrees tried around the estimated turn


@dataclass(frozen=True)
class BorderReport:
    """How the fixed border reads at a place.

    `score` is nats of evidence for this place; zero means no evidence either way, and gray modules add
    nothing. `agree`, `gray` and `wrong` count border modules whose evidence matches, is absent, or
    contradicts the border pattern. `margin` is the score minus the best place at least one module away:
    small means another place fits nearly as well.
    """

    score: float
    agree: int
    gray: int
    wrong: int
    margin: float

    @property
    def worth_decoding(self) -> bool:
        """A positive score is the suggested bar for spending a decode ([border page](border.md))."""
        return self.score > 0


@dataclass(frozen=True)
class Reading:
    """What `decode` found: every codeword within the margin, best first."""

    spec: Spec
    matches: list
    examined: int
    llr: np.ndarray

    @property
    def capped(self) -> bool:
        return bool(getattr(self.matches, "capped", False))

    @property
    def unique(self) -> bool:
        """One codeword in reach: a clear winner, not yet an acceptance."""
        return len(self.matches) == 1 and not self.capped

    @property
    def text(self) -> str | None:
        """The best codeword's ASCII-mode text, or None if it is not text."""
        if not self.matches:
            return None
        return self.spec.text_of(list(self.matches[0].codeword[: self.spec.nd]))

    def verify(self, text: str, margin: float = 10.0) -> str:
        """"yes" if `text` is the only codeword within the margin, "no" if it is at least `margin` nats behind
        the best, else "cannot tell" (other codewords are plausible, or the list was capped)."""
        from .regret import bits_of, regret_of

        expected = tuple(self.spec.codewords(text))
        if not self.matches:
            return "cannot tell"
        behind = (regret_of(self.llr, bits_of(expected)) - self.matches[0].regret) / 2
        if behind >= margin:
            return "no"
        if self.unique and tuple(self.matches[0].codeword) == expected:
            return "yes"
        return "cannot tell"


class Place:
    """A grid placed on a photo, with its border report. Made by `locate`."""

    def __init__(self, maps, size: int, A: np.ndarray, turn: int, border: BorderReport, offset: tuple[int, int],
                 rot: np.ndarray, estimate: float):
        self._maps, self.size, self._A, self.turn, self.border = maps, size, A, turn, border
        self._offset, self._rot, self._estimate = offset, rot, estimate

    @property
    def center(self) -> tuple[float, float]:
        """Image pixel of the symbol's middle."""
        import cv2

        inv = cv2.invertAffineTransform(self._rot)
        x, y = inv @ np.array([self._A[0, 2], self._A[1, 2], 1.0])
        return float(x + self._offset[0]), float(y + self._offset[1])

    @property
    def module_px(self) -> float:
        return float(np.hypot(self._A[0, 0], self._A[1, 0]))

    @property
    def degrees(self) -> float:
        """Degrees the photo was turned to put the label upright (ignoring the quarter turn); positive is counter-clockwise."""
        return self._estimate + float(np.degrees(np.arctan2(self._A[1, 0], self._A[0, 0])))

    def weights(self) -> np.ndarray:
        """(size, size) signed log-odds in the label's own orientation: positive white, negative black, zero unknown."""
        n = self.size
        u = np.arange(n) - n / 2 + 0.5
        cols, rows = np.meshgrid(u, u)
        A = self._A
        x = np.round(A[0, 0] * cols + A[0, 1] * rows + A[0, 2]).astype(int)
        y = np.round(A[1, 0] * cols + A[1, 1] * rows + A[1, 2]).astype(int)
        grid = self._maps.read(x, y, self.module_px)
        return np.rot90(grid, -self.turn)

    def decode(self, **options) -> Reading:
        """Decode this place. `options` go to `dmrs.regret.decode` (margin, max_order, known, ...)."""
        from .regret import decode, llr_of

        sp = spec(self.size)
        y = llr_of(sp, np.ascontiguousarray(self.weights()))
        matches, examined = decode(sp, y, **options)
        return Reading(sp, matches, examined, y)

    def verify(self, text: str, margin: float = 10.0, **options) -> str:
        """Decode and answer whether `text` is what the image shows: "yes", "no" or "cannot tell"."""
        return self.decode(margin=margin, **options).verify(text, margin)


def locate(image: np.ndarray, size: int, center: tuple[float, float], module_px: float, *,
           left_bar: bool = True, maps: dict | None = None, deadline: float | None = None,
           strategy: str = "grid") -> Place:
    """Place a `size`×`size` grid on `image` (BGR) near `center` (x, y pixels) with modules about `module_px` wide.

    The estimates need only be good to about a module and ten percent. The turn is found from the image
    (modulo a quarter turn, which the border then settles), so the caller gives no angle. `left_bar=False` is for
    symbols with a thin left bar; the quarter turn is then not searched. `maps` is a dict of
    `dmrs.sampling.Maps` options (`sat_max`, `white_span`, `chroma_max`) for photos with a colored cover.
    `deadline` is a `time.monotonic()` value: batches of places run likeliest first, and the rest are skipped
    once it passes (at least one batch always runs). `strategy="phase"` uses native
    edge-phase placement after straightening instead of the default dense grid.
    It searches whole-module offsets, then refines position, pitch and residual turn.
    """
    import cv2

    from .border import border as border_of
    from .borderscan import BorderScan, similarity
    from .orient import dominant_angle, straighten
    from .sampling import Maps

    spec(size)
    if strategy not in ("grid", "phase"):
        raise ValueError("strategy must be 'grid' or 'phase'")
    if not np.isfinite([*center, module_px]).all() or module_px <= 0:
        raise ValueError("center and module_px must be finite, module_px positive")
    half = int(np.ceil((size / 2 + REACH + 4) * module_px * 1.1))
    cx, cy = center
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_REPLICATE)
    crop = padded[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
    est = dominant_angle(crop)
    h = crop.shape[0]
    rot = cv2.getRotationMatrix2D((h / 2, h / 2), est, 1.0)  # what straighten applies, kept to map back
    crop = straighten(crop, est)  # patches are axis-aligned, so the grid is read from an upright copy
    mp = Maps(crop, module_px, **(maps or {}))
    scan = BorderScan(crop, module_px, size, left_bar=left_bar, maps=mp)
    lx, ly = rot @ np.array([cx - x0, cy - y0, 1.0])
    best, seen_x, seen_y, seen_s = None, [], [], []
    if strategy == "phase":
        from .phase import phases

        pitch, bx, by, _ = phases(crop, lx, ly, module_px, half=size / 2 + 1, native=True)
        native = mp.native()
        budget = None if deadline is None else deadline - time.monotonic()
        rows, _ = native.phase_places((lx, ly), (pitch, bx, by), size=size,
                                       left_bar=left_bar, budget=budget)
        values = np.array(rows)
        j = int(np.argmax(values[:, 0]))
        score, x, y, pitch, degrees, turn = rows[j]
        best = (score, similarity(x, y, pitch, degrees)[0], turn)
        seen_x.append(values[:, 1]), seen_y.append(values[:, 2]), seen_s.append(values[:, 0])
    else:
        shifts = np.arange(-REACH, REACH + 1e-9, STEP) * module_px
        gx, gy = np.meshgrid(lx + shifts, ly + shifts)
        gx, gy = gx.ravel(), gy.ravel()
        # likeliest batches first, so a deadline cuts the least likely
        batches = sorted(((dt, sc) for dt in TURN_SLACK for sc in SCALES), key=lambda b: (abs(b[0]), abs(b[1] - 1.0)))
        for i, (dt, sc) in enumerate(batches):
            if deadline is not None and i and time.monotonic() > deadline:
                break
            A = similarity(gx, gy, module_px * sc, dt)
            if left_bar:
                sc_k = scan.scores_affine_turns(A)
                k = np.argmax(sc_k, axis=0)
                s = sc_k[k, np.arange(sc_k.shape[1])]
            else:
                s = scan.scores_affine(A)
                k = np.zeros(len(s), int)
            seen_x.append(gx), seen_y.append(gy), seen_s.append(s)
            j = int(np.argmax(s))
            if best is None or s[j] > best[0]:
                best = (float(s[j]), A[j], int(k[j]))
    score, A, turn = best
    # margin: over the best place at least a module away
    far = np.hypot(np.concatenate(seen_x) - A[0, 2], np.concatenate(seen_y) - A[1, 2]) >= module_px
    runner = float(np.concatenate(seen_s)[far].max()) if far.any() else -np.inf
    margin = float(score - runner) if np.isfinite(runner) else float("inf")
    samples = scan.samples_affine(A)[0]
    expect = np.rot90(spec(size).border(), turn)[scan.border.rows, scan.border.cols] if left_bar else scan.border.black
    seen = samples != 0
    agree = int((seen & ((samples < 0) == expect)).sum())
    wrong = int((seen & ((samples < 0) != expect)).sum())
    report = BorderReport(float(score), agree, int((~seen).sum()), wrong, margin)
    return Place(mp, size, A, turn, report, (x0, y0), rot, est)
