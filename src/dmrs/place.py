"""The short path from a photo to a reading: find the grid, check its border, decode, verify.

A caller usually knows roughly where the code is and how big a module is. `locate` takes that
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
    bar: float = 0.0

    @property
    def worth_decoding(self) -> bool:
        """Whether the score clears `bar`, the suggested bar for spending a decode ([Locating Codes](searching.md)):
        zero for the `Maps` border score, and for `strategy="affine"` an average vote per boundary (see
        `dmrs.steps.border_bar`)."""
        return self.score > self.bar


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
                 rot: np.ndarray, estimate: float, crop: np.ndarray | None = None, chroma_max: float | None = None):
        self._maps, self.size, self._A, self.turn, self.border = maps, size, A, turn, border
        self._offset, self._rot, self._estimate = offset, rot, estimate
        self._crop, self._chroma_max = crop, chroma_max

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
        """Degrees the photo was turned to put the code upright (ignoring the quarter turn); positive is counter-clockwise."""
        return self._estimate + float(np.degrees(np.arctan2(self._A[1, 0], self._A[0, 0])))

    def weights(self, evidence: str = "maps", contrast: float = 2.0) -> np.ndarray:
        """(size, size) signed log-odds in the code's own orientation: positive black, negative white, zero unknown.

        `evidence="maps"` judges each module against its local white (`dmrs.sampling.Maps`). `evidence="steps"`
        reads the dark-light transitions across module boundaries instead (`dmrs.steps`): slower, but it reads
        through translucent covers, shadows and faint print where `Maps` sets modules aside. It needs an
        accurate grid. `contrast` is how many noise widths the local transitions must stand above flat
        boundaries before steps there count; it applies only to steps.
        """
        if evidence == "steps":
            return self._step_weights(contrast)
        if evidence != "maps":
            raise ValueError("evidence must be 'maps' or 'steps'")
        n = self.size
        u = np.arange(n) - n / 2 + 0.5
        cols, rows = np.meshgrid(u, u)
        A = self._A
        x = np.round(A[0, 0] * cols + A[0, 1] * rows + A[0, 2]).astype(int)
        y = np.round(A[1, 0] * cols + A[1, 1] * rows + A[1, 2]).astype(int)
        grid = self._maps.read(x, y, self.module_px)
        return np.rot90(grid, -self.turn)

    def _step_weights(self, contrast: float) -> np.ndarray:
        from .steps import CHROMA_MAX, step_weights

        if self._crop is None:
            raise ValueError("this place has no image to read steps from")
        border = np.rot90(spec(self.size).border(), self.turn)  # the pattern as it lies on the grid
        chroma = CHROMA_MAX if self._chroma_max is None else self._chroma_max
        grid = step_weights(self._crop, self._A, self.size, border, contrast=contrast, chroma_max=chroma)
        return np.rot90(grid, -self.turn)

    def decode(self, evidence: str = "maps", contrast: float = 2.0, **options) -> Reading:
        """Decode this place. `evidence` and `contrast` choose the module evidence (see `weights`); the other
        `options` go to `dmrs.regret.decode` (margin, max_order, known, ...)."""
        from .regret import decode, llr_of

        sp = spec(self.size)
        y = llr_of(sp, np.ascontiguousarray(self.weights(evidence, contrast)))
        matches, examined = decode(sp, y, **options)
        return Reading(sp, matches, examined, y)

    def verify(self, text: str, margin: float = 10.0, **options) -> str:
        """Decode and answer whether `text` is what the image shows: "yes", "no" or "cannot tell"."""
        return self.decode(margin=margin, **options).verify(text, margin)


def locate(image: np.ndarray, size: int, center: tuple[float, float], module_px: float, *,
           left_bar: bool = True, maps: dict | None = None, deadline: float | None = None,
           strategy: str = "grid", search: dict | None = None) -> Place:
    """Place a `size`×`size` grid on `image` (BGR) near `center` (x, y pixels) with modules about `module_px` wide.

    The estimates need only be good to about a module and ten percent. The turn is found from the image
    (modulo a quarter turn, which the border then settles), so the caller gives no angle. `left_bar=False` is for
    symbols with a thin left bar; the quarter turn is then not searched. `maps` is a dict of
    `dmrs.sampling.Maps` options (`sat_max`, `white_span`, `chroma_max`) for photos with a colored cover.
    `deadline` is a `time.monotonic()` value: batches of places run likeliest first, and the rest are skipped
    once it passes (at least one batch always runs). `strategy="phase"` uses native
    edge-phase placement after straightening instead of the default dense grid.
    It searches whole-module offsets, then refines position, pitch and residual turn.

    `strategy="affine"` fits a full affine grid, for codes seen at an angle (sheared or squashed), and
    re-ranks the best distinct grids by boundary steps; see `dmrs.affine`. `search` passes its options
    (`reach`, `degrees`, `scales`, `aspects`, `shears`, `starts`, `keep`, `threads`). Its border score and
    margin are in boundary-step nats, which run larger than the other strategies' (tens for a clear code).
    It ignores `deadline`.
    """
    import cv2

    from .border import border as border_of
    from .borderscan import BorderScan, similarity
    from .orient import dominant_angle, straighten
    from .sampling import Maps

    spec(size)
    if strategy not in ("grid", "phase", "affine"):
        raise ValueError("strategy must be 'grid', 'phase' or 'affine'")
    if search is not None and strategy != "affine":
        raise ValueError("search options apply only to strategy='affine'")
    if not np.isfinite([*center, module_px]).all() or module_px <= 0:
        raise ValueError("center and module_px must be finite, module_px positive")
    if strategy == "affine":
        from . import affine

        reach = (search or {}).get("reach", affine.REACH)
        half = int(np.ceil((size / 2 * 1.6 + reach + 4) * module_px * 1.1))
    else:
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
    if strategy == "affine":
        return _affine_place(crop, mp, scan, size, (lx, ly), left_bar, search or {}, (x0, y0), rot, est,
                             (maps or {}).get("chroma_max"))
    if strategy == "phase":
        from .phase import phases

        pitch, bx, by, _ = phases(crop, lx, ly, module_px, half=size / 2 + 1)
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
            if deadline is not None and i and time.monotonic() >= deadline:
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
    report = _report(scan, size, A, turn, left_bar, score, margin)
    return Place(mp, size, A, turn, report, (x0, y0), rot, est, crop, (maps or {}).get("chroma_max"))


def _report(scan, size, A, turn, left_bar, score, margin, bar=0.0) -> BorderReport:
    """Count the border modules that agree, are gray, or contradict at A, and wrap the scores."""
    samples = scan.samples_affine(A)[0]
    expect = np.rot90(spec(size).border(), turn)[scan.border.rows, scan.border.cols] if left_bar else scan.border.black
    seen = samples != 0
    agree = int((seen & ((samples > 0) == expect)).sum())
    wrong = int((seen & ((samples > 0) != expect)).sum())
    return BorderReport(float(score), agree, int((~seen).sum()), wrong, float(margin), float(bar))


def _affine_place(crop, mp, scan, size, center, left_bar, search, offset, rot, est, chroma_max) -> Place:
    """strategy="affine": Maps-border affine search, then the best distinct grids re-ranked by steps."""
    from .affine import affine_places
    from .steps import border_bar, border_scores

    found = affine_places(mp, size, center, left_bar=left_bar, **search)
    A = np.array([a for _, _, a in found])
    steps = border_scores(crop, A, size, left_bar=left_bar)  # (4, K)
    turn = np.argmax(steps, axis=0)
    best = steps[turn, np.arange(len(found))]
    j = int(np.argmax(best))
    # margin: over the best grid whose center is at least a module away
    far = np.hypot(A[:, 0, 2] - A[j, 0, 2], A[:, 1, 2] - A[j, 1, 2]) >= mp.module_px
    margin = float(best[j] - best[far].max()) if far.any() else float("inf")
    report = _report(scan, size, A[j], int(turn[j]), left_bar, best[j], margin, border_bar(size, left_bar))
    return Place(mp, size, A[j], int(turn[j]), report, offset, rot, est, crop, chroma_max)
