"""Sample module probabilities against local white; reject covers and shadow edges.

Images use OpenCV's BGR order. Install dmrs[image] to use this module.
"""

import cv2
import numpy as np

WHITE_MIN = 55
SAT_MAX = 80
INK_BELOW = 0.45
CONTRAST = 0.2
STEP = 0.35
BLACK_AT, SHARPNESS = 0.5, 0.09


class Maps:
    """Prepare one image at a nominal pixel pitch, independent of symbol size.

    `reject_color=False` keeps only the local-white judgment: a saturated, bright patch (a cover's color) is
    then read as paper or ink by its brightness instead of being set aside as unjudgeable.

    `white_span` is the side, in modules, of the box that estimates the local white (and bounds the contrast and
    illumination-step tests); a dark block wider than about this is judged a shadow. `sat_max` is the saturation
    above which a bright patch counts as colored. `chroma_max`, if given, replaces that test by the distance of a
    patch's color (Lab a and b) from the paper's, which is the median of the brightest fifth of the image: a
    dark patch of another hue (blue tape in shadow) is then colored too, while dark ink on cream paper, whose
    hue is the paper's, is not.

    Reuse these maps for 10x10, 12x12, or other grids. The preparation pitch sets
    local-white/contrast neighborhoods; read() chooses its own patch size.
    """

    def __init__(self, rect: np.ndarray, module_px: float, *, reject_color: bool = True,
                 white_span: float = 3.0, sat_max: float = SAT_MAX,
                 chroma_max: float | None = None):
        self.module_px = module_px
        g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sat = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32), (0, 0), 2.0)
        gs = cv2.GaussianBlur(g, (0, 0), 1.0)
        k = int(round(white_span * module_px)) | 1
        box = np.ones((k, k), np.uint8)
        peak = cv2.dilate(gs, box)
        white = cv2.GaussianBlur(peak, (0, 0), 0.75 * module_px)
        n = np.clip(gs / np.maximum(white, 1.0), 0, 1.3)
        lw = np.log(np.maximum(white, 1.0))
        steady = (cv2.dilate(lw, box) - cv2.erode(lw, box)) <= STEP
        if not reject_color:
            colored = np.zeros_like(gs, bool)
        elif chroma_max is None:
            colored = (sat >= sat_max) & (gs > INK_BELOW * white)
        else:
            # distance of the patch's color (Lab a, b) from the paper's, however dark the patch is
            lab = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 2.0)
            bright = lab[..., 0] >= np.percentile(lab[..., 0], 80)
            paper = np.median(lab[bright][:, 1:], axis=0)
            colored = np.hypot(lab[..., 1] - paper[0], lab[..., 2] - paper[1]) > chroma_max
        judgeable = (white > WHITE_MIN) & ~colored & ((peak - cv2.erode(gs, box)) > CONTRAST * white)
        self.ii_n = cv2.integral(n)
        self.ii_bad = cv2.integral((~judgeable).astype(np.float32))
        self.ii_step = cv2.integral((~steady).astype(np.float32))
        self.H, self.W = g.shape

    def native(self):
        """Copy the prepared maps into an immutable native affine scorer.

        Symbol size is chosen per scoring call. Rebuild this snapshot if the
        Python integral arrays are modified. Image preparation stays shared.
        """
        from ._native import NativeMaps

        return NativeMaps(self.ii_n, self.ii_bad, self.ii_step, self.module_px)

    def read(self, x: np.ndarray, y: np.ndarray, m) -> np.ndarray:
        """Return signed log-odds; unjudgeable patches contribute exactly zero."""
        from .evidence import from_probability
        r = np.maximum(1, np.asarray(m * 0.25).astype(int))
        x0, x1 = np.clip(x - r, 0, self.W), np.clip(x + r + 1, 0, self.W)
        y0, y1 = np.clip(y - r, 0, self.H), np.clip(y + r + 1, 0, self.H)
        area = np.maximum((x1 - x0) * (y1 - y0), 1)

        def mean(ii):
            return (ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / area

        out = 1 / (1 + np.exp((mean(self.ii_n) - BLACK_AT) / SHARPNESS))
        out = from_probability(out)
        out[(mean(self.ii_bad) > 0.1) | (mean(self.ii_step) > 0.2)] = 0.0
        return out


def soft_sampler(rect: np.ndarray, module_px: float, size: int = 10, *, maps: Maps | None = None):
    """Return sample(cx, cy, scale): positive white, negative black, zero neutral.

    Pass prepared maps to reuse image work across different grid sizes. Their
    original preparation pitch may differ from the sampling pitch here.
    """
    from .generic import spec

    spec(size)  # validate before preparing the image
    maps = Maps(rect, module_px) if maps is None else maps
    cols, rows = np.meshgrid(np.arange(size), np.arange(size))

    def sample(cx, cy, scale):
        m = module_px * scale
        x = np.round(cx + (cols - size / 2 + 0.5) * m).astype(int)
        y = np.round(cy + (rows - size / 2 + 0.5) * m).astype(int)
        return maps.read(x, y, m)

    return sample
