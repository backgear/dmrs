"""Show actual marginal module patches from the opening example.

Run from the repository root: python tools/make_soft_closeups.py
Red lines show the trial grid; orange outlines the patch actually averaged.
"""

import cv2
import numpy as np

from make_figure import ASSETS, label_samples


def main():
    image, sp, sample, found, weights = label_samples()
    cx, cy, scale = found.at
    pitch = 10.5 * scale
    truth = sp.symbol("9006")  # annotation only, never input to the sampler
    cells = [(4, 8), (6, 4), (8, 2), (6, 2)]
    canvas = np.full((340, 1040, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for k, (row, col) in enumerate(cells):
        x = cx + (col - 4.5) * pitch
        y = cy + (row - 4.5) * pitch
        x0, y0 = round(x - 1.5 * pitch), round(y - 1.5 * pitch)
        x1, y1 = round(x + 1.5 * pitch), round(y + 1.5 * pitch)
        crop = image[y0:y1, x0:x1].copy()
        for offset in (-1.5, -0.5, 0.5, 1.5):
            xx, yy = round(x + offset * pitch) - x0, round(y + offset * pitch) - y0
            cv2.line(crop, (xx, 0), (xx, crop.shape[0] - 1), (40, 40, 230), 1)
            cv2.line(crop, (0, yy), (crop.shape[1] - 1, yy), (40, 40, 230), 1)
        radius = max(1, int(pitch * 0.25))
        # Maps.read uses inclusive integer centers and an exclusive upper bound.
        cv2.rectangle(crop, (round(x) - radius - x0, round(y) - radius - y0),
                      (round(x) + radius - x0, round(y) + radius - y0), (0, 140, 255), 1)
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_NEAREST)
        left = k * 260
        canvas[35:259, left + 18:left + 242] = crop
        value = weights[row, col]
        p_black = float(np.exp(-np.logaddexp(0, -value)))
        printed = "black" if truth[row, col] else "white"
        cv2.putText(canvas, f"row {row}, column {col}", (left + 18, 22), font, 0.5, (0,) * 3, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"LLR {value:+.3f}; P(black) {p_black:.3f}", (left + 10, 282), font, 0.42, (0,) * 3, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Known print: {printed}", (left + 18, 308), font, 0.46, (0,) * 3, 1, cv2.LINE_AA)
        print(f"row={row} col={col} llr={value:+.6f} p_black={p_black:.6f} known={printed}")
    cv2.imwrite(str(ASSETS / "soft-closeups.png"), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main()
