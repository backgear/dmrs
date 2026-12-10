"""Inspect the marginal top-border module in label-f.png.

uv run python benchmarks/phase_border.py [--out /tmp/phase-border.png]

The optional image shows grid (green) and phase (red) sampling windows.
The local sweep checks whether a finer placement can improve the border score;
it does not establish a ground-truth grid for this photograph.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from dmrs import locate
from dmrs.borderscan import BorderScan, similarity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    image = cv2.imread(str(Path(__file__).resolve().parents[1] / "docs/_static/label-f.png"))
    places = {s: locate(image, 10, (164, 99), 10.5, strategy=s) for s in ("grid", "phase")}
    # Zero-based cell (0,4), a black timing-border module.
    uv = np.array([-.5, -4.5, 1.])
    for strategy, place in places.items():
        xy = place._A @ uv
        original = cv2.invertAffineTransform(place._rot) @ np.r_[xy, 1.] + place._offset
        llr = place.weights()[0, 4]
        print(f"{strategy}: score={place.border.score:.6f}; module(0,4) llr={llr:+.6f}; "
              f"sample={np.round(xy).astype(int)} in straightened crop; "
              f"continuous original=({original[0]:.3f},{original[1]:.3f})")

    p = places["phase"]
    scan = BorderScan(image, 10.5, 10, maps=p._maps)
    x, y, pitch = np.meshgrid(p._A[0, 2] + np.arange(-2, 2.001, .25),
                              p._A[1, 2] + np.arange(-2, 2.001, .25),
                              np.arange(10.4, 11.101, .025), indexing="ij")
    affine = similarity(x.ravel(), y.ravel(), pitch.ravel(), 0.)
    native_scores = p._maps.native().scores_affine(affine, module_px=10.5)
    samples = scan.samples_affine(affine)
    # Check the photograph too, not only synthetic native/reference tests.
    np.testing.assert_allclose(native_scores, scan.border.score_samples(samples), atol=1e-8)
    wrong = (samples != 0) & ((samples > 0) != scan.border.black)
    j = int(np.argmax(native_scores))
    cell = (scan.border.rows == 0) & (scan.border.cols == 4)
    print(f"fine sweep: {len(affine)} candidates; best score={native_scores[j]:.6f}; "
          f"wrong={wrong[j].sum()}; module(0,4) llr={samples[j, cell][0]:+.6f}; "
          f"pitch={pitch.ravel()[j]:.3f}")
    print("best affine in straightened crop:\n", affine[j])

    if args.out:
        origin = np.array([125, 25])
        out = cv2.resize(image[25:75, 125:180], None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
        for strategy, color in (("grid", (60, 200, 60)), ("phase", (0, 0, 255))):
            place = places[strategy]
            xy = np.round(place._A @ uv)
            corners = xy + np.array([[-2.5, -2.5], [2.5, -2.5], [2.5, 2.5], [-2.5, 2.5]])
            corners = np.c_[corners, np.ones(4)] @ cv2.invertAffineTransform(place._rot).T + place._offset
            points = np.round((corners - origin) * 10).astype(int)
            cv2.polylines(out, [points], True, color, 2)
        if not cv2.imwrite(str(args.out), out):
            raise OSError(f"could not write {args.out}")
        print(f"sampling-window overlay: {args.out} (green=grid, red=phase)")


if __name__ == "__main__":
    main()
