"""Regenerate the opening photo/grid diagram with the current dmrs pipeline.

Run from the repository root: python tools/make_figure.py
The photograph and approximate location are fixed inputs, not detector output.
"""

from pathlib import Path

import cv2
import numpy as np

from dmrs import spec
from dmrs.border import border
from dmrs.evidence import from_probability
from dmrs.regret import decode, llr_of
from dmrs.sampling import soft_sampler
from dmrs.search import search

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "_static"


def label_samples():
    """Return the example image, spec, sampler, winning grid, and signed weights."""
    image = cv2.imread(str(ASSETS / "label-f.png"))
    sp = spec(10)
    module_px = 10.5
    sample = soft_sampler(image, module_px, size=10)
    edge = border(10, left_bar=False)
    found = search(sample, lambda weights, floor: (edge.score(weights), None),
                   164, 99, 1.0, module_px, reach=1.0, step=0.125,
                   scales=(0.96, 0.98, 1.0, 1.02, 1.04))
    return image, sp, sample, found, sample(*found.at)


def main():
    image, sp, sample, found, weights = label_samples()
    module_px = 10.5
    y = llr_of(sp, weights)
    ranked, examined = decode(sp, y, max_order=2, margin=None, limit=5)
    text = sp.text_of(list(ranked[0][1][:sp.nd]))
    assert text == "9006", (found, ranked)
    truth = sp.symbol(text)
    blue, red, orange = (200, 110, 30), (40, 40, 230), (0, 140, 255)
    # Preserve the inherited display bins, now labeled in signed log-odds.
    edges = from_probability(np.array([0, 0.1, 0.35, 0.65, 0.9, 1]))
    shades = (255, 192, 128, 64, 0)
    # Bin by the same channel conversion used for the legend, not by inverse
    # posterior probabilities (those differ under the asymmetric channel).
    bins = np.searchsorted(-edges[1:-1], -weights)
    cx, cy, scale = found.at
    pitch = module_px * scale
    overlay = image.copy()
    left, top = cx - 5 * pitch, cy - 5 * pitch
    right, bottom = cx + 5 * pitch, cy + 5 * pitch
    for i in range(11):
        x, yy = round(left + i * pitch), round(top + i * pitch)
        cv2.line(overlay, (x, round(top)), (x, round(bottom)), red, 1, cv2.LINE_AA)
        cv2.line(overlay, (round(left), yy), (round(right), yy), red, 1, cv2.LINE_AA)
    photo = cv2.addWeighted(overlay, 0.65, image, 0.35, 0)
    # Show the code and the obstructing foreground, not the whole sticker.
    photo = cv2.resize(photo[:, 50:310], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cell = 34
    grid = np.full((340, 340, 3), 255, np.uint8)
    cw_at = np.full((10, 10), -1)
    for k, cells in enumerate(sp.cells):
        for r, c in cells:
            cw_at[r, c] = k
    for row in range(10):
        for col in range(10):
            x, yy = col * cell, row * cell
            value = weights[row, col]
            if sp.fixed[row, col]:
                grid[yy:yy + cell, x:x + cell] = (245, 225, 205)
                cv2.line(grid, (x + 12, yy + 12), (x + 22, yy + 22), blue, 2)
                cv2.line(grid, (x + 12, yy + 22), (x + 22, yy + 12), blue, 2)
                continue
            shade = shades[bins[row, col]]
            grid[yy:yy + cell, x:x + cell] = shade
            if value == 0 or bins[row, col] == 2:
                for t in range(-cell, cell, 8):
                    a, b = max(t, 0), min(cell, cell + t)
                    if value == 0:
                        start, end, color = (x + a, yy + max(-t, 0)), (x + b, yy + min(cell, cell - t)), (90,) * 3
                    else:
                        start, end, color = (x + a, yy + cell - max(-t, 0)), (x + b, yy + cell - min(cell, cell - t)), (230,) * 3
                    cv2.line(grid, start, end, color, 2)
            k = cw_at[row, col]
            label = f"d{k}" if k < sp.nd else f"p{k - sp.nd}"
            ink = (255,) * 3 if shade < 100 else (40,) * 3
            cv2.putText(grid, label, (x + 5, yy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
            if value != 0 and (value < 0) != truth[row, col]:
                cv2.rectangle(grid, (x + 2, yy + 2), (x + cell - 3, yy + cell - 3), orange, 2)
    height, width = 565, 1000
    figure = np.full((height, width, 3), 255, np.uint8)
    figure[30:30 + photo.shape[0], :photo.shape[1]] = photo
    figure[30:370, 630:970] = grid
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(figure, "label F: current sampling, decoded 9006", (4, 20), font, 0.5, (0,) * 3, 1, cv2.LINE_AA)
    cv2.putText(figure, "signed module evidence: data / parity", (630, 20), font, 0.5, (0,) * 3, 1, cv2.LINE_AA)
    neutral = int((y == 0).sum())
    weak = int(((y != 0) & (y < edges[2]) & (y > edges[3])).sum())
    cv2.putText(figure, f"{len(y) - neutral} interior squares contribute; {weak} low confidence", (570, 400), font, 0.46, (0,) * 3, 1, cv2.LINE_AA)
    cv2.putText(figure, "Red grid: sampled geometry. Blue: fixed border. Orange: disagrees. Hatch: low confidence.", (4, 505), font, 0.46, blue, 1, cv2.LINE_AA)
    yy = 530
    for k, shade in enumerate(shades):
        x = 4 + k * (width // 5)
        cv2.rectangle(figure, (x, yy), (x + 18, yy + 18), (shade,) * 3, -1)
        if k == 2:
            for t in range(-16, 18, 8):
                cv2.line(figure, (x + max(t, 0), yy + 18 - max(-t, 0)),
                         (x + min(18, 18 + t), yy + 18 - min(18, 18 - t)), (230,) * 3, 2)
            label = "low confidence"
        else:
            label = f"{edges[k]:+.1f} to {edges[k + 1]:+.1f}"
        cv2.rectangle(figure, (x, yy), (x + 18, yy + 18), (100,) * 3, 1)
        cv2.putText(figure, label, (x + 23, yy + 14), font, 0.4, (0,) * 3, 1, cv2.LINE_AA)
    cv2.imwrite(str(ASSETS / "covered-label.png"), figure, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"text={text} border={found.score:.3f} regret={ranked[0][0]:.3f} patterns={examined} neutral={neutral} low_confidence={weak}")


if __name__ == "__main__":
    main()
