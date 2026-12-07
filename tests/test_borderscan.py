import cv2
import numpy as np

from dmrs import border as B
from dmrs.symbol import symbol
from dmrs.borderscan import BorderScan
from dmrs.sampling import soft_sampler

M = 9  # module px


def label_image(text="9006", cover=None):
    """A white wall with the 10x10 symbol centered at (cx, cy); `cover` paints a sheet over its upper part, larger than the symbol."""
    img = np.full((220, 260, 3), 235, np.uint8)
    s = symbol(text)
    cx, cy = 130, 110
    for i in range(10):
        for j in range(10):
            if s[i, j]:
                x0, y0 = int(cx + (j - 5) * M), int(cy + (i - 5) * M)
                img[y0:y0 + M, x0:x0 + M] = 20
    if cover == "red":
        img[:cy - 2 * M] = (80, 80, 255)
    if cover == "black":
        img[:cy - 2 * M] = 10
    return img, cx, cy


def test_the_scan_scores_the_border_like_the_full_sampler():
    img, cx, cy = label_image()
    scan = BorderScan(img, M)
    sample = soft_sampler(img, M)
    for dx, dy in [(0, 0), (M, 0), (0, -M), (3, 2)]:
        full = B.border(10).score(sample(cx + dx, cy + dy, 1.0))
        assert abs(scan.score(cx + dx, cy + dy) - full) < 1e-6


def test_the_true_position_wins_among_many():
    img, cx, cy = label_image()
    scan = BorderScan(img, M)
    dx, dy = np.meshgrid(np.arange(-2, 3) * M, np.arange(-2, 3) * M)
    s = scan.scores(cx + dx.ravel(), cy + dy.ravel()).reshape(5, 5)
    assert np.unravel_index(s.argmax(), s.shape) == (2, 2)
    assert s[2, 2] > np.sort(s.ravel())[-2] + 10


def test_a_cover_of_the_wrong_color_or_flat_black_adds_nothing_instead_of_counting_against():
    clean = BorderScan(*label_image()[:1], M).score(130, 110)
    for kind in ("red", "black"):
        img, cx, cy = label_image(cover=kind)
        scan = BorderScan(img, M)
        covered = scan.score(cx, cy)
        assert 0 < covered < clean                       # the visible border still counts
        assert (scan.samples(cx, cy) == 0).sum() > 3  # the covered top border is unseen, not read
        assert covered > clean * 0.4


def _turned(img, cx, cy, degrees):
    M = cv2.getRotationMatrix2D((cx, cy), degrees, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))


def test_an_affine_search_finds_the_turn_and_agrees_with_the_plain_scan_when_unturned():
    from dmrs.borderscan import similarity

    img, cx, cy = label_image()
    scan = BorderScan(img, M)
    assert abs(scan.scores_affine(similarity(cx, cy, M, 0.0))[0] - scan.score(cx, cy)) < 1e-9
    for true in (-4.0, 3.0, 6.0):
        turned = _turned(img, cx, cy, true)
        scan = BorderScan(turned, M)
        degrees = np.arange(-8, 8.01, 1.0)
        shift = np.arange(-4, 4.1, 2)
        d, x, y = np.meshgrid(degrees, cx + shift, cy + shift, indexing="ij")
        s = scan.scores_affine(similarity(x.ravel(), y.ravel(), M, -d.ravel() * 1.0))
        best = d.ravel()[int(s.argmax())]
        assert abs(best - true) <= 1.0, (true, best)
