import cv2
import numpy as np
import pytest

from dmrs import spec
from dmrs.orient import dominant_angle, straighten


def label_image(turn):
    sp = spec(10)
    rng = np.random.default_rng(1)
    data = rng.integers(130, 230, sp.nd).tolist()
    cw = data + sp.parity(data)
    g = sp.border()
    for r, c, v in sp.residual:
        g[r, c] = bool(v)
    for k, b in enumerate(cw):
        for i in range(8):
            r, c = sp.cells[k, i]
            g[r, c] = (b >> (7 - i)) & 1
    img = np.full((200, 200, 3), 235, np.uint8)
    img[40:150, 40:150] = np.where(np.kron(g, np.ones((11, 11), bool)), 30, 235)[..., None]
    h, w = img.shape[:2]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1.0), (w, h), borderValue=(235, 235, 235))


@pytest.mark.parametrize("turn", [-8.0, -3.0, 0.0, 2.5, 6.0])
def test_dominant_angle_recovers_the_turn(turn):
    # rotating the image by `turn` needs the opposite rotation to straighten it
    assert dominant_angle(label_image(turn)) == pytest.approx(-turn, abs=0.7)


def test_straighten_undoes_the_turn():
    img = label_image(5.0)
    assert abs(dominant_angle(straighten(img, dominant_angle(img)))) < 0.5


def test_ignore_mask_leaves_out_votes():
    img = label_image(0.0)
    noisy = img.copy()
    noisy[:, :40] = np.random.default_rng(0).integers(0, 255, (200, 40, 3), dtype=np.uint8)
    cover = np.zeros(img.shape[:2], bool)
    cover[:, :45] = True
    assert abs(dominant_angle(noisy, ignore=cover)) < 0.7
