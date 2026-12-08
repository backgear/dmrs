import cv2
import numpy as np
import pytest

import dmrs
from dmrs.symbol import symbol

M = 9  # module px


def label_image(cover=None):
    img = np.full((220, 260, 3), 235, np.uint8)
    s = symbol("9006")
    cx, cy = 130, 110
    for i in range(10):
        for j in range(10):
            if s[i, j]:
                x0, y0 = int(cx + (j - 5) * M), int(cy + (i - 5) * M)
                img[y0:y0 + M, x0:x0 + M] = 20
    if cover == "red":
        img[:cy - 2 * M] = (80, 80, 255)
    return img, cx, cy


def _turned(img, cx, cy, degrees):
    m = cv2.getRotationMatrix2D((cx, cy), degrees, 1.0)
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))


def _view(k=0, degrees=0.0, cover=None):
    img, cx, cy = label_image(cover=cover)
    w = img.shape[1]
    center = [(cx, cy), (cy, w - cx), (w - cx, img.shape[0] - cy), (img.shape[0] - cy, cx)][k]
    return _turned(np.rot90(img, k).copy(), *center, degrees), center


@pytest.mark.parametrize("strategy", ["grid", "phase"])
@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("degrees", [0.0, -4.0, 20.0])
def test_locate_finds_any_turn_from_a_rough_center_and_module_size(k, degrees, strategy):
    img, (cx, cy) = _view(k, degrees)
    place = dmrs.locate(img, 10, (cx + 4, cy - 5), M * 1.05, strategy=strategy)
    assert place.turn == k
    assert place.border.agree == 36 and place.border.wrong == 0 and place.border.worth_decoding
    assert abs(place.center[0] - cx) < 2 and abs(place.center[1] - cy) < 2
    assert place.decode().text == "9006"


@pytest.mark.parametrize("strategy", ["grid", "phase"])
def test_a_cover_over_the_top_gives_gray_border_modules_and_still_verifies_or_says_so(strategy):
    img, (cx, cy) = _view(cover="red")
    place = dmrs.locate(img, 10, (cx, cy), M, strategy=strategy)
    assert place.border.gray > 0 and place.border.wrong == 0 and place.border.worth_decoding
    assert place.verify("9006") in ("yes", "cannot tell")
    assert place.verify("1234") != "yes"


def test_verify_answers_yes_no_and_cannot_tell():
    img, (cx, cy) = _view()
    place = dmrs.locate(img, 10, (cx, cy), M)
    assert place.verify("9006") == "yes"
    assert place.verify("1234") == "no"
    gray = np.full_like(img, 235)
    assert dmrs.locate(gray, 10, (cx, cy), M).verify("9006") == "cannot tell"


@pytest.mark.parametrize("strategy", ["grid", "phase"])
def test_a_blank_photo_is_not_worth_decoding(strategy):
    img, (cx, cy) = _view()
    blank = np.full_like(img, 235)
    assert not dmrs.locate(blank, 10, (cx, cy), M, strategy=strategy).border.worth_decoding


def test_the_package_import_does_not_load_opencv():
    import subprocess
    import sys

    code = "import sys, dmrs; assert 'cv2' not in sys.modules; dmrs.locate"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("strategy", ["grid", "phase"])
def test_a_deadline_in_the_past_still_returns_a_place(strategy):
    import time

    img, (cx, cy) = _view()
    place = dmrs.locate(img, 10, (cx, cy), M, deadline=time.monotonic() - 1, strategy=strategy)
    assert place.border.agree == 36
