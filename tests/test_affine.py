"""strategy="affine": codes seen at an angle, sheared and squashed, placed by the border and read."""

from pathlib import Path

import cv2
import numpy as np
import pytest

import dmrs
from dmrs.steps import border_bar

from test_place import M, label_image

IMAGES = Path(__file__).parent / "fixtures" / "images"
# Crops of one photo of bins, at about 5-6 pixels per module, sheared 6-12 degrees and squashed to about
# 0.9. F has black parts over its lower rows; D is the blurriest code in the photo.
BINS = {"bins-f.png": ("9006", (120.2, 119.6), 5.6), "bins-d.png": ("9004", (120.2, 120.3), 5.2)}


def _sheared(shear=0.3, aspect=0.75, degrees=8.0):
    """The synthetic 9006 code, squashed in rows, slanted and turned: what an off-axis camera sees."""
    img, cx, cy = label_image()
    t = np.radians(degrees)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    L = R @ np.array([[1.0, shear], [0.0, aspect]])
    A = np.hstack([L, (np.array([cx, cy]) - L @ np.array([cx, cy]))[:, None]])
    out = cv2.warpAffine(img, A, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
    return out, (cx, cy)


def test_affine_reads_a_sheared_squashed_code():
    img, (cx, cy) = _sheared()
    place = dmrs.locate(img, 10, (cx + 6, cy - 5), M * 0.9, strategy="affine")
    assert place.border.worth_decoding
    assert abs(place.center[0] - cx) < 2 and abs(place.center[1] - cy) < 2
    assert place.verify("9006", evidence="steps") == "yes"


@pytest.mark.parametrize("name", sorted(BINS))
def test_affine_reads_codes_from_the_bins_photo(name):
    text, center, module_px = BINS[name]
    image = cv2.imread(str(IMAGES / name))
    place = dmrs.locate(image, 10, (center[0] + 8, center[1] - 6), module_px * 1.1, strategy="affine",
                        maps={"chroma_max": 28.0})
    assert place.border.worth_decoding and place.border.score > place.border.bar
    assert np.hypot(place.center[0] - center[0], place.center[1] - center[1]) < 2
    assert place.verify(text, evidence="steps", max_order=4) == "yes"


def test_the_grid_strategy_cannot_place_the_sheared_photo_code():
    # The reason for the strategy: the turned-square search does not read F from this crop.
    text, center, module_px = BINS["bins-f.png"]
    image = cv2.imread(str(IMAGES / "bins-f.png"))
    place = dmrs.locate(image, 10, center, module_px)
    assert place.verify(text, evidence="steps", max_order=4) != "yes"


def test_a_blank_photo_is_not_worth_decoding_by_affine():
    img = np.full((200, 200, 3), 200, np.uint8)
    place = dmrs.locate(img, 10, (100, 100), 8.0, strategy="affine")
    assert not place.border.worth_decoding


def test_the_bar_counts_known_boundaries():
    assert border_bar(10) == pytest.approx(0.45 * 120)
    assert border_bar(10, left_bar=False) < border_bar(10) < border_bar(12)


def test_search_options_belong_to_the_affine_strategy():
    img, (cx, cy) = _sheared()
    with pytest.raises(ValueError):
        dmrs.locate(img, 10, (cx, cy), M, search={"reach": 1.0})
    with pytest.raises(ValueError):
        dmrs.locate(img, 10, (cx, cy), M, strategy="bogus")
