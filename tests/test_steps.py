from pathlib import Path

import cv2
import numpy as np
import pytest

import dmrs
from dmrs import spec
from dmrs.steps import step_weights

from test_place import M, _view, label_image

FIXTURE = Path(__file__).parent / "fixtures" / "images" / "blue-tape.png"
TAPE_TEXT = "SNxpTjRh74_001_v"
TAPE_MAPS = dict(white_span=9, chroma_max=28.0)


@pytest.fixture(scope="module")
def tape():
    return cv2.imread(str(FIXTURE))


@pytest.mark.parametrize("strategy", ["grid", "phase"])
def test_steps_read_the_label_under_blue_tape(tape, strategy):
    # The top third of this 18x18 label is under translucent blue tape: Maps sets those modules aside and
    # cannot single out the text; boundary steps read through the tint.
    place = dmrs.locate(tape, 18, (92, 89), 8.7, maps=TAPE_MAPS, strategy=strategy)
    maps = place.decode(max_order=3, margin=10.0, limit=1000)
    assert not maps.unique
    steps = place.decode(evidence="steps", max_order=3, margin=10.0, limit=1000)
    assert steps.unique and steps.text == TAPE_TEXT
    assert place.verify(TAPE_TEXT, evidence="steps", max_order=3) == "yes"
    assert place.verify("SNxpTjRh74_002_v", evidence="steps", max_order=3) == "no"


def test_steps_set_aside_fewer_modules_under_the_tape(tape):
    place = dmrs.locate(tape, 18, (92, 89), 8.7, maps=TAPE_MAPS, strategy="phase")
    truth = spec(18).symbol(TAPE_TEXT)
    inner = np.zeros((18, 18), bool)
    inner[1:-1, 1:-1] = True
    for evidence in ("maps", "steps"):
        w = place.weights(evidence)
        wrong = inner & (w != 0) & ((w > 0) == truth)
        assert wrong.sum() <= 2, evidence
    assert (place.weights("steps")[inner] == 0).sum() < 0.5 * (place.weights("maps")[inner] == 0).sum()


@pytest.mark.parametrize("k", range(4))
def test_steps_read_a_clean_label_at_any_quarter_turn(k):
    img, center = _view(k=k)
    place = dmrs.locate(img, 10, center, M)
    w = place.weights("steps")
    truth = spec(10).symbol("9006")
    seen = w != 0
    seen[0] = seen[-1] = seen[:, 0] = seen[:, -1] = False
    assert seen.sum() >= 60
    assert ((w[seen] > 0) == ~truth[seen]).all()
    assert place.verify("9006", evidence="steps") == "yes"


def test_an_opaque_cover_gives_no_step_evidence():
    # A flat red cover over the top rows has no transitions under it: those modules must stay unknown, not be
    # filled in from noise.
    img, cx, cy = label_image(cover="red")
    place = dmrs.locate(img, 10, (cx, cy), M)
    w = place.weights("steps")
    assert np.isfinite(w).all()
    assert (w[1:3, 1:-1] == 0).all()
    assert place.verify("9006", evidence="steps") in ("yes", "cannot tell")


@pytest.mark.parametrize("color", [(235, 235, 235), (200, 120, 30)])
def test_a_blank_image_gives_no_evidence(color):
    img = np.empty((160, 160, 3), np.uint8)
    img[:] = color
    A = np.array([[M, 0.0, 80.0], [0.0, M, 80.0]])
    w = step_weights(img, A, 10, spec(10).border())
    assert np.isfinite(w).all()
    assert (w == 0).all()


def test_contrast_must_be_positive():
    img, cx, cy = label_image()
    A = np.array([[M, 0.0, cx], [0.0, M, cy]])
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            step_weights(img, A, 10, spec(10).border(), contrast=bad)


def test_evidence_must_be_named():
    img, cx, cy = label_image()
    with pytest.raises(ValueError):
        dmrs.locate(img, 10, (cx, cy), M).weights("edges")
