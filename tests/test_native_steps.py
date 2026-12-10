"""The Rust boundary-step kernel must reproduce the NumPy reference, called side by side, not just its decodes.

Both get the same OpenCV preparation (blurred log planes, cover mask); each does its own sampling, regions,
color projection, contrast gate and belief propagation. The kept boundaries and regions must be identical;
the floating outputs may differ only by rounding.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import dmrs
from dmrs import rust, spec, steps
from dmrs.reference import steps as reference

from test_place import M, _view, label_image

FIXTURE = Path(__file__).parent / "fixtures" / "images" / "blue-tape.png"
CONTRASTS = [0.5, 1.0, 2.0, 4.0, 6.0]


def _case(place, chroma_max=steps.CHROMA_MAX):
    border = np.rot90(spec(place.size).border(), place.turn)
    return place._crop, place._A, place.size, border, chroma_max


def _tape():
    image = cv2.imread(str(FIXTURE))
    return dmrs.locate(image, 18, (92, 89), 8.7, maps=dict(white_span=9, chroma_max=28.0), strategy="phase")


def _cases():
    tape = _tape()
    yield "tape", _case(tape, 28.0)
    rng = np.random.default_rng(7)
    for i in range(4):  # misplaced grids exercise the cover's edge and the contrast gate
        image, A, n, border, chroma = _case(tape, 28.0)
        A = A.copy()
        A[:, 2] += rng.uniform(-3, 3, 2)
        A[:, :2] *= rng.uniform(0.97, 1.03)
        yield f"tape-moved-{i}", (image, A, n, border, chroma)
    for k in range(4):
        image, center = _view(k=k)
        yield f"clean-{k}", _case(dmrs.locate(image, 10, center, M))
    image, cx, cy = label_image(cover="red")
    yield "red-cover", _case(dmrs.locate(image, 10, (cx, cy), M))
    for color in [(235, 235, 235), (200, 120, 30)]:
        image = np.empty((160, 160, 3), np.uint8)
        image[:] = color
        yield f"blank-{color}", (image, np.array([[M, 0.0, 80.0], [0.0, M, 80.0]]), 10, spec(10).border(),
                                 steps.CHROMA_MAX)


CASES = dict(_cases())


IMPLEMENTATIONS = [reference.step_evidence, rust.step_evidence]


def _prepared(name):
    image, A, n, border, chroma = CASES[name]
    planes, cover = steps._prepare(image, chroma)
    return np.stack(planes), cover, np.asarray(A, float), n, np.asarray(border, bool)


@pytest.mark.parametrize("contrast", CONTRASTS)
@pytest.mark.parametrize("name", list(CASES))
def test_rust_steps_match_reference(name, contrast):
    planes, cover, A, n, border = _prepared(name)
    got = rust.step_evidence(planes, cover, A, n, border, contrast)
    ref = reference.step_evidence(planes, cover, A, n, border, contrast)
    for g, r in zip(got, ref):
        assert g.dtype == r.dtype and g.shape == r.shape
    np.testing.assert_array_equal(got[4], ref[4])  # regions
    np.testing.assert_array_equal(got[3], ref[3])  # kept boundaries
    for i in (0, 1, 2):  # step, scale, noise
        np.testing.assert_allclose(got[i], ref[i], rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(got[5] != 0, ref[5] != 0)
    np.testing.assert_allclose(got[5], ref[5], rtol=1e-9, atol=1e-9)


def test_steps_use_rust_when_built():
    assert steps.step_evidence is rust.step_evidence


def test_rust_steps_copy_their_inputs():
    planes, cover, A, n, border = _prepared("tape")
    before = rust.step_evidence(planes, cover, A, n, border)[-1]
    planes[:] = 0
    cover[:] = 0
    assert (rust.step_evidence(planes, cover, A, n, border)[-1] == 0).all()
    assert before.any()


@pytest.mark.parametrize("step_evidence", IMPLEMENTATIONS)
@pytest.mark.parametrize("bad", [
    dict(contrast=0.0), dict(contrast=np.nan), dict(size=2), dict(affine=np.zeros((3, 3))),
    dict(affine=np.full((2, 3), np.nan)), dict(cover=np.zeros((5, 5), np.float32)),
    dict(planes=np.zeros((2, 40, 40), np.float32)),
])
def test_both_reject_bad_inputs(step_evidence, bad):
    args = dict(planes=np.zeros((3, 40, 40), np.float32), cover=np.zeros((40, 40), np.float32),
                affine=np.array([[3.0, 0, 20], [0, 3.0, 20]]), size=10, border=np.zeros((10, 10), bool))
    args.update(bad)
    if "size" in bad:
        args["border"] = np.zeros((bad["size"], bad["size"]), bool)
    with pytest.raises(ValueError):
        step_evidence(**args)
