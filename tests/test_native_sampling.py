"""The affine prototype must preserve Python border scores, not just winners."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from dmrs.borderscan import BorderScan, similarity
from dmrs.sampling import Maps, soft_sampler


@pytest.fixture
def prepared():
    image = cv2.imread(str(Path(__file__).resolve().parents[1] / "docs" / "_static" / "label-f.png"))
    maps = Maps(image, 10.5)
    return image, maps, maps.native()


@pytest.mark.parametrize("size", [10, 12, 26])
@pytest.mark.parametrize("left_bar", [True, False])
@pytest.mark.parametrize("pitch", [10.5, 13.0])
@pytest.mark.parametrize("threads", [1, 2])
def test_affine_scores_match_python(prepared, size, left_bar, pitch, threads):
    image, maps, native = prepared
    cx, cy, degrees, shear = np.meshgrid([95, 160.125, 225], [65.25, 99],
                                         [-4, 0, 5], [-0.05, 0, 0.05])
    a = similarity(cx.ravel(), cy.ravel(), pitch, degrees.ravel(), shear.ravel())
    scan = BorderScan(image, pitch, size=size, left_bar=left_bar, maps=maps)
    expected = scan.scores_affine(a)
    got = native.scores_affine(a, size=size, left_bar=left_bar, threads=threads, module_px=pitch)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-8)
    assert got.argmax() == expected.argmax()


def test_rounding_and_clipped_patches_match(prepared):
    image, maps, native = prepared
    # Degenerate transforms deliberately put every module at the same point.
    a = np.zeros((6, 2, 3))
    a[:, 0, 2] = [20.5, 21.5, -0.5, -100, 610.5, 650]
    a[:, 1, 2] = [80.5, 81.5, -0.5, 100, 225.5, 250]
    expected = BorderScan(image, 10.5, maps=maps).scores_affine(a)
    np.testing.assert_allclose(native.scores_affine(a), expected, atol=1e-8)


def test_maps_reuse_across_symbol_sizes(prepared):
    image, maps, native = prepared
    for size in (10, 12):
        sample = soft_sampler(image, 10.5, size=size, maps=maps)
        view = sample(164, 99, 1.0)
        assert view.shape == (size, size)
        assert np.isfinite(view).all()
        a = similarity(164, 99, 10.5, 0)
        expected = BorderScan(image, 10.5, size=size, maps=maps).scores_affine(a)
        np.testing.assert_allclose(native.scores_affine(a, size=size), expected, atol=1e-8)


def test_native_snapshot_owns_its_integrals(prepared):
    image, maps, native = prepared
    a = similarity(164, 99, 10.5, 0)
    before = native.scores_affine(a).copy()
    maps.ii_n[:] = 0
    np.testing.assert_array_equal(native.scores_affine(a), before)
    assert not np.allclose(BorderScan(image, 10.5, maps=maps).scores_affine(a), before)


@pytest.mark.parametrize("kwargs", [{"size": 11}, {"threads": 0}, {"module_px": 0}])
def test_invalid_options(prepared, kwargs):
    _, _, native = prepared
    with pytest.raises(ValueError):
        native.scores_affine(similarity(164, 99, 10.5, 0), **kwargs)
