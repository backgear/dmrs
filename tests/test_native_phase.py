"""Native phase estimation and placement must preserve the Python scoring rules."""

import numpy as np
import pytest

from dmrs._native import edge_phases
from dmrs.borderscan import BorderScan, similarity
from dmrs.phase import phases
from dmrs.sampling import Maps
from test_phase import image_of


@pytest.mark.parametrize("size", [10, 12, 16, 26])
@pytest.mark.parametrize("seed", range(4))
def test_native_phase_matches_reference(size, seed):
    image, center = image_of(size)
    rng = np.random.default_rng(seed)
    image = np.clip(image.astype(float) + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)
    args = (image, center + seed, center - seed, 10.2)
    np.testing.assert_allclose(phases(*args, half=size/2+1, native=True),
                               phases(*args, half=size/2+1), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("left_bar", [True, False])
@pytest.mark.parametrize("size", [10, 16, 26])
def test_native_places_match_python_border_scores(left_bar, size):
    image, center = image_of(size)
    maps = Maps(image, 10.2)
    grid = phases(image, center, center, 10.2, half=size/2+1, native=True)[:3]
    rows, timed_out = maps.native().phase_places((center+7, center-9), grid, size=size, left_bar=left_bar)
    assert not timed_out and len(rows) == 250
    a = np.array(rows)
    affine = similarity(a[:, 1], a[:, 2], a[:, 3], a[:, 4])
    scan = BorderScan(image, 10.2, size=size, left_bar=left_bar, maps=maps)
    expected = scan.scores_affine_turns(affine).max(axis=0) if left_bar else scan.scores_affine(affine)
    np.testing.assert_allclose(a[:, 0], expected, atol=1e-8)
    assert np.all(a[:, 5] == (scan.scores_affine_turns(affine).argmax(axis=0) if left_bar else 0))


def test_native_blank_and_spent_budget():
    image, center = image_of()
    blank = np.full_like(image, 235)
    assert phases(blank, center, center, 10, native=True) == (10., 0., 0., 0.)
    maps = Maps(image, 10)
    rows, timed_out = maps.native().phase_places((center, center), (10., -.5, -.5), budget=-1.)
    assert timed_out and len(rows) == 1


@pytest.mark.parametrize("weights,pitch,spread,steps", [
    ([np.nan], 10., .06, 31), ([-1.], 10., .06, 31), ([], 10., .06, 31),
    ([1.], 0., .06, 31), ([1.], 10., 1., 31), ([1.], 10., .06, 2),
])
def test_native_rejects_invalid_edges(weights, pitch, spread, steps):
    with pytest.raises(ValueError):
        edge_phases(np.array(weights, float), np.ones(4), 0., 0., pitch, spread, steps)


@pytest.mark.parametrize("kwargs", [
    {"center": (np.nan, 70)}, {"grid": (0., 0., 0.)}, {"grid": (10., np.inf, 0.)},
    {"size": 11}, {"size": 28}, {"budget": np.nan},
])
def test_native_rejects_invalid_placement(kwargs):
    image, center = image_of()
    options = {"center": (center, center), "grid": (10., -.5, -.5)}
    options.update(kwargs)
    with pytest.raises(ValueError):
        Maps(image, 10).native().phase_places(**options)


def test_locate_rejects_unknown_strategy():
    from dmrs import locate

    with pytest.raises(ValueError, match="strategy"):
        locate(np.full((100, 100, 3), 235, np.uint8), 10, (50, 50), 5, strategy="typo")
