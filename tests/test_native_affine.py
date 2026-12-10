"""The native affine search and step border must reproduce the NumPy reference, called side by side."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from dmrs import rust, steps
from dmrs.borderscan import BorderScan
from dmrs.reference import affine as reference
from dmrs.reference import steps as ref_steps
from dmrs.sampling import Maps

IMAGE = Path(__file__).parent / "fixtures" / "images" / "bins-f.png"
SMALL = dict(reach=1.0, step=0.25, degrees=(-2.0, 0.0, 2.0), scales=(0.95, 1.05), aspects=(0.84, 1.0),
             shears=(-0.15, 0.0), starts=6, keep=4)


@pytest.fixture(scope="module")
def bins():
    image = cv2.imread(str(IMAGE))
    maps = Maps(image, 5.6, chroma_max=28.0)
    return image, maps


def _grids(n=6, seed=3):
    rng = np.random.default_rng(seed)
    A = np.tile(np.array([[5.6, 1.0, 120.0], [0.3, 5.0, 120.0]]), (n, 1, 1))
    A += rng.normal(0, [[0.3, 0.3, 3.0], [0.3, 0.3, 3.0]], A.shape)
    return A


@pytest.mark.parametrize("left_bar", [True, False])
@pytest.mark.parametrize("threads", [1, 3])
def test_rust_affine_search_matches_reference(bins, left_bar, threads):
    image, maps = bins
    scan = BorderScan(image, 5.6, 10, left_bar=left_bar, maps=maps)
    want = reference.affine_places(scan, (120.0, 120.0), 5.6, left_bar=left_bar, **SMALL)
    got = maps.native().affine_places((120.0, 120.0), size=10, left_bar=left_bar, threads=threads,
                                      **{k: list(v) if isinstance(v, tuple) else v for k, v in SMALL.items()})
    assert len(got) == len(want)
    for (s, t, a), (gs, gt, ga) in zip(want, got):
        assert gt == t and abs(gs - s) < 1e-8
        np.testing.assert_allclose(np.reshape(ga, (2, 3)), a, atol=1e-9)


def test_rust_turn_scores_match_borderscan(bins):
    image, maps = bins
    A = _grids()
    want = BorderScan(image, 5.6, 10, maps=maps).scores_affine_turns(A)
    got = maps.native().scores_affine_turns(A).reshape(4, -1)
    np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.mark.parametrize("left_bar", [True, False])
def test_rust_step_border_matches_reference(bins, left_bar):
    image, _ = bins
    planes = np.stack(steps._planes(image))
    A = _grids()
    want = ref_steps.step_border(planes, A, 10, left_bar=left_bar)
    got = rust.step_border(planes, A, 10, left_bar=left_bar)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    assert np.isfinite(got[0]).all() and (np.isfinite(got[1:]).all() if left_bar else np.isneginf(got[1:]).all())


def test_steps_border_uses_rust_when_built():
    assert steps.step_border is rust.step_border


@pytest.mark.parametrize("bad", [dict(step=0.0), dict(scales=[]), dict(aspects=[-1.0]), dict(starts=0),
                                 dict(degrees=[float("nan")]), dict(size=11)])
def test_rust_affine_search_rejects_bad_options(bins, bad):
    _, maps = bins
    with pytest.raises(ValueError):
        maps.native().affine_places((120.0, 120.0), **bad)


@pytest.mark.parametrize("impl", [ref_steps.step_border, rust.step_border])
def test_both_step_borders_reject_bad_inputs(bins, impl):
    image, _ = bins
    planes = np.stack(steps._planes(image))
    with pytest.raises(ValueError):
        impl(planes, _grids(), 11)
    with pytest.raises(ValueError):
        impl(planes[:2], _grids(), 10)
    with pytest.raises(ValueError):
        impl(planes, _grids(), 10, clip=0.0)
    bad = _grids()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        impl(planes, bad, 10)
