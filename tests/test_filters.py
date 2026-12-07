"""Experimental filters must match the reference boundary rules."""

import cv2
import numpy as np
import pytest

from dmrs._native import minmax_filter, separable_filter
from dmrs.sampling import Maps


@pytest.mark.parametrize("pitch", [1.0, 3.5, 10.5])
def test_reused_dilation_preserves_original_maps(pitch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "maps_experiment.py"
    module_spec = importlib.util.spec_from_file_location("maps_experiment", path)
    experiment = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(experiment)
    image = np.random.default_rng(42).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    original, *_ = experiment.prepare(image, pitch, "baseline")
    actual = Maps(image, pitch)
    for name in ("ii_n", "ii_bad", "ii_step"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(original, name))


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (32, 47)])
@pytest.mark.parametrize("width", [1, 3, 7, 31, 63])
@pytest.mark.parametrize("threads", [1, 4])
def test_minmax_matches_opencv(shape, width, threads):
    image = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    box = np.ones((width, width), np.uint8)
    lo, hi = minmax_filter(image, width, threads=threads)
    np.testing.assert_array_equal(lo, cv2.erode(image, box))
    np.testing.assert_array_equal(hi, cv2.dilate(image, box))


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (32, 47)])
@pytest.mark.parametrize("sigma", [1.0, 2.0, 7.875, 15.75])
@pytest.mark.parametrize("threads", [1, 4])
def test_separable_matches_opencv(shape, sigma, threads):
    image = np.random.default_rng(42).uniform(0, 255, shape).astype(np.float32)
    width = int(round(sigma * 8 + 1)) | 1
    kernel = cv2.getGaussianKernel(width, sigma, cv2.CV_32F).ravel()
    expected = cv2.sepFilter2D(image, -1, kernel, kernel)
    got = separable_filter(image, kernel, threads=threads)
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=5e-5)


def test_reject_color_false_judges_a_colored_cover_by_brightness():
    image = np.full((90, 90, 3), 235, np.uint8)
    image[:, :45] = (200, 160, 60)   # bright, saturated cover: BGR
    image[30:60, 20:25] = 30         # ink on the cover
    kept = Maps(image, 10.0)
    off = Maps(image, 10.0, reject_color=False)
    region = (slice(31, 59), slice(10, 40))
    bad = lambda m: int(m.ii_bad[region[0].stop, region[1].stop] - m.ii_bad[region[0].stop, region[1].start]
                        - m.ii_bad[region[0].start, region[1].stop] + m.ii_bad[region[0].start, region[1].start])
    assert bad(off) < bad(kept)
    np.testing.assert_array_equal(Maps(image, 10.0, reject_color=True).ii_bad, kept.ii_bad)


def test_a_solid_black_patch_wider_than_the_judging_box_reads_as_zero():
    pitch = 10
    for width, zero in ((3, False), (6, True)):
        image = np.full((30 * pitch, 30 * pitch, 3), 235, np.uint8)
        a = 10 * pitch
        image[a:a + width * pitch, a:a + width * pitch] = 30
        maps = Maps(cv2.GaussianBlur(image, (0, 0), 0.8), float(pitch))
        center = a + width * pitch // 2
        value = maps.read(np.array([[center]]), np.array([[center]]), float(pitch))[0, 0]
        assert bool(value == 0.0) is zero


def test_wider_white_span_judges_a_wider_black_patch():
    pitch = 10
    image = np.full((30 * pitch, 30 * pitch, 3), 235, np.uint8)
    a = 10 * pitch
    image[a:a + 6 * pitch, a:a + 6 * pitch] = 30
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    c = a + 3 * pitch
    at = (np.array([[c]]), np.array([[c]]), float(pitch))
    assert Maps(image, float(pitch)).read(*at)[0, 0] == 0.0
    assert Maps(image, float(pitch), white_span=9).read(*at)[0, 0] != 0.0


def test_chroma_max_sets_aside_dark_colored_patch_but_not_ink():
    image = np.full((90, 150, 3), (200, 220, 235), np.uint8)   # cream paper, BGR
    image[:, :50] = (110, 60, 20)                               # dark blue, in shadow
    image[30:60, 100:130] = (25, 35, 45)                        # dark brown ink
    maps = Maps(image, 10.0, chroma_max=28.0)
    blue = maps.read(np.array([[25]]), np.array([[45]]), 10.0)[0, 0]
    ink = maps.read(np.array([[115]]), np.array([[45]]), 10.0)[0, 0]
    assert blue == 0.0
    assert ink < 0.0
