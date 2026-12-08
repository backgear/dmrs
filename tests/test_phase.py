"""Edge-phase placement migrated from screwsort; no drawer or inventory dependency."""

import time

import cv2
import numpy as np
import pytest

from dmrs import spec
from dmrs.border import border
from dmrs.phase import phases, place_by_phase
from dmrs.sampling import soft_sampler


def image_of(size=10, pitch=10):
    image = np.full(((size + 4) * pitch, (size + 4) * pitch, 3), 235, np.uint8)
    code = np.kron(spec(size).symbol("9006"), np.ones((pitch, pitch), bool))
    image[2 * pitch:(size + 2) * pitch, 2 * pitch:(size + 2) * pitch][code] = 20
    center = (size + 4) * pitch / 2 - 0.5
    return image, center


@pytest.mark.parametrize("size", [10, 12, 16, 26])
def test_phase_recovers_pitch_and_boundary(size):
    image, center = image_of(size)
    pitch, x, y, strength = phases(image, center, center, 10.2, half=size / 2 + 1)
    assert abs(pitch - 10) < 0.25
    # Raster edges fall between pixels, at multiples of ten minus half a pixel.
    assert abs((x + 0.5 + pitch / 2) % pitch - pitch / 2) < 1
    assert abs((y + 0.5 + pitch / 2) % pitch - pitch / 2) < 1
    assert strength > 0.05


def test_blank_wall_has_no_phase():
    image = np.full((140, 140, 3), 200, np.uint8)
    assert phases(image, 70, 70, 10) == (10., 0., 0., 0.)


@pytest.mark.parametrize("size", [10, 16])
def test_integer_offsets_are_settled_by_the_border(size):
    image, center = image_of(size)
    sample = soft_sampler(image, 10, size)
    judge = lambda view, floor: (border(size).score(view), None)
    found, strength = place_by_phase(image, sample, judge, (center + 9, center - 7, 1.), 10, size=size)
    assert np.hypot(found.at[0] - center, found.at[1] - center) < 2
    assert abs(found.at[2] - 1) < 0.04
    assert not found.timed_out and strength > 0.05


def test_spent_deadline_and_all_negative_infinity_judges_still_return_a_place():
    image, center = image_of()
    sample = soft_sampler(image, 10)
    found, _ = place_by_phase(image, sample, lambda view, floor: (-np.inf, None),
                              (center, center, 1.), 10, deadline=time.monotonic())
    assert found.timed_out and np.isfinite(found.at).all()


@pytest.mark.parametrize("options", [{"module_px": 0}, {"spread": 0}, {"spread": 1},
                                     {"steps": 2}, {"cx": np.nan}, {"cx": 1e6}])
def test_invalid_phase_inputs(options):
    args = dict(cx=70, cy=70, module_px=10)
    args.update(options)
    with pytest.raises(ValueError):
        phases(np.full((140, 140, 3), 200, np.uint8), **args)
