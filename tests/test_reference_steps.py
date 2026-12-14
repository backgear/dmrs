"""Keep reference sampling independent of OpenCV's CPU-specific interpolation."""

import numpy as np

from dmrs.reference.steps import _sample


def test_bilinear_sampling_has_unfused_float32_rounding_and_replicated_borders():
    plane = np.array([[4.6, 5.1], [4.9, 3.2]], dtype=np.float32)
    affine = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    u = np.array([[0.7378377914428711, -0.25, 1.75, -2.0, 3.0]])
    v = np.array([[0.956267237663269, 0.5, 0.5, -3.0, 4.0]])
    actual = _sample([plane], affine, u, v)
    assert actual.dtype == np.float32
    assert actual.shape == (1, 5, 1)
    # The first sample is 0x406d06e1 with fused lerps, one ULP above
    # the native kernel's three separately rounded float32 lerps.
    expected = np.array([3.7035446166992188, 4.75, 4.15, 4.6, 3.2], dtype=np.float32)
    np.testing.assert_array_equal(actual.ravel().view(np.uint32), expected.view(np.uint32))
