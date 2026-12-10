import numpy as np
import pytest

from dmrs import Candidates, spec
from dmrs.border import border
from dmrs.evidence import from_probability, log_scores
from dmrs.regret import bits_of, llr_of, regret_of


def test_zero_contributes_nothing_everywhere():
    sp = spec(10)
    view = np.zeros((10, 10))
    np.testing.assert_array_equal(log_scores(view), 0)
    assert border(10).score(view) == 0
    np.testing.assert_array_equal(Candidates(sp, ["9006", "AB"]).scores(view), 0)
    np.testing.assert_array_equal(llr_of(sp, view), 0)


def test_small_weights_are_not_erased():
    black, white = log_scores(np.array([0.05, -0.05, 0.0]))
    np.testing.assert_allclose(black - white, [0.05, -0.05, 0.0], atol=1e-15)
    assert white[0] < 0 < black[0]
    assert black[1] < 0 < white[1]


def test_score_differences_equal_half_regret_differences():
    sp = spec(10)
    view = np.random.default_rng(42).normal(size=(10, 10))
    view[:3] = 0
    candidates = Candidates(sp, ["9006", "AB", "1234"])
    y = llr_of(sp, view)
    regrets = np.array([regret_of(y, bits_of(cw)) for cw in candidates.cw])
    baselines = candidates.scores(view) + regrets / 2
    np.testing.assert_allclose(baselines, baselines[0], atol=2e-6)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_is_not_an_unseen_sentinel(value):
    view = np.zeros((10, 10))
    view[1, 1] = value
    with pytest.raises(ValueError):
        llr_of(spec(10), view)
    with pytest.raises(ValueError):
        border(10).score(view)


def test_probability_adapter_keeps_demo_weights_at_the_boundary():
    y = from_probability(np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(y, np.log([0.03 / 0.92, 1.0, 0.97 / 0.08]), atol=1e-15)
    assert y[0] < 0 and y[1] == 0 and y[2] > 0
    assert abs(y[0]) != abs(y[2])
