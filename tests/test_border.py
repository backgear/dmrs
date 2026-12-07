import numpy as np
import pytest

from dmrs import border as B, generic
from dmrs.evidence import border_score as ten, from_probability


def noisy(sp, text, rng, hide=0.3):
    v = sp.symbol(text).astype(float)
    v = np.clip(np.where(v > 0.5, 0.9, 0.1) + rng.normal(0, 0.15, v.shape), 0, 1)
    v = from_probability(v)
    v[rng.random(v.shape) < hide] = 0.0
    return v


@pytest.mark.parametrize("size", generic.SIZES)
def test_it_agrees_with_the_full_border_score(size):
    sp = generic.spec(size)
    rng = np.random.default_rng(size)
    for _ in range(5):
        v = noisy(sp, "4711", rng)
        assert abs(B.border_score(size, v) - generic.border_score(sp, v)) < 1e-10


def test_the_10x10_matches_the_specialised_score():
    v = noisy(generic.spec(10), "9006", np.random.default_rng(1))
    assert abs(B.border_score(10, v) - ten(v)) < 0.1


def test_the_true_grid_beats_every_shifted_one():
    sp = generic.spec(12)
    rng = np.random.default_rng(3)
    canvas = np.zeros((20, 20))
    canvas[3:15, 5:17] = noisy(sp, "AB", rng, hide=0.2)
    dy, dx = np.meshgrid(np.arange(0, 9), np.arange(0, 9), indexing="ij")
    scores = B.border(12).scores(canvas, dy.ravel(), dx.ravel()).reshape(9, 9)
    assert np.unravel_index(scores.argmax(), scores.shape) == (3, 5)
    second = np.sort(scores.ravel())[-2]
    assert scores.max() - second > 5


def test_offsets_agree_with_scoring_one_window_at_a_time():
    sp = generic.spec(10)
    rng = np.random.default_rng(4)
    canvas = from_probability(rng.random((16, 16)))
    canvas[rng.random((16, 16)) < 0.3] = 0.0
    b = B.border(10)
    one = [b.score(canvas[y:y + 10, x:x + 10]) for y, x in [(0, 0), (2, 3), (6, 6)]]
    many = b.scores(canvas, np.array([0, 2, 6]), np.array([0, 3, 6]))
    assert np.allclose(one, many)


def test_a_grid_hanging_off_the_canvas_counts_those_modules_as_hidden():
    b = B.border(10)
    canvas = np.zeros((10, 10))
    fully_off = b.scores(canvas, np.array([50]), np.array([50]))[0]
    assert fully_off == 0.0


def test_a_first_print_label_leaves_the_left_bar_out():
    v = from_probability(generic.spec(10).symbol("9006").astype(float))
    thin = v.copy()
    thin[:, 0] *= -1
    assert len(B.border(10)) == 36 and len(B.border(10, left_bar=False)) == 26
    assert B.border(10, left_bar=False).score(thin) == B.border(10, left_bar=False).score(v)
    assert B.border(10).score(thin) < B.border(10).score(v) - 10


def test_turn_scores_pick_the_quarter_turn_of_a_turned_label():
    import numpy as np
    from dmrs import spec
    from dmrs.border import border

    sp = spec(10)
    base = np.where(sp.border(), -2.5, 3.42)  # border only; the interior stays neutral
    base[1:-1, 1:-1] = 0
    edge = border(10)
    for k in range(4):
        turned = np.rot90(base, k)
        scores = edge.turn_scores(turned[edge.rows, edge.cols])
        assert int(np.argmax(scores)) == k
        assert scores[k] == pytest.approx(edge.score(np.rot90(turned, -k)))
        assert np.sort(scores)[-1] - np.sort(scores)[-2] > 5


def test_turn_scores_need_the_full_border():
    import numpy as np
    from dmrs.border import border

    with pytest.raises(ValueError):
        border(10, left_bar=False).turn_scores(np.zeros((1, 32)))
