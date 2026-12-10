"""Candidate bytes and tie order are exact; floating regrets may round differently."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from dmrs import spec
from dmrs.evidence import from_probability
from dmrs.regret import bits_of, decode, gb_of, llr_of, locate
from dmrs.reference.regret import decode_np


def assert_same(actual, expected):
    assert [cw for _, cw in actual] == [cw for _, cw in expected]
    np.testing.assert_allclose([r for r, _ in actual], [r for r, _ in expected], rtol=1e-10, atol=1e-9)


def test_original_sample():
    path = Path(__file__).parent / "oracles" / "t2_original.py"
    module_spec = importlib.util.spec_from_file_location("t2_original", path)
    oracle = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(oracle)
    sp = spec(10)
    np.testing.assert_array_equal(gb_of(sp), oracle.build_binary_generator())
    # Compare the whole oracle enumeration without treating floating-point
    # cancellation noise as a meaningful ordering within ties.
    canonical = lambda rows: sorted(rows, key=lambda row: (round(row[0], 9), row[1]))
    original = oracle.decode_osd(oracle.llr, max_order=3, top_k=3000)
    # The oracle is the original method, kept as written: positive white. dmrs takes positive black.
    reference = decode_np(-oracle.llr, gb_of(sp), order=3, top_k=3000)
    assert_same(canonical(reference), canonical(original))
    for threads in (1, 2):
        got, examined = decode(sp, -oracle.llr.reshape(-1), max_order=3, margin=None, limit=100, threads=threads)
        assert_same(got, reference[:100])
        assert examined > 0


@pytest.mark.parametrize("size", [10, 12, 16, 26])
@pytest.mark.parametrize("kind", ["clean", "covered", "wrong", "ties", "unseen"])
@pytest.mark.parametrize("threads", [1, 2])
def test_native_matches_reference(size, kind, threads):
    sp = spec(size)
    rng = np.random.default_rng(size)
    view = from_probability(sp.symbol("9006").astype(float))
    if kind in ("covered", "wrong"):
        view[:size // 2] = 0.0
    y = llr_of(sp, view)
    if kind == "wrong":
        y[rng.choice(len(y), 3, replace=False)] *= -1
    elif kind == "ties":
        y = rng.choice([-2.0, 0.0, 2.0], len(y))
    elif kind == "unseen":
        y[:] = 0
    # Order two on the small symbols, one on the large ones: bounded correctness
    # checks, not a local performance sweep.
    order = 2 if size <= 12 else 1
    expected = decode_np(y, gb_of(sp), order=order, top_k=20)
    got, examined = decode(sp, y, max_order=order, margin=None, limit=20, threads=threads)
    assert_same(got, expected)
    assert 0 < examined <= sum(__import__("math").comb(8 * sp.nd, n) for n in range(order + 1))


@pytest.mark.parametrize("size,cover,wrong,flips,order,rank", [
    (10, 0.5, 2, 0, 1, 1),
    (12, 0.5, 2, 1, 1, 4),
    (10, 0.3, 4, 2, 1, None),
    (10, 0.3, 4, 2, 2, 1),
    (10, 0.3, 8, 2, 2, 2),
])
def test_observed_errors_are_not_the_osd_order(size, cover, wrong, flips, order, rank):
    sp = spec(size)
    view = np.where(sp.symbol("9006"), 2.5, -3.42)
    view[:round(cover * size)] = 0
    y = llr_of(sp, view)
    rng = np.random.default_rng(1000 * size + wrong)
    y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
    truth = tuple(sp.codewords("9006"))
    assert locate(sp, y, truth, cap=1)[0] == flips
    results, _ = decode(sp, y, max_order=order, margin=None, limit=5)
    words = [cw for _, cw in results]
    actual_rank = words.index(truth) + 1 if truth in words else None
    assert actual_rank == rank


def test_llr_hidden_and_channel_direction():
    sp = spec(10)
    view = np.zeros((10, 10))
    np.testing.assert_array_equal(llr_of(sp, view), 0)
    for value, sign in [(0, -1), (1, 1)]:
        view[:] = from_probability(value)
        assert (llr_of(sp, view) * sign > 0).all()


def test_locate_is_codeword_rank_not_image_position():
    sp = spec(10)
    cw = sp.codewords("9006")
    y = llr_of(sp, from_probability(sp.symbol("9006").astype(float)))
    assert locate(sp, y, cw) == (0, 0.0, 0)
    from dmrs import rust
    target = bits_of(cw)
    target[-1] ^= 1
    assert rust.regret_locate(y, gb_of(sp), target) == (-1, -1.0, -1)


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"order": 7}])
def test_invalid_np_options(kwargs):
    with pytest.raises(ValueError):
        decode_np(np.zeros(64), gb_of(spec(10)), **kwargs)


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"max_order": 7}, {"margin": -1.0}, {"margin": float("nan")},
                                    {"threads": 0}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        decode(spec(10), np.zeros(64), **kwargs)


def test_numpy_reference_stops_at_order_4():
    with pytest.raises(ValueError):
        decode_np(np.zeros(64), gb_of(spec(10)), order=5)


@pytest.mark.parametrize("bad", ["nan", "rank", "binary", "shape"])
def test_invalid_native_inputs_raise_not_panic(bad):
    from dmrs import rust
    y = np.zeros(64)
    g = gb_of(spec(10)).copy()
    if bad == "nan":
        y[0] = np.nan
    elif bad == "rank":
        g[:] = 0
    elif bad == "binary":
        g[0, 0] = 2
    else:
        y = y[:-1]
    with pytest.raises(ValueError):
        rust.regret_decode(y, g)


@pytest.mark.parametrize("kind", ["digits", "pairs"])
@pytest.mark.parametrize("wrong", [0, 3])
def test_known_bits_match_filtering_the_plain_search(kind, wrong):
    """Fixing the bits a label format implies gives the plain list's members that obey them, with equal regrets
    (for these views, where the best codeword overall already obeys them, so both windows share an anchor)."""
    sp = spec(10)
    rng = np.random.default_rng(5 + wrong)
    data = (rng.integers(49, 59, 3) if kind == "digits" else rng.integers(130, 230, 3)).tolist()
    cw = data + sp.parity(data)
    y = np.where(bits_of(cw) == 1, 3.0, -3.0).astype(float)
    y[rng.choice(64, wrong, replace=False)] *= -1
    known = {}
    for i in range(3):
        if kind == "pairs":
            known[8 * i] = 1
        else:
            known.update({8 * i + b: v for b, v in enumerate((0, 0, 1, 1))})
    got, _ = decode(sp, y, 6, 10.0, 100000, known=known)
    plain, _ = decode(sp, y, 6, 10.0, 100000)
    obeys = [c for c in plain if all(((c.codeword[j // 8] >> (7 - j % 8)) & 1) == v for j, v in known.items())]
    assert [c.codeword for c in got] == [c.codeword for c in obeys]
    assert [round(c.regret, 9) for c in got] == [round(c.regret, 9) for c in obeys]
    assert got[0].codeword == tuple(cw)


def test_known_bits_validation():
    sp = spec(10)
    y = np.zeros(64)
    for bad in ({24: 1}, {0: 2}, {-1: 0}, {i: 0 for i in range(24)}):
        with pytest.raises(ValueError):
            decode(sp, y, known=bad)
    with pytest.raises(ValueError):
        decode(sp, y, known={0: 1}, final=lambda t: 0)


def test_capped_is_set_when_the_limit_drops_codewords_inside_the_margin():
    """All-zero evidence ties every codeword: the list must report it was cut, not look complete."""
    sp = spec(10)
    m, _ = decode(sp, np.zeros(64))
    assert len(m) == 1000 and m.capped
    m, _ = decode(sp, np.zeros(64), limit=10**6, max_order=2)  # 301 patterns, all kept
    assert len(m) == 301 and not m.capped
    m, _ = decode(sp, np.zeros(64), limit=301, max_order=2)    # exactly full, nothing dropped
    assert len(m) == 301 and not m.capped
    m, _ = decode(sp, np.zeros(64), limit=300, max_order=2)    # one dropped
    assert len(m) == 300 and m.capped
