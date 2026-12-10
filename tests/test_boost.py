"""Boosts: ranking by adjusted regret, NumPy equal to Rust, and the stopping bound stays valid."""

import math
import re

import numpy as np
import pytest

from dmrs import spec
from dmrs.evidence import from_probability
from dmrs.regret import Candidate, decode, gb_of, llr_of
from dmrs.reference.regret import decode_np

SP = spec(10)
TRUTH_TEXT = "900612"
TRUTH = tuple(SP.codewords(TRUTH_TEXT))


def digit_pairs(index, byte):
    """The user's example: data is only digit pairs (+8), single digits (+4), unprintable bytes (-10)."""
    if 130 <= byte <= 229:
        return 8.0
    if 49 <= byte <= 58:
        return 4.0
    return -10.0 if byte <= 32 or byte == 128 or byte >= 230 else 0.0


def scene(text=TRUTH_TEXT, cover=0.5, wrong=2, seed=10, size=10):
    sp = spec(size)
    view = np.where(sp.symbol(text), -2.5, 3.42)
    view[:round(cover * size)] = 0
    y = llr_of(sp, view)
    if wrong:
        rng = np.random.default_rng(seed)
        y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
    return sp, y


def run(backend, sp, y, order=2, top_k=5, **kw):
    if backend == "np":
        return decode_np(y, gb_of(sp), order, top_k, sp=sp, **kw)
    threads = kw.pop("threads", 1)
    return decode(sp, y, order, None, top_k, threads, **kw)[0]


def same(a, b):
    assert [c.codeword for c in a] == [c.codeword for c in b]
    np.testing.assert_allclose([c.regret for c in a], [c.regret for c in b], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose([c.rank for c in a], [c.rank for c in b], rtol=1e-10, atol=1e-9)


def words(cands):
    return [c.codeword for c in cands]


BACKENDS = ["np", "rust"]


def test_scene_truth_is_outside_the_raw_top_two():
    sp, y = scene()
    raw = run("np", sp, y, top_k=400)
    assert words(raw).index(TRUTH) == 2


# ---- no boost changes nothing ----

@pytest.mark.parametrize("backend", BACKENDS)
def test_no_boost_equals_zero_boosts(backend):
    sp, y = scene()
    base = run(backend, sp, y, top_k=20)
    for kw in ({"codeword_boost": np.zeros((3, 256))}, {"codeword_boost": lambda i, v: 0},
               {"final": lambda t: 0.0}, {"final": lambda t: 0.0, "max_final_boost": 0.0}):
        same(run(backend, sp, y, top_k=20, **kw), base)
    assert all(c.rank == c.regret for c in base)


def test_candidate_is_a_pair_with_a_rank():
    c = Candidate(2.0, (1, 2), -3.0)
    r, w = c
    assert (r, w, c.regret, c.codeword, c.rank) == (2.0, (1, 2), 2.0, (1, 2), -3.0)
    assert c == (2.0, (1, 2)) and Candidate(1.0, (1,)).rank == 1.0


# ---- final boost ----

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fmax", [None, 8.0])
def test_list_boost(backend, fmax):
    sp, y = scene()
    the_list = {TRUTH_TEXT, "123456"}
    kw = dict(final=lambda t: 8 if t in the_list else 0, max_final_boost=fmax)
    got = run(backend, sp, y, top_k=3, **kw)
    assert sp.text_of(list(got[0].codeword[:3])) == TRUTH_TEXT
    assert got[0].rank == pytest.approx(got[0].regret - 16)
    assert got[1].rank == got[1].regret  # not in the list: no boost
    assert [c.rank for c in got] == sorted(c.rank for c in got)


@pytest.mark.parametrize("fmax", [None, 6.0])
def test_regex_format_boost_numpy_equals_rust(fmax):
    sp, y = scene()
    fmt = re.compile(r"D?[0-9]+", flags=re.ASCII).fullmatch
    kw = dict(final=lambda t: 6 if fmt(t) else 0, max_final_boost=fmax)
    a, b = run("np", sp, y, top_k=5, **kw), run("rust", sp, y, top_k=5, **kw)
    same(a, b)
    assert all(fmt(sp.text_of(list(c.codeword[:3]))) for c in a if c.rank != c.regret)
    assert a[0].rank == pytest.approx(a[0].regret - 12)


def test_final_without_a_declared_maximum_scores_every_pattern():
    sp, y = scene()
    _, n = decode(sp, y, 2, None, 3, final=lambda t: 0)
    assert n == 1 + 24 + 276
    _, n = decode(sp, y, 2, None, 3, final=lambda t: 0, max_final_boost=0)
    assert n < 1 + 24 + 276 + 10  # widening may rerun a pass, never more than the pool allows


def test_final_is_not_called_on_invalid_text():
    sp, y = scene(cover=0.5, wrong=3, seed=4, text="9006")
    seen = []
    decode_np(y, gb_of(sp), 2, 5, sp=sp, final=lambda t: seen.append(t) or 0.0)
    assert seen and all(isinstance(t, str) for t in seen)


# ---- per-codeword boost ----

@pytest.mark.parametrize("backend", BACKENDS)
def test_digit_pairs_table_and_callable(backend):
    sp, y = scene()
    table = np.array([[digit_pairs(i, v) for v in range(256)] for i in range(3)])
    a = run(backend, sp, y, top_k=5, codeword_boost=table)
    b = run(backend, sp, y, top_k=5, codeword_boost=digit_pairs)
    same(a, b)
    assert a[0].codeword == TRUTH and a[0].rank == pytest.approx(a[0].regret - 48)
    assert [c.rank for c in a] == sorted(c.rank for c in a)


def test_digit_pairs_numpy_equals_rust():
    sp, y = scene()
    same(run("np", sp, y, top_k=50, codeword_boost=digit_pairs),
         run("rust", sp, y, top_k=50, codeword_boost=digit_pairs))


def test_boost_rescues_a_truth_outside_the_raw_top_k():
    sp, y = scene()
    for backend in BACKENDS:
        assert TRUTH not in words(run(backend, sp, y, top_k=2))
        got = run(backend, sp, y, top_k=2, codeword_boost=digit_pairs)
        assert got[0].codeword == TRUTH  # retained by adjusted regret, not raw
        assert got[0].regret > run(backend, sp, y, top_k=2)[1].regret  # raw regret was worse than #2
        # The same through the final callable
        got = run(backend, sp, y, top_k=2, final=lambda t: 8 if t == TRUTH_TEXT else 0, max_final_boost=8)
        assert got[0].codeword == TRUTH


@pytest.mark.parametrize("backend", BACKENDS)
def test_penalty_demotes_an_unprintable_decode(backend):
    sp, y = scene(text="9006", wrong=3, seed=4)
    plain = run(backend, sp, y, top_k=5)
    top = plain[0].codeword
    assert any(digit_pairs(0, b) < 0 for b in top[:3])  # the raw winner has an unprintable byte
    pen = lambda i, v: -10.0 if digit_pairs(i, v) < 0 else 0.0
    got = run(backend, sp, y, top_k=5, codeword_boost=pen)
    assert got[0].codeword != top
    pos = words(run(backend, sp, y, top_k=400, codeword_boost=pen)).index(top)
    assert pos > 0 and all(c.rank >= got[0].rank for c in got)


# ---- ties and determinism ----

@pytest.mark.parametrize("size", [10, 12])
def test_ties_and_threads(size):
    sp = spec(size)
    y = np.random.default_rng(size).choice([-2.0, 0.0, 2.0], 8 * sp.nc)
    tab = np.random.default_rng(1).choice([0.0, 2.0, 4.0], (sp.nd, 256))
    ref = run("np", sp, y, order=2, top_k=30, codeword_boost=tab)
    for threads in (1, 2, 5):
        got = run("rust", sp, y, order=2, top_k=30, codeword_boost=tab, threads=threads)
        same(got, ref)
        assert got == decode(sp, y, 2, None, 30, threads, codeword_boost=tab)[0]
    fin = lambda t: float(len(t) % 3)
    ref = run("np", sp, y, order=2, top_k=30, final=fin)
    for threads in (1, 4):
        same(run("rust", sp, y, order=2, top_k=30, final=fin, threads=threads), ref)


# ---- the stopping bound ----

@pytest.mark.parametrize("size,order", [(10, 3), (12, 2)])
@pytest.mark.parametrize("seed", range(6))
def test_bound_never_loses_a_candidate_numpy_scores_everything(size, order, seed):
    sp, y = scene(text="9006", cover=0.3 + 0.1 * (seed % 3), wrong=seed % 4, seed=seed, size=size)
    rng = np.random.default_rng(seed)
    tab = rng.normal(0, 4, (sp.nd, 256)) * (rng.random((sp.nd, 256)) < 0.2)
    ref = run("np", sp, y, order=order, top_k=5, codeword_boost=tab)  # no bound: every pattern is scored
    same(run("rust", sp, y, order=order, top_k=5, codeword_boost=tab), ref)
    fin = lambda t: 5.0 if t[:1] in "0123" else 0.0
    ref = run("np", sp, y, order=order, top_k=5, codeword_boost=tab, final=fin)
    same(run("rust", sp, y, order=order, top_k=5, codeword_boost=tab, final=fin, max_final_boost=5), ref)


def test_a_boost_stops_the_unboosted_early_exit():
    sp, y = scene(cover=0.0, wrong=0)
    plain = decode(sp, y, 4, None, 1)[1]
    assert plain == 1  # clean read: exact bound stops at once
    big = np.zeros((3, 256))
    big[:, 0] = 50.0
    _, n = decode(sp, y, 4, None, 1, codeword_boost=big)
    assert n > 1  # a boost can move a high-cost pattern to the front, so the bound loosens
    best = decode(sp, y, 1, None, 1, codeword_boost=big)[0]
    assert best == decode_np(y, gb_of(sp), 1, 1, codeword_boost=big)


# ---- the margin window ----

@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("kind", ["none", "table", "final", "final_max"])
@pytest.mark.parametrize("margin", [0.0, 2.0, 5.0, 10.0])
def test_margin_returns_everything_within_it_of_the_best(order, kind, margin):
    sp, y = scene(wrong=3, seed=3)
    kw = {"none": {}, "table": {"codeword_boost": digit_pairs},
          "final": {"final": lambda t: 8 if t.isdigit() else 0},
          "final_max": {"final": lambda t: 8 if t.isdigit() else 0, "max_final_boost": 8.0}}[kind]
    everything = run("np", sp, y, order=order, top_k=100000, **kw)  # no bound: every pattern is scored
    want = [c for c in everything if c.rank <= everything[0].rank + 2 * margin + 1e-9]
    for threads in (1, 3):
        got, _ = decode(sp, y, order, margin, 100000, threads, **kw)
        same(got, want)
        assert not got.capped


def test_margin_limit_marks_a_cut_list():
    sp, y = scene(cover=0.5, wrong=0)
    y = y.copy()
    got, _ = decode(sp, y, 3, 50.0, 7)
    assert len(got) == 7 and got.capped
    got, _ = decode(sp, y, 3, 0.0, 7)
    assert not got.capped


def test_default_margin_is_ten_nats_and_max_order_six():
    sp, y = scene()
    a, _ = decode(sp, y)
    b, _ = decode(sp, y, 6, 10.0, 1000)
    same(a, b)
    assert all(c.rank <= a[0].rank + 20 + 1e-9 for c in a)


def test_a_smaller_margin_returns_a_prefix():
    sp, y = scene(cover=0.5, wrong=1)
    wide, _ = decode(sp, y, 4, 10.0)
    narrow, _ = decode(sp, y, 4, 3.0)
    same(narrow, wide[:len(narrow)])
    assert len(narrow) <= len(wide)


# ---- invalid inputs ----

BAD = [
    {"codeword_boost": np.zeros((3, 255))},
    {"codeword_boost": np.zeros((2, 256))},
    {"codeword_boost": np.zeros(256)},
    {"codeword_boost": np.full((3, 256), np.nan)},
    {"codeword_boost": np.full((3, 256), np.inf)},
    {"codeword_boost": lambda i, v: float("nan")},
    {"codeword_boost": lambda i, v: -math.inf},
    {"codeword_boost": "boost"},
    {"final": 5},
    {"final": lambda t: 1, "max_final_boost": math.nan},
    {"final": lambda t: 1, "max_final_boost": math.inf},
    {"final": lambda t: math.nan},
    {"final": lambda t: math.inf, "max_final_boost": None},
    {"final": lambda t: 9, "max_final_boost": 8},
    {"max_final_boost": 1.0},
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", BAD)
def test_invalid_boosts_raise_value_error(backend, bad):
    sp, y = scene()
    with pytest.raises(ValueError):
        run(backend, sp, y, **bad)
    if backend == "rust":
        with pytest.raises(ValueError):
            decode(sp, y, 2, 10.0, **bad)


def test_final_needs_the_spec_in_the_reference():
    sp, y = scene()
    with pytest.raises(ValueError):
        decode_np(y, gb_of(sp), 2, 5, final=lambda t: 0)


def test_native_rejects_a_bad_table_directly():
    from dmrs import rust
    sp, y = scene()
    for tab in (np.zeros((3, 255)), np.full((3, 256), np.nan), np.zeros((4, 256))):
        with pytest.raises(ValueError):
            rust.regret_decode(y, gb_of(sp), 2, 5, 1, None, tab)
