"""Chase-II plus errors-and-erasures Reed-Solomon, and its merge with regret-OSD. Small and fast."""

import random

import numpy as np
import pytest

from dmrs import spec
from dmrs.evidence import from_probability
from dmrs.hybrid import chase, hybrid, rs_decode, syndromes
from dmrs.regret import decode, gb_of, llr_of
from dmrs.reference.regret import decode_np


def view(size, cover=0.0, wrong=(), text="9006"):
    sp = spec(size)
    v = from_probability(sp.symbol(text).astype(float))
    v[:round(cover * size)] = 0.0
    y = llr_of(sp, v)
    for i in wrong:
        y[i] *= -1
    return sp, y, tuple(sp.codewords(text))


@pytest.mark.parametrize("size", [10, 12, 16])
def test_rs_decode_corrects_everything_inside_the_budget(size):
    sp, rnd = spec(size), random.Random(size)
    for _ in range(25):
        cw = sp.codewords("".join(rnd.choice("0123456789") for _ in range(4)))
        e = rnd.randrange(sp.ne + 1)
        t = rnd.randrange((sp.ne - e) // 2 + 1)
        spots = rnd.sample(range(sp.nc), e + t)
        r = list(cw)
        for i in spots:
            r[i] ^= rnd.randrange(1, 256) if i in spots[e:] else rnd.randrange(256)
        out = rs_decode(r, sp.ne, spots[:e])
        assert out is not None and out[0] == cw and out[1] == t


def test_rs_decode_refuses_more_erasures_than_parity_and_clean_words_have_zero_syndromes():
    sp = spec(10)
    cw = sp.codewords("9006")
    assert not any(syndromes(cw, sp.ne))
    assert rs_decode(cw, sp.ne, range(sp.ne + 1)) is None
    assert rs_decode(cw, sp.ne) == (cw, 0)


def test_chase_without_cover_reads_what_the_hard_decision_hides():
    sp, y, truth = view(12, wrong=(5, 40, 77))  # three wrong modules, t = 3 at 12x12
    found, info = chase(sp, y, p=2)
    assert found[0][1] == truth and info["usable"] and info["erasures"] == 0


def test_chase_flips_repair_one_error_beyond_the_decoder():
    # Three wrong modules in distinct bytes at 10x10 exceed t = 2. Make the third one the weakest, so a flip finds it.
    sp, y, truth = view(10)
    for i in (3, 20, 50):
        y[i] *= -1
    y[50] *= 0.1
    assert chase(sp, y, p=0)[0] == []
    assert chase(sp, y, p=2)[0][0][1] == truth
    assert chase(sp, y, p=2, unit="byte")[0][0][1] == truth


def test_chase_cannot_use_a_view_with_more_erased_bytes_than_parity():
    sp, y, _ = view(10, cover=0.5)
    found, info = chase(sp, y)
    assert found == [] and not info["usable"] and info["erasures"] > sp.ne


def test_bad_unit_raises():
    sp, y, _ = view(10)
    with pytest.raises(ValueError):
        chase(sp, y, unit="word")


def test_hybrid_ranks_both_lists_by_raw_regret_and_counts_a_shared_codeword_once():
    a, b, c = (1, 2), (3, 4), (5, 6)
    merged = hybrid([(9.0, a), (2.0, b)], [(5.0, c), (2.0, b)], top_k=3)
    assert merged == [(2.0, b), (5.0, c), (9.0, a)]
    assert hybrid([(1.0, a)], [], top_k=2) == [(1.0, a)]


@pytest.mark.parametrize("size,wrong", [(10, (3, 20, 50)), (12, (2, 63, 76)), (12, (41, 49, 51)), (12, (22, 31, 67))])
def test_hybrid_rescues_what_order_one_osd_loses_and_never_drops_osds_answer(size, wrong):
    sp, y, truth = view(size, wrong=wrong)
    osd = [(c[0], tuple(c[1])) for c in decode(sp, y, max_order=1, margin=None, limit=2)[0]]
    chased, _ = chase(sp, y, p=2)
    merged = hybrid(osd, chased, 2)
    if osd[0][1] == truth:
        assert merged[0][1] == truth
    assert merged[0][0] <= osd[0][0]  # the merge keeps the best of both
    if size == 12:
        assert merged[0][1] == truth and osd[0][1] != truth


def test_hybrid_matches_the_numpy_reference_osd_list():
    sp, y, _ = view(10, cover=0.2, wrong=(3, 20))
    fast = [(c[0], tuple(c[1])) for c in decode(sp, y, max_order=2, margin=None, limit=2)[0]]
    ref = [(c[0], tuple(c[1])) for c in decode_np(y, gb_of(sp), order=2, top_k=2)]
    chased, _ = chase(sp, y, p=2)
    assert [cw for _, cw in hybrid(fast, chased)] == [cw for _, cw in hybrid(ref, chased)]
