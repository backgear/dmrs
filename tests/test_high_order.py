"""Experiment helpers behind docs/high-order.md: small, exact checks against the reference decoder."""

import numpy as np
import pytest

from dmrs import _experimental_high_order as h
from dmrs import spec
from dmrs.regret import bits_of, gb_of, llr_of, regret_of
from dmrs.reference.regret import decode_np


def view(size, text, cover, wrong, seed):
    sp = spec(size)
    v = np.where(sp.symbol(text), 2.5, -3.42)
    v[:round(cover * size)] = 0
    y = llr_of(sp, v)
    if wrong:
        y[np.random.default_rng(seed).choice(np.flatnonzero(y), wrong, replace=False)] *= -1
    return sp, y


def test_patterns_counts():
    assert h.patterns(24, 0) == 1
    assert h.patterns(24, 4) == 1 + 24 + 276 + 2024 + 10626
    assert h.patterns(352, 1) == 353


def test_need_clean_view_needs_nothing():
    sp, y = view(10, "900612", 0, 0, 0)
    n = h.need(gb_of(sp), y, bits_of(sp.codewords("900612")))
    assert (n["V"], n["H"], n["F"], n["free"]) == (0, 0, 0, 0)


def test_need_counts_lies_in_the_basis_only():
    sp, y = view(10, "900612", 0.5, 2, 3)
    n = h.need(gb_of(sp), y, bits_of(sp.codewords("900612")))
    assert n["free"] == 0 and 0 <= n["V"] <= 2 and n["H"] == 0
    # the reference decoder must reach the truth at exactly the order need() reports
    top = decode_np(y, gb_of(sp), max(n["F"], 1), 2000)
    assert tuple(sp.codewords("900612")) in [c.codeword for c in top]


def test_hidden_basis_bits_cost_no_regret():
    # 70% cover at 10x10 leaves fewer visible bits than K, so hidden basis bits exist
    sp, y = view(10, "900612", 0.7, 0, 0)
    G = gb_of(sp)
    n = h.need(G, y, bits_of(sp.codewords("900612")))
    assert n["free"] > 0
    top = decode_np(y, G, 3, 20)
    assert {round(c.regret, 9) for c in top} == {0.0}  # every setting of them ties


def test_dfs_matches_reference_regrets():
    for cover, wrong in ((0.0, 2), (0.5, 2), (0.3, 3)):
        sp, y = view(10, "900612", cover, wrong, 1)
        ref = decode_np(y, gb_of(sp), 3, 5)
        out, nodes = h.dfs_search(gb_of(sp), y, 3, 5)
        assert [round(r, 6) for r, _ in out] == [round(c.regret, 6) for c in ref]
        assert nodes <= h.patterns(24, 3)


def test_count_within_is_a_lower_bound_on_dfs_nodes():
    sp, y = view(10, "900612", 0.0, 4, 2)
    out, nodes = h.dfs_search(gb_of(sp), y, 6, 1)
    assert h.count_within(gb_of(sp), y, 6, out[0][0]) <= nodes


def test_known_bits_and_shorten_keep_the_truth():
    sp, y = view(12, "900612", 0.3, 1, 5)
    G = gb_of(sp)
    truth = bits_of(sp.codewords("900612"))
    known = h.known_bits(sp, 3, "pairs")
    assert len(known) == 8 * (sp.nd - 3) + 3
    assert all(truth[j] == v for j, v in known.items())
    G2, y2, keep, w = h.shorten(G, y, known)
    assert G2.shape[0] == 8 * sp.nd - len(known)
    # the truth is w ^ c', and its regret against y' equals its regret against y
    cp = truth ^ w
    assert regret_of(y2, cp) == pytest.approx(regret_of(y, truth))
    n = h.need(G2, y2, cp)
    assert n["F"] <= 2


def test_inject_makes_known_bits_certain():
    sp, y = view(10, "900612", 0.5, 0, 0)
    known = h.known_bits(sp, 3, "pairs")
    y2 = h.inject(y, known)
    assert all((y2[j] > 0) == bool(v) and abs(y2[j]) == h.BIG for j, v in known.items())


def test_byte_search_finds_truth_and_counts_space():
    sp, y = view(10, "9006", 0.3, 1, 7)
    pr = h.Prior.digits(sp, 4)
    assert pr.size == 10_000
    res, n, inside, tied = h.byte_search(sp, y, pr, 3)
    assert n == 10_000 and res[0][1] == tuple(sp.codewords("9006")) and tied == 1 and inside <= n
    assert h.Prior.digits(sp, 5).size == 100_000
    assert h.Prior.printable(sp, 3).size == 95**3


def test_byte_search_regret_matches_regret_of():
    sp, y = view(10, "12", 0.5, 2, 4)
    res, *_ = h.byte_search(sp, y, h.Prior.digits(sp, 2), 4)
    for r, cw in res:
        assert r == pytest.approx(regret_of(y, bits_of(cw)))
