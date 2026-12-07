"""The generic (12x12 to 26x26) reader: the symbols, scoring candidates, and reading with no list."""

import numpy as np
import pytest

from dmrs import generic
from dmrs.evidence import from_probability
from dmrs.symbol import codewords, symbol

SIZES = sorted(generic.SIZES)
FOUR = [f"{n:04d}" for n in range(10000)]


def view(sp, text, top=0.0, left=0.0):
    v = from_probability(sp.symbol(text).astype(float))
    v[: round(top * sp.size)] = 0.0
    v[:, : round(left * sp.size)] = 0.0
    return v


def test_the_10x10_is_the_special_one_exactly():
    sp = generic.spec(10)
    for t in ["9006", "D0042", "12345", "7", "ab"]:
        assert sp.codewords(t) == codewords(t)
        assert (sp.symbol(t) == symbol(t)).all()


@pytest.mark.parametrize("size", SIZES)
def test_symbols_match_zxing(size):
    zxingcpp = pytest.importorskip("zxingcpp")
    sp = generic.spec(size)
    for t in ["9006", "D0042", "123456", "ab", "A-1"]:
        img = np.pad(np.where(sp.symbol(t), 0, 255).astype(np.uint8), 3, constant_values=255).repeat(6, 0).repeat(6, 1)
        got = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.DataMatrix)
        assert got and got[0].text == t, (size, t)


def test_the_codewords_fill_the_region_with_residual_modules_where_the_standard_has_them():
    for size in SIZES:
        sp = generic.spec(size)
        assert sp.nc * 8 + len(sp.residual) == (size - 2) ** 2
    assert [len(generic.spec(s).residual) for s in (10, 12, 14, 16)] == [0, 4, 0, 4]


def test_the_margin_grows_with_the_codewords():
    assert generic.margin_for(generic.spec(10)) == pytest.approx(14.0)
    assert generic.margin_for(generic.spec(10), soft=True) == pytest.approx(9.0)
    assert generic.margin_for(generic.spec(26)) == pytest.approx(42.0)
    margins = [generic.margin_for(generic.spec(s)) for s in SIZES]
    assert margins == sorted(margins)


@pytest.mark.parametrize("size,top", [(12, 0.3), (16, 0.5), (20, 0.6), (26, 0.7)])
def test_candidates_read_what_a_cover_hides(size, top):
    sp = generic.spec(size)
    cands = generic.Candidates(sp, FOUR)
    r = generic.reconstruct(sp, view(sp, "4711", top=top), cands)
    assert r.text == "4711" and r.margin >= generic.margin_for(sp)


def test_a_text_not_in_the_list_is_unread_not_wrong():
    for size in (12, 16, 26):
        sp = generic.spec(size)
        cands = generic.Candidates(sp, [t for t in FOUR if t != "4711"])
        for top in (0.0, 0.4, 0.7):
            assert generic.reconstruct(sp, view(sp, "4711", top=top), cands).text is None


def test_too_little_seen_is_unread():
    sp = generic.spec(16)
    cands = generic.Candidates(sp, FOUR)
    assert generic.reconstruct(sp, view(sp, "4711", top=0.95), cands).text is None


def test_candidates_for_another_size_are_refused():
    cands = generic.Candidates(generic.spec(12), FOUR)
    with pytest.raises(ValueError):
        generic.reconstruct(generic.spec(16), view(generic.spec(16), "4711"), cands)


@pytest.mark.parametrize("size", SIZES)
def test_seen_modules_read_any_text_with_no_list(size):
    sp = generic.spec(size)
    for text in ["AB", "a?z", "9006", "Q"]:
        r = generic.read_seen(sp, view(sp, text))
        assert r.text == text and r.equations == 8 * sp.nc


@pytest.mark.parametrize("size,top", [(10, 0.3), (12, 0.4), (20, 0.35), (26, 0.3)])
def test_seen_modules_still_read_under_a_cover(size, top):
    sp = generic.spec(size)
    assert generic.read_seen(sp, view(sp, "x9", top=top)).text == "x9"
    assert generic.read_seen(sp, view(sp, "x9", top=0.9)).text is None


def test_partly_seen_codewords_count_so_it_reaches_further_than_whole_codewords():
    # 12x12, cover from the top: whole-codeword solving needs 5 + 2 intact codewords of 12.
    sp = generic.spec(12)
    v = view(sp, "AB", top=0.4)
    assert (sp.seen(v) == 8).sum() < sp.nd + 2
    assert generic.read_seen(sp, v).text == "AB"


def test_reading_needs_spare_equations_to_check_the_answer():
    sp = generic.spec(12)
    v = view(sp, "AB")
    # Leave exactly the data modules: 8 * nd equations, none to spare.
    keep = np.zeros_like(v, dtype=bool)
    for k in range(sp.nd):
        keep[sp.cells[k, :, 0], sp.cells[k, :, 1]] = True
    v[~keep] = 0.0
    assert generic.read_seen(sp, v).text is None
    assert generic.read_seen(sp, v, min_spare=0).text == "AB"


def test_a_flipped_module_among_the_seen_refuses_the_reading():
    sp = generic.spec(16)
    v = view(sp, "4711")
    r, c = sp.cells[sp.nd + 2, 3]  # a parity module
    v[r, c] *= -1
    got = generic.read_seen(sp, v)
    assert got.text is None and "contradict" in got.why


def test_an_unknown_size_is_an_error():
    with pytest.raises(ValueError):
        generic.spec(11)
