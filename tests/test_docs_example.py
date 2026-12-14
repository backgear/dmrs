"""Keep the main-page code executable against the installed package."""

from pathlib import Path
import re

import cv2
import zxingcpp


ROOT = Path(__file__).resolve().parents[1]
# Keep retired documentation examples as regression tests, outside the live docs.
SAVED_EXAMPLES = ROOT / "tests" / "fixtures" / "docs"


def test_readme_example(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    namespace = {}
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", page, flags=re.S)
    assert blocks, "README must include a runnable example"
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    expected_output = re.findall(r"```text\n(.*?)```", page, flags=re.S)
    assert len(expected_output) == 1
    assert capsys.readouterr().out == expected_output[0]
    assert namespace["reading"].text == "9006"
    assert namespace["reading"].unique


def test_main_page_example(monkeypatch):
    monkeypatch.chdir(ROOT)
    namespace = {}
    page = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", page, flags=re.S):
        exec(compile(block, "docs/index.md", "exec"), namespace)
    assert namespace["reading"].text == "9006"
    assert namespace["place"].weights().shape == (10, 10)
    assert len(namespace["reading"].matches) == 1  # one codeword within 10 nats of the best


def test_llr_page_numerical_example():
    namespace = {}
    page = (SAVED_EXAMPLES / "module-llr.md").read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", page, flags=re.S):
        exec(compile(block, str(SAVED_EXAMPLES / "module-llr.md"), "exec"), namespace)
    assert namespace["cost_nats"] == 1.0
    assert namespace["regret"] == 2.0


def test_soft_match_page_examples(monkeypatch):
    monkeypatch.chdir(ROOT)
    namespace = {}
    page = (SAVED_EXAMPLES / "soft-match.md").read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", page, flags=re.S):
        exec(compile(block, str(SAVED_EXAMPLES / "soft-match.md"), "exec"), namespace)
    assert 0.061 < namespace["llr"] < 0.063
    assert namespace["text"] == "9006"


def test_nats_figure_candidates_come_from_half_visible_evidence():
    import runpy

    import numpy as np

    tools = runpy.run_path(str(ROOT / "tools" / "make_nats_figures.py"))
    truth, weights, matches, examined = tools["example"]()
    assert (weights[1:9, 5:9] == 0).all()
    assert np.count_nonzero(weights[1:9, 1:9]) == 32
    assert len(matches) == 26 and not matches.capped
    assert examined > 0
    assert [tools["SP"].text_of(list(c.codeword[:3])) for c in matches[:4]] == [
        "9006", None, "747007", "{0638",
    ]
    for candidate in matches[:4]:
        symbol = tools["grid"](candidate.codeword)
        differences = np.count_nonzero((symbol != truth) & (weights != 0))
        assert candidate.regret / 2 == 3 * differences


def test_nats_minimal_observations_leave_more_ambiguity():
    import runpy

    import numpy as np

    tools = runpy.run_path(str(ROOT / "tools" / "make_nats_figures.py"))
    for count, weights, matches, examined in tools["minimal_examples"]():
        assert np.count_nonzero(weights) == count
        assert not matches.capped and examined > 0
        best = [c for c in matches if abs(c.regret - matches[0].regret) < 1e-8]
        texts = {tools["SP"].text_of(list(c.codeword[:3])) for c in best}
        assert matches[0].regret == 0
        if count == 24:
            assert len(matches) == 2325 and texts == {"9006"}
        else:
            assert count == 23
            assert len(matches) == 4096 and texts == {"9006", "{0638"}


def test_zxing_does_not_find_the_opening_photo():
    image = cv2.imread(str(ROOT / "docs" / "_static" / "label-f.png"))
    assert image is not None
    results = zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.DataMatrix,
                                    try_rotate=True, return_errors=True)
    assert not results


def test_boost_example_page():
    page = (SAVED_EXAMPLES / "boosts-example.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", page, flags=re.S)
    assert len(blocks) == 5
    namespace = {}
    for block in blocks:
        exec(compile(block, str(SAVED_EXAMPLES / "boosts-example.md"), "exec"), namespace)
    assert namespace["truth"] == tuple(namespace["sp"].codewords("900612"))


def test_ranking_pages_examples(monkeypatch):
    monkeypatch.chdir(ROOT)
    import numpy as np
    import dmrs
    from dmrs import spec
    from dmrs.symbol import symbol

    sp = spec(10)
    image = np.full((200, 330, 3), 235, np.uint8)  # a full-border 9006 centered at (164, 99), 10 px modules
    s = symbol("9006")
    for i in range(10):
        for j in range(10):
            if s[i, j]:
                image[99 + (i - 5) * 10:109 + (i - 5) * 10, 164 + (j - 5) * 10:174 + (j - 5) * 10] = 20
    namespace = {
        "dmrs": dmrs,
        "image": image,
        "sp": sp,
        "weights": np.where(sp.symbol("9006"), 2.5, -3.42),
        "actual_label_texts": ["9006", "1234", "5678"],
    }
    for name in ("decode.md", "verify.md", "boosts.md"):
        path = (SAVED_EXAMPLES if name == "verify.md" else ROOT / "docs") / name
        page = path.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", page, flags=re.S)
        assert blocks, f"expected an executable example in {name}"
        # Archived examples must not overwrite the live pages' variables.
        page_namespace = namespace.copy() if name == "verify.md" else namespace
        for block in blocks:
            exec(compile(block, str(path), "exec"), page_namespace)

    reading = namespace["reading"]
    assert reading.matches[0].codeword == tuple(sp.codewords("9006"))
    assert reading.examined > 0
    assert all(c.rank == c.regret for c in reading.matches)
