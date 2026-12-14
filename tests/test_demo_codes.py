"""Keep the Bits or Bytes page true: its images match the generator and its central claims hold."""

from pathlib import Path
import re
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_demo_codes as demo  # noqa: E402

CASES = {case.name: case for case in demo.all_cases()}


def test_saved_images_match_the_generator():
    assert {p.stem for p in demo.OUT.glob("*.png")} == set(CASES)
    for name, case in CASES.items():
        saved = cv2.imread(str(demo.OUT / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(saved, demo.render(case)), name


@pytest.mark.parametrize("name, zxing, dmrs", [("dm-spread-03", False, "yes"), ("dm-packed-02", True, "no")])
def test_bytes_and_bits_fail_on_opposite_images(name, zxing, dmrs):
    case = CASES[name]
    assert (case.text in demo.read_zxing(case, demo.render(case))) == zxing
    assert demo.read_dmrs(case).split()[1] == dmrs


def test_packed_damage_is_nearer_other_codewords():
    assert demo.bit_distances(CASES["dm-packed-02"]) == (11, 16, 210)


def test_page_example(monkeypatch):
    monkeypatch.chdir(ROOT)
    for block in re.findall(r"```python\n(.*?)```", (ROOT / "docs" / "bits-or-bytes.md").read_text(), flags=re.S):
        exec(compile(block, "docs/bits-or-bytes.md", "exec"), {})
