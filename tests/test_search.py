import time

import numpy as np
import pytest

from dmrs.search import search


def test_search_finds_offset_and_scale_and_passes_floor():
    floors = []

    def judge(view, floor):
        floors.append(floor)
        return -float(np.square(view - [1, -1, 1.02]).sum()), tuple(view)

    found = search(lambda *at: np.array(at), judge, 0, 0, 1, 8,
                   reach=0.125, step=0.125)
    assert found.at == (1, -1, 1.02)
    assert found.result == found.at
    assert found.score == 0
    assert found.tried == 27
    assert not found.timed_out
    assert floors[0] == -np.inf
    assert floors == sorted(floors)


def test_expired_deadline_still_evaluates_first_hypothesis():
    found = search(lambda *at: np.array(at), lambda view, floor: (1, view),
                   0, 0, 1, 8, deadline=time.monotonic() - 1)
    assert found.tried == 1
    assert found.timed_out


def test_ties_keep_first_hypothesis():
    found = search(lambda *at: at, lambda view, floor: (0, view), 0, 0, 1, 8)
    assert found.at == (0, 0, 1)


@pytest.mark.parametrize("kwargs", [{"step": 0}, {"reach": -1}, {"scales": ()}])
def test_empty_or_invalid_search_is_rejected(kwargs):
    with pytest.raises(ValueError):
        search(lambda *at: at, lambda v, f: (0, v), 0, 0, 1, 8, **kwargs)
