"""Small paired workloads. Enable timing on z0, not on the workstation."""

import numpy as np
import pytest

from dmrs import spec
from dmrs.regret import decode, gb_of, llr_of
from dmrs.reference.regret import decode_np


@pytest.mark.benchmark
@pytest.mark.parametrize("backend", ["numpy", "rust"])
@pytest.mark.parametrize("top_k", [2, 5, 20, 200, 2000])
def test_regret_benchmark(benchmark, backend, top_k):
    sp = spec(10)
    view = np.where(sp.symbol("9006"), 2.5, -3.42)
    view[:5] = 0.0
    y, gb = llr_of(sp, view), gb_of(sp)
    benchmark.extra_info.update(size=10, order=2, top_k=top_k, top_cover=0.5)
    if backend == "numpy":
        result = benchmark(decode_np, y, gb, order=2, top_k=top_k)
    else:
        result, examined = benchmark(decode, sp, y, max_order=2, margin=None, limit=top_k)
        benchmark.extra_info["patterns_examined"] = examined
    assert result
    assert all(len(cw) == sp.nc for _, cw in result)
    benchmark.extra_info["truth_in_top_k"] = tuple(sp.codewords("9006")) in [cw for _, cw in result]
