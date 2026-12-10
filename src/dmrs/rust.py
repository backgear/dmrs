"""The native (Rust) implementations, built by maturin as `dmrs._native`.

Importing this module raises ImportError when the extension is not built. The public modules then fall back to
`dmrs.reference`, which computes the same results in NumPy, more slowly. Pieces with no reference yet (the
decoder's margin search, `NativeMaps` scoring, the experimental filters) need this module.

Inputs are copied before the GIL is released; outputs are new arrays.
"""

from ._native import (  # noqa: F401
    NativeMaps,
    edge_phases,
    minmax_filter,
    regret_decode,
    regret_locate,
    separable_filter,
    step_border,
    step_evidence,
)
