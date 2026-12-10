"""NumPy reference implementations of the native kernels.

Each function here has the same signature and returns the same values as its counterpart in `dmrs.rust`, to
float tolerance. The public modules use the Rust version when the extension imports and these otherwise; the
native tests compare the two directly. Readable first, fast second.

- `phase.edge_phases`: pitch and boundary phase from edge projections.
- `steps.step_evidence`: per-boundary steps, contrast gate, and belief propagation.
- `regret.decode_np`: exhaustive ordered-statistics decoding (a different contract from `dmrs.regret.decode`:
  a fixed top-k, no margin).
"""
