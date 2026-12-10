# Working on dmrs

## Purpose and boundaries

Read partly covered or damaged Data Matrix labels without treating hidden modules
as known bits. The caller supplies a rough center, module pitch, and symbol size;
this is not a general barcode detector. Supported symbols are square,
single-region ECC200 sizes 10×10 through 26×26.

Keep placement, evidence, and decoding separate. A good border fit identifies a
possible grid, not a valid text. A unique decode is limited by the search bounds
and any result cap.

## Build and test

Python 3.11+, NumPy 2+, and a Rust toolchain are required. OpenCV is optional for
the package but required for image work and the full test suite.

The README's development setup is:

```sh
python -m pip install -e '.[test,image,docs]'
python -m pytest -m 'not benchmark'
cargo test --manifest-path rust/Cargo.toml
python -m sphinx -W -b html docs /tmp/dmrs-docs/html
```

This checkout also uses `uv`. To prepare its environment and rebuild the native
extension with release optimizations:

```sh
uv sync --extra test --extra image --extra docs
uv run --with maturin maturin develop --release
uv run pytest -q -m 'not benchmark'
```

Rebuild with maturin after changing Rust. `cargo build` alone does not install the
extension imported as `dmrs._native`. Use a release build for timing comparisons.

Run focused tests while iterating, then the full non-benchmark suite. Native
sampling and phase tests compare scores against the Python reference, not just
winning positions. CI also runs Rust tests and builds documentation with warnings
as errors. No repository-wide formatter or linter is configured; avoid unrelated
formatting changes.

## Code map

- `src/dmrs/generic.py`: symbol specifications, encoding, and reference decoding.
- `src/dmrs/evidence.py`: signed module evidence and scoring conventions.
- `src/dmrs/sampling.py`: OpenCV image preparation, integral maps, module sampling.
- `src/dmrs/border.py`, `borderscan.py`: fixed-border patterns and affine scoring.
- `src/dmrs/orient.py`: orientation estimation and image straightening.
- `src/dmrs/place.py`: public photo interface, `locate`, `Place`, border reports,
  and the bridge to decoding.
- `src/dmrs/search.py`: callback-based position and scale search.
- `src/dmrs/phase.py`: upright edge-phase estimation and reference placement.
- `src/dmrs/regret.py`, `hybrid.py`: decoding and candidate-search interfaces.
- `src/dmrs/steps.py`: boundary-step evidence (`Place.weights("steps")`) and the step border score
  (`border_scores`, `border_bar`) that `strategy="affine"` ranks by.
- `src/dmrs/affine.py`: affine grid search for codes seen at an angle; `reference/affine.py` is
  its NumPy twin, `NativeMaps.affine_places` the native one.
- `src/dmrs/rust.py`: re-exports the extension; importing it raises ImportError when
  it is not built. `src/dmrs/reference/`: NumPy versions of the kernels with the same
  signatures and results. Public modules try `dmrs.rust` and fall back to the
  reference; there are no `native=` switches. Comparison tests import both directly.
- `rust/src/`: PyO3 extension; `lib.rs` registers bindings, `regret.rs` implements
  decoding, `sampling.rs` implements native image-map scoring and phase placement,
  `phase.rs` implements periodic-edge estimation, and `filters.rs` provides filters.
- `tests/`: pytest tests, native/reference comparisons, fixtures, and oracles.
- `benchmarks/`: standalone experiments and timing workloads.
- `tools/`: figure-generation scripts.
- `docs/`: MyST/Sphinx documentation; `_static/` contains image assets.

## Invariants to preserve

- Image arrays use OpenCV BGR order. Grid coordinates are `(row, col)`; image
  centers are `(x, y)`. Module indices are centered with `index - size/2 + 0.5`.
- Evidence is positive for white, negative for black, and exactly zero for
  unknown or rejected patches. A covered module contributes no evidence.
- Keep Python and native sampling consistent: ties-to-even pixel rounding,
  clipped integral-image windows, rejection thresholds, and score calibration.
  In the affine `locate` paths, sampling windows use the nominal preparation
  pitch even when a candidate changes the grid pitch.
- Native map snapshots own their integral arrays. Copy borrowed inputs before
  releasing the GIL; detached work must not read mutable Python-owned arrays.
- Importing `dmrs` must not eagerly import OpenCV. Photo helpers are lazy exports
  in `src/dmrs/__init__.py`.
- Use the fixed border to choose placement, not the best decoded text among many
  positions. Searching many texts rewards accidental fits.
- Respect deadlines while still evaluating at least one candidate or batch.
  Image preparation itself is not interruptible.

## Phase search

`locate(..., strategy="grid")` remains the default. The opt-in `strategy="phase"`
shares cropping, orientation estimation, straightening, and sampling preparation,
then uses Rust for pitch/phase estimation and border-scored placement. It checks
all four quarter turns unless `left_bar=False`. `Place.weights()` returns the
symbol's own orientation.

The standalone `phases()` and callback-based `place_by_phase()` helpers assume an
upright image and do not resolve quarter turns. Edge coherence is not validity or
readability confidence. There is no automatic dense-grid fallback. Border margins
are relative to the hypotheses each search visited and are not directly
comparable across strategies.

## Benchmarking

Use paired inputs, fixed seeds, alternating execution order, and controlled
thread counts. Report image dimensions, symbol size, pixels/module, search bounds,
and whether timing includes image preparation or decoding. Keep placement hits,
visible-module accuracy, and decode success separate. Include failed placements
in runtime distributions, and do not call every geometric miss a false decode.

Relevant commands:

```sh
uv run python benchmarks/phase_locate.py --views 30 --real
uv run python benchmarks/phase_occlusion.py --views 12 --output /tmp/phase-occlusion.jsonl
uv run python benchmarks/phase_border.py --out /tmp/phase-border.png
```

`docs/phase-benchmark.md` records phase/grid measurements and the marginal-border
investigation. Raw output in `/tmp` is temporary; save useful findings in tracked
documentation rather than relying on temporary files. Run timing workloads on an
idle machine, not alongside tests or other benchmarks.

## Repository hygiene and writing

Preserve existing uncommitted work. Generated binaries, build trees, logs,
documentation backups, and local experiments are not authoritative source. Do not
sweep `archive/`, `old-docs-*`, `.venv/`, or `rust/target/` into unrelated changes.

Write technical prose problem-first: state what the code does, expose its
invariant, explain the failure before the fix, and name the remaining cost or
tradeoff. Use plain verbs and distinguish measured results from guarantees.
Keep Git commit subjects at most 88 characters and hard-wrap body prose at 88
characters.
