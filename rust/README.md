# Decode on a worker with a bounded search

A damaged symbol can admit many codewords. The mobile API returns ranked
alternatives and a reason for stopping, rather than letting one symbol occupy a
camera worker indefinitely. It reuses the existing regret search without requiring
Python, NumPy, OpenCV, or an Android runtime for host tests.

The default feature remains `python`; existing maturin builds and Python APIs are
unchanged. `mobile` exposes a portable Rust API and JSON-serializable results.
`jni` includes `mobile` and a checked JNI adapter for Code Finder. Android callers
must disable default features so the library does not link against Python.

## Build and check

From the repository root:

```sh
cargo test --manifest-path rust/Cargo.toml
cargo test --manifest-path rust/Cargo.toml --no-default-features --features jni
cargo test --manifest-path rust/Cargo.toml --all-features
uv run --with maturin maturin develop --release
uv run pytest -q -m 'not benchmark'
```

To build for ARM64 Android, install cargo-ndk and the Android Rust target. Run
cargo-ndk from the directory containing Cargo.toml:

```sh
rustup target add aarch64-linux-android
cd rust
export ANDROID_NDK_HOME="$HOME/Android/Sdk/ndk/27.2.12479018"
cargo ndk -t arm64-v8a --platform 26 -o /tmp/dmrs-jni \
  build --release --locked --no-default-features --features jni
```

The output is `/tmp/dmrs-jni/arm64-v8a/lib_native.so`. Code Finder builds/stages this
library through Gradle; do not check the binary into either repository. The JNI
adapter copies Java arrays, validates dimensions/limits, and catches Rust panics
before returning across the ABI. Invalid inputs throw IllegalArgumentException;
a native panic becomes IllegalStateException. No borrowed Java buffer survives
the call.

## Portable interface

The library retains the name `_native` for Python compatibility and also builds
an rlib. With the `mobile` feature:

```rust,ignore
use _native::mobile::{decode_evidence, decode_image, Budget};

// Grid includes the fixed border; positive is black, zero is unknown.
let result = decode_evidence(10, &signed_grid, Budget::default())?;

// Packed grayscale, full unrotated source-buffer coordinates. Four corners run
// around the outer code boundary without a quiet zone, in either winding.
let result = decode_image(&luma, width, height, corners, Budget::default())?;
```

The caller owns the input and executes the call on its own worker. The mobile
search is serial; it does not build a Rayon thread pool. The input generator is
constructed internally from trusted ECC200 specifications, not accepted unchecked
from JNI.

Default budget:

- 20 milliseconds for native preparation and search.
- 10,000 examined patterns, at most six basis flips.
- 32 retained raw codeword candidates.
- A 6-nat window, equivalent to 12 raw-regret units.

Accepted settings are 1–250 ms, 1–100,000 patterns, 1–64 retained candidates,
order 0–6, and margin 0–50 nats. Finite signed evidence is required; magnitude is
limited to 1,000. Images must have exactly width×height packed bytes and dimensions
at most 4096×4096. Malformed, concave, nonfinite, or degenerate quads are rejected.

### What the limits guarantee

The pattern limit bounds enumeration and heap growth. The deadline is
cooperative: image preparation polls between size hypotheses, and search scores
at least the initial word, checks after it, then every 32 patterns. Spec
initialization, basis elimination, one image hypothesis, and an initial evaluation
are bounded by the supported sizes but not interruptible mid-operation. OS
scheduling can overrun the requested slice. JNI copying and JSON marshalling are
outside the Rust elapsed timer. A camera caller needs a second wall-time budget
across all codes; Code Finder initially allocates 60 ms per detector pass.

`stop_reason` is `complete`, `deadline`, `work_limit`, or `not_started`. Completion
is relative to the order/window/top-k request, never a proof over all codewords.
`candidate_cap` separately records observed list truncation or a top-k stopping
bound that leaves the wider window unproved. Its bounded-mobile meaning is
conservative: more candidates *may* remain. The Python API retains its existing
capped behavior. One returned candidate after a deadline/cap is not unique.

Results also include the grid size/quarter turn, raw codewords and payload bytes,
raw regret, rank, weighted mismatch, examined count, native microseconds, explicit
`data_matrix` symbology, and protocol version 1. Rank is a sorting key, not a
probability. With no mobile boosts it equals raw regret.

### Placement and interpretation limits

Supported symbols are square single-region ECC200 sizes 10×10 through 26×26.
Rectangular/multi-region symbols and QR decoding are not implemented.

The mobile sampler selects size and quarter turn by fixed-border agreement,
contrast, and residual, never by best decoded text. It samples central module
patches through a projective quad transform. This is separate mobile glue, not
Python's general photo-placement API or a claim of calibrated NativeMaps evidence
parity. Finder damage, blur, lighting gradients, and inaccurate corners still need
real-photo evaluation. Neutral/outside samples contribute zero evidence.

Payload parsing matches Python's ASCII-mode reader, including canonical pad
checking and digit pairs. Other modes retain codewords with `payload: null`;
Base256, C40/Text/X12/EDIFACT, ECI, and GS1 semantics are not implemented here.
Raw bytes preserve leading zeros and control characters.

`within_evidence_gate` applies to the observation as a whole: at least K+8 weights
of magnitude one and at most 18% weighted mismatch for its best codeword. It is a
heuristic against unconstrained guesses, not a validity probability. Once it
passes, all interpretable ranked alternatives are eligible, not only the best.
Callers must preserve the remaining alternatives even if they display one text.

## Fixtures and replay

`tests/fixtures/mobile.json` records Python placement, every generator row as
codewords, and clean evidence for all nine sizes. Regenerate it with:

```sh
uv run python tools/mobile_fixtures.py
```

The tool can also write small procedural Android symbol fixtures through its
explicit `--android-fixtures /path/to/dmrs-fixtures.json` option. These are generated
symbols, not private camera images.

The tests compare all placements/generators, recover erased/wrong modules, keep a
lower-ranked payload, distinguish caps from deadlines, stop exactly at a work
limit, validate payload padding/raw bytes, and reject bad requests. Image tests
cover all sizes, rotations, windings, blanks, and projective corner mapping. The
existing Python tests still exercise the unchanged extension API.

Replay a Code Finder debug detection dump locally:

```sh
cargo run --manifest-path rust/Cargo.toml --release \
  --no-default-features --features mobile --example decode_quad -- \
  /path/to/frame/detection.json 20
```

One JSON record is printed per supplied quad. The helper reads original luma and
corners, so old dumps without decoded candidates work. Treat images and decoded
payloads as private unless their owner authorizes sharing. Measure release builds;
fixture correctness is not a sustained performance or false-positive guarantee.
