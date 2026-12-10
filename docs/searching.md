# Locating Codes

A barcode reader normally has to find a symbol before it can read it. ZXing-cpp
is a good first choice for ordinary, unobscured Data Matrix codes; if it finds
and reads your codes reliably, you may not need `dmrs`. OpenCV's built-in barcode
detector does not provide a Data Matrix reader.

The difficult cases here are codes behind bags, shadows, and damaged print.
ZXing-cpp finds no Data Matrix symbol in the [opening photograph](_static/label-f.png),
even with error results enabled. That is a measured example, not a claim that
ZXing only works on ideal images.

`dmrs` sidesteps part of the detection problem: **both of its placement strategies
require a guess**. Supply the symbol size, a rough center `(x, y)`, and the module
pitch in pixels. Neither path scans an arbitrary photograph for every possible
code. Both return a `Place` whose border can be inspected before decoding.

## Supply a rough grid

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/label-f.png")
place = dmrs.locate(
    image, size=10, center=(164, 99), module_px=10.5,
    left_bar=False,
)
assert place.border.worth_decoding
```

The size is the number of modules on each side, not the width in pixels. The
pitch is the width of **one module**. The estimates should be within roughly a
module and ten percent; those are useful starting scales, not recovery guarantees.
The image must use OpenCV BGR channel order.

The opening code has an unusually thin left bar, so the example omits it.
Normally keep `left_bar=True`: losing the solid border loses useful evidence.
With `left_bar=False`, neither strategy searches quarter turns, so the caller's
code orientation must already agree with the upright border convention after
straightening.

## Two ways to place the grid

Both strategies crop around the estimate, estimate orientation, straighten the
crop, and prepare the same [sampling maps](soft-matching-old.md). The fixed border
chooses placement—not whichever decoded text happens to win at many positions.

| Strategy | How it searches | Remaining cost or risk |
| --- | --- | --- |
| `"grid"` (default) | Scores a dense set of nearby centers, pitches, and residual angles | More work, but visits many fractional alignments |
| `"phase"` | Estimates pitch and fractional alignment from periodic edges, then scores whole-module offsets and refines locally | Less work, but a wrong edge alignment can send refinement to the wrong grid |

Choose the native phase path explicitly:

```python
phase_place = dmrs.locate(
    image, size=10, center=(164, 99), module_px=10.5,
    left_bar=False, strategy="phase",
)
assert phase_place.border.worth_decoding
```

For full-border codes, both paths check all four quarter turns.
`place.turn` records the selected quarter turn, and `place.weights()` returns
modules in the symbol's own orientation. Neither path currently fits general
perspective distortion. There is no automatic dense-grid fallback when phase
placement fails.

The default grid visits center shifts up to ±1.5 modules in 0.125-module steps,
five pitches from 0.92 to 1.08 times the estimate, and three residual angles.
Phase placement searches 25 whole-module offsets, then 25 nearby positions at
three pitches and three residual angles. Rust performs its phase estimation and
border-scored placement without per-candidate Python callbacks.

## Read the border report

`place.border` reports:

- `score`: evidence for the fixed border against chance, in nats.
- `agree`, `gray`, `wrong`: border samples that match the expected color, carry
  no evidence, or contradict it.
- `margin`: the best score minus the best visited center at least one nominal
  module away.

`worth_decoding` means only `score > 0`. It is a suggested bar for spending more
work, not proof that a Data Matrix or a readable text is present. Agreement
counts also discard confidence: a +0.04 sample is only marginally wrong for a
black cell. The [border investigation](phase-benchmark.md) shows that case in the
opening photo.

Margins depend on which hypotheses were visited. Do not compare the two
strategies' margins as if they were calibrated confidence scores. Edge coherence
in the phase estimator is likewise a periodicity measurement, not readability
confidence.

## Sample once, decode separately

```python
weights = place.weights()
assert weights.shape == (10, 10)
reading = place.decode()
```

`weights` contains positive white evidence, negative black evidence, and exact
zeros for unknown patches. The returned hard codeword does not replace these
observations. [Decoding](decode.md) inspects the possible answers;
[Verifying](verify.md) checks an expected text.

The `maps=` argument accepts preparation options such as `sat_max`, `white_span`,
and `chroma_max` for changing color and local-white judgments. These tune evidence,
not the decoded text. Defaults and heuristics still need testing on more photos.

## Bound placement time

Pass an absolute `time.monotonic()` timestamp as `deadline`. Searches evaluate
at least one candidate or batch even when it has expired. The default path
checks between batches; phase placement checks between candidates after its
phase estimate. Cropping, image preparation, and phase estimation cannot be
interrupted by this deadline. It does not impose a deadline on later decoding.

See [Benchmarks](benchmarks.md) for measured costs rather than treating a deadline
as a hard wall-clock guarantee.

## Lower-level upright helpers

`dmrs.phase.phases(image, cx, cy, module_px)` returns
`(pitch, x_boundary, y_boundary, coherence)`. Boundaries are image coordinates
modulo a module. The pitch/phase scan runs in Rust (`dmrs.rust`) when the extension
is built and in NumPy (`dmrs.reference`) otherwise. A blank patch has zero coherence.

`dmrs.phase.place_by_phase(image, sample, judge, start, module_px, size=10)`
returns `(Found, coherence)` using the callbacks of `dmrs.search.search`.
`start` is `(cx, cy, scale)`, and `judge` returns `(score, result)`. Use a
fixed-border judge, not the best decoded text across trial positions.

These standalone helpers require an upright image and do **not** resolve quarter
turns. Use `locate(strategy="phase")` for the straightening and quarter-turn path.
