# Soft Matching

A translucent cover can change the brightness and color of every square while
leaving the printed pattern visible. Judging each square against a paper-white
threshold can then throw away useful evidence or confidently choose the wrong
color. The new path looks for the repeated boundaries of the module grid, then
reads the dark-to-light transitions across those boundaries.

There are two jobs here. **Phase search places the grid. Boundary steps turn
the image at that grid into evidence.** They can be used together, but selecting
phase placement alone does not change how module evidence is read. The
[old local-white method](soft-matching-old.md) remains available as `Maps`.

## Find the rhythm of the grid

Every boundary lies on the same regularly spaced grid, even though the encoded
text changes which boundaries have visible ink transitions. Sum the vertical
edge strengths down the image and the horizontal strengths across it. These two
profiles retain the grid's repeated spacing without first deciding that each
pixel is black or white.

The phase estimator tests pitches near the caller's guess. At a matching pitch,
edge peaks repeatedly fall at the same point in a cycle. Their combined strength
helps choose the pitch; their **phase** tells us where the boundaries fall
within one module's spacing.

This gives a fractional alignment, not a complete placement. Moving the grid
by a whole module preserves its phase. The fixed border must still choose which
whole-module offset fits the code and which quarter turn is upright.

`locate(..., strategy="phase")` crops around the supplied center, estimates the
orientation, and straightens the image before this search. It scores nearby
whole-module offsets with the border, then refines position, pitch, and residual
angle. Full-border codes are checked in all four quarter turns. With
`left_bar=False`, quarter turns are not searched.

The caller must still supply the symbol size, approximate center, and module
pitch in pixels. Phase search is a local placement method, not a detector that
finds every code in a photograph. See [Locating Codes](searching.md) for the
interface and search bounds.

## Read changes across boundaries

Once the grid is placed, we can measure how brightness changes from one module
to its neighbor. A rise suggests dark-to-light print; a fall suggests
light-to-dark print. Measuring the change can preserve evidence where the
absolute brightness has shifted under tape or shadow.

![Split circles straddle module boundaries, with white facing the brighter side and size indicating transition confidence](_static/steps-arrows.svg)

The white half of each circle faces the brighter neighbor. Larger circles show
stronger evidence for a transition, with a bounded size range to keep the marks
legible.

For a simple cover that multiplies paper and ink brightness by the same amount,
taking the difference of their log brightness cancels that multiplier. Real
covers can also scatter light and add glare, so this is an approximation.
Boundary steps measure the color channels separately and combine the useful
transition direction; a channel that the cover mostly blocks need not dominate
the result.

A transition relates two squares. The known border anchors their colors, and
[belief propagation](https://en.wikipedia.org/wiki/Belief_propagation) carries those
relationships inward. The result is a
floating-point evidence value per module:

| Evidence | Meaning |
| ---: | --- |
| Positive | Black is favored |
| Negative | White is favored |
| Exactly zero | No evidence for either color |

A small nonzero value remains useful. A faint black preference can be
contradicted cheaply by a better-fitting code. A flat region under an opaque
cover should contribute no evidence: amplifying its noise would manufacture
print that the image never showed.

[Boundary Steps](steps.md) explains the transition model, cover-edge rejection,
and the `contrast` setting in more detail.

## Use phase placement and step evidence together

The two choices are explicit:

```python
import cv2
import dmrs

image = cv2.imread("tests/fixtures/images/blue-tape.png")
place = dmrs.locate(
    image, size=18, center=(92, 89), module_px=8.7,
    maps={"white_span": 9, "chroma_max": 28.0},
    strategy="phase",
)
weights = place.weights(evidence="steps", contrast=2.0)
reading = place.decode(evidence="steps", contrast=2.0, max_order=3)
assert weights.shape == (18, 18)
print(reading.unique, reading.text)
```

The current defaults are still `strategy="grid"` and `evidence="maps"`.
`strategy="phase"` changes placement; `evidence="steps"` changes the observations
passed to decoding. Placement still uses the prepared `Maps` evidence to score
the fixed border. Thus this path avoids brightness thresholding for its phase
estimate and can use transitions for decoding, while retaining the existing
border judge and separate rejection tests.

![Sampled Maps evidence beside inferred Steps evidence, with both border rings hatched](_static/steps-evidence.svg)

Both border rings are hatched to focus the comparison on the interior modules.
The border pattern is supplied to the Steps model; the hatching makes no claim
that every border module was observed. Interior Steps shades combine the measured
transitions with that border through belief propagation. Interior Maps shades
show sampled values.

On this fixture's 256 encoded interior modules, with decoding at order 3 and a
10-nat margin:

| Evidence | Agree | Unknown | Wrong | Truth first | Candidates |
| --- | ---: | ---: | ---: | --- | --- |
| Maps (tuned) | 158 | 98 | 0 | Yes | 1000 (capped) |
| Steps (contrast 2) | 220 | 35 | 1 | Yes | 1 |

The true text ranks first in both lists, but only Steps returns it uniquely.
This is one example, not a guarantee for other covers.
[Phase Soft Match](phase-soft-match.md) records the evidence-only tests and their
failure cases.

## Placement still matters

A phase estimate can align boundaries more closely than a coarse position grid,
but clutter, cover edges, and blur can supply the wrong periodic pattern.
Coherence measures edge alignment; it does not establish that a valid or readable
code is present. There is no automatic dense-grid fallback.

Boundary steps also need an accurate grid. With a misplaced boundary, samples
can drift into the same module and lose the transition, or pick up the cover's
edge instead. Opaque covers can leave noise that looks like a transition. The
`contrast` gate trades coverage for caution, and neighboring evidence values
remain correlated because they share boundaries.

Keep the border report, sampled weights, and decoded alternatives separate.
Phase chooses where to look; the evidence describes what remains visible;
[LLR Regret](llr-regret.md) compares complete valid codes. None of those stages
can recover certainty that the image does not supply.

## Further reading

Liying Lang and Xiaofang Zhang,
[“Identification of Traceability Barcode Based on Phase Correlation Algorithm”](https://doi.org/10.1007/978-1-4419-0213-9_22)
(2009), pp. 1721–1727.

This paper applies Fourier phase correlation to barcode identification, including
rotation and partial damage. Its image-registration approach is related to the
use of phase for alignment here. Our periodic-grid estimator and boundary-step
evidence are separate methods; this reference does not establish their accuracy
or calibrate their weights.

Judea Pearl, *Probabilistic Reasoning in Intelligent Systems: Networks of
Plausible Inference*, Morgan Kaufmann (1988), ISBN 978-1-55860-479-7.

S. L. Lauritzen and D. J. Spiegelhalter,
[“Local computations with probabilities on graphical structures and their application to expert systems”](https://doi.org/10.1111/j.2517-6161.1988.tb01721.x),
*Journal of the Royal Statistical Society, Series B*, 50(2), 157–224 (1988).

Christopher M. Bishop, *Pattern Recognition and Machine Learning*, Springer
(2006), ISBN 978-0-387-31073-2, p. 403.

Bishop cites Pearl and Lauritzen–Spiegelhalter for belief propagation, which is
exact on graphs without loops. Our module grid has loops, so `dmrs` runs the
approximate, loopy form (Bishop §8.4.7).
