# Boundary Steps

Blue painter's tape over a code is the case `Maps` handles worst. The tape is
translucent: the modules under it are still visible, but dimmed, tinted blue, and
washed out by light scattered into the ink. `Maps` judges each module against a
local white, and under the tape there is no white to judge against; the blue also
trips its color rejection. It sets those modules aside, and with a third of the
code gone, the decoder cannot single out one text.

Boundary steps read the same modules from a different measurement: not "how bright
is this square?" but "does the brightness go up or down as you cross into the next
one?"

![Split black/white circles show transitions across module boundaries; larger circles indicate stronger evidence](_static/steps-arrows.svg)

Each circle straddles a boundary, with its white half facing the brighter neighbor
and its black half facing the darker one. Larger circles indicate stronger evidence
for that transition over the best alternative; their sizes are bounded for
legibility, not calibrated probabilities. A boundary nearer "same color" has no
mark. The transitions under the tape are as plain as those beside it.

## Why the step survives the cover

Suppose a module of paper reflects brightness *p* and a module of ink *i*. Under the
tape both are multiplied by the tape's transmission *t*, and in log brightness the
step from ink to paper is

    log(t·p) − log(t·i) = log p − log i

The tint cancels. The step is smaller in practice, because scattered light adds a
haze that a pure multiplication does not model, but its sign survives. A shadow
cancels the same way.

Color matters as well. Blue tape passes blue and green light and absorbs red, so the
transitions under it show in two channels and the red channel holds only noise. A
gray conversion averages the noise in. Steps instead measure each channel and
project the three steps onto the color direction along which nearby boundaries
vary most: under blue tape, that is mostly blue and green; on clear paper, all three
channels equally.

## From steps to modules

A step relates two neighbors; it does not say which color either one is. The fixed
border does. Its modules are known, so the step from a border module fixes its
neighbor, which fixes the next, and so on inward. `dmrs` does this by loopy belief
propagation over the module grid: each boundary contributes a likelihood for the
four color pairs of its two modules, and the border contributes strong priors. The
result is a log-odds value per module with the same sign convention as
[soft matching](soft-matching.md): positive black, negative white, zero unknown.

Each step is scaled by the **contrast** of nearby boundaries, measured separately on
each side of the cover's edge: the step size that counts as a full transition under
the tape is a fraction of the one on clear paper. A small step under the tape is
then as convincing as a large one beside it.

## What counts as unknown

Two things must not become evidence:

- **The cover's edge.** A module the tape's edge cuts is part paper, part tape. Its
  steps measure the tape's edge, not the print. Modules the cover cuts (between 10%
  and 90% covered) are occluded: they and their boundaries say nothing. A boundary
  between a covered and an uncovered module says nothing either, since the tint
  differs on its two sides. These are the hatched modules in the figure.
- **A cover with nothing under it.** An opaque cover has no transitions, only noise,
  and scaling noise by its own size would turn it into confident evidence. Steps in
  a neighborhood count only where its transitions stand `contrast` noise widths above
  its flat boundaries (default 2). Under an opaque cover they do not, and the modules
  stay at zero.

## Using it

Steps are an evidence option on a located place:

```python
import cv2
import dmrs

image = cv2.imread("tests/fixtures/images/blue-tape.png")
place = dmrs.locate(image, 18, (92, 89), 8.7, maps={"white_span": 9, "chroma_max": 28.0},
                    strategy="phase")
reading = place.decode(evidence="steps", max_order=3)
print(reading.unique, reading.text)  # True SNxpTjRh74_001_v
```

On this code, `Maps` leaves 98 of 256 data modules unknown and more than 1,000
codewords within 10 nats; steps leave 35 unknown and one codeword.

![Maps samples beside Steps beliefs, with both border rings hatched](_static/steps-evidence.svg)

Both border rings are hatched to focus the comparison on interior evidence.
The known border pattern is supplied to Steps; hatching does not represent
measured border contrast. Interior Steps shades are inferred from the retained
transitions and that border, while interior Maps shades show sampled values.

`contrast` trades coverage for safety. A lower value reads fainter transitions under
darker covers, and also accepts more noise under covers that hide everything; a
higher value sets more aside.

## What it costs

- **An accurate grid.** A step is sampled 0.3 module either side of the boundary.
  As the grid moves off, one sample drifts into the inside of a module and the step
  shrinks toward noise. On the synthetic codes of
  [Phase Soft Match](phase-soft-match.md#placement-error), steps at contrast 2 read
  all 160 codes uniquely 0.15 module off, 156 a quarter module off (2 unique wrong
  texts, both under an opaque cover), and 121 at 0.35 module. The hand-placed grid
  for this code was a quarter module off in places; use `strategy="phase"`, which
  fits the module boundaries directly.
- **Correlated evidence.** Neighboring modules share boundaries, so their values are
  not independent, but the decoder treats them as if they were. Margins from step
  evidence are optimistic.
- **Time.** On z0, the Rust path takes 12.7 ms for this 18×18 code and the Python
  reference 50.0 ms (median of 30 calls), against a few ms for `Maps`. About 5.8 ms of
  that is image preparation with OpenCV, which both paths share.
- **Steps cannot see a module whose neighbors all match it.** Such a module is
  pinned only through longer chains of boundaries, so its value is weaker than the
  transition marks around it suggest. The decoder supplies the rest.
