---
orphan: true
---

# Soft Matching — the Old Way

This is a backup of the local-white sampling page, preserved before the
phase-based rewrite. See [Soft Matching](soft-matching.md) for the new approach.
The `Maps` method described here remains available in the implementation.

A blurred square need not be forced to black or white. The sampler returns how
strongly a patch favors either color, and returns zero when it cannot judge the
print. This lets the decoder contradict weak evidence cheaply without pretending
that a cover reveals the modules beneath it.

Each module's evidence is a floating-point value, with the same sign convention
throughout `dmrs`:

| Evidence | Meaning |
| ---: | --- |
| Positive | White is favored |
| Negative | Black is favored |
| Exactly zero | No evidence for either color |

A small nonzero value is useful. A weight of −0.05 is a weak black hint; the
evidence is uncertain, but it is not absent. Choosing white loses only 0.05 nats. A wrong-sign weight remains possible;
soft matching is a model of the image, not ground truth.

## Compare with nearby paper

The current sampler expects black ink on light paper in an OpenCV **BGR** image.
Absolute brightness is not enough: ink in a bright patch may be lighter than
paper in shadow. `Maps` estimates local white, smooths the image, and measures a
small patch relative to that local white.

It also checks color, local contrast, and changes in illumination. Patches that
look covered or otherwise unjudgeable contribute zero. These are heuristics:
a bright colored cover is often rejected, while a paper-colored cover can look
like valid white print. A dark cover can be mistaken for ink or shadow.

```python
import cv2
import numpy as np
from dmrs.sampling import Maps

image = cv2.imread("docs/_static/label-f.png")
maps = Maps(image, module_px=10.5)
llr = maps.read(np.array([198]), np.array([90]), m=10.71)[0]
assert -0.063 < llr < -0.061
```

That patch barely favors black. Its value is not a measured error probability;
the conversion from contrast to evidence still needs calibration on more photos.

## Why white and black have different strengths

Stray specks, dirt, and extra ink tend to be dark. They can make white paper
look black without telling us anything about the intended module. A dark patch
therefore deserves a little less trust than an equally clear white patch.
Black print can also be lost through fading or glare; the model allows that,
but gives the two kinds of mistake different weights.

The current conversion assumes an **8% probability of observing black where
white was printed** and a **3% probability of observing white where black was
printed**. These are dimensionless probabilities, not nats. Taking log-likelihood
ratios gives endpoints of about **+3.42 nats for white** and **−2.50 nats for black**. Thus contradicting
the strongest black observation costs less than contradicting the strongest
white observation. An ambiguous input halfway between black and white still
maps to zero.

These are heuristic defaults, not measured error rates. Your images may differ,
but we haven't needed to revisit them yet.

## Prepare once, sample many grids

Trying hundreds of nearby grids should not repeat all the image processing.
`Maps` stores integral images for normalized brightness and rejection masks.
A patch average then takes four lookups per map. The cost is preparation time
and memory before the first candidate can be scored.

`Maps` has a nominal module pitch (`m`, in pixels) but no symbol size. Reuse it for different
layouts on the same image:

```python
from dmrs.sampling import soft_sampler

sample10 = soft_sampler(image, 10.5, size=10, maps=maps)
sample12 = soft_sampler(image, 10.5, size=12, maps=maps)
weights = sample10(164, 99, 1.0)
assert weights.shape == (10, 10)
```

To judge a module, the sampler averages pixels near its estimated center and
avoids the edges. A slightly misaligned grid can put neighboring black and white
modules in the same average, making both look gray. Sampling nearer the center
leaves some room for that error; the [real-world examples below](#inspect-the-evidence-not-just-the-signs)
show how placement affects the evidence. This choice of sampling area
[hasn't been evaluated separately](future-work.md#evaluate-the-sampling-area).

The initial module pitch also sets how far `Maps` looks for nearby paper white
and contrast. Changing `m` later changes the size of the square being averaged,
but those prepared white and contrast estimates stay the same until maps are
rebuilt.

During `locate`, trial grids move the module centers and change their spacing,
while the size of the pixel square being averaged stays fixed, based on the
initial pitch. The prepared maps still describe image pixels; they haven't been
split into a module grid. Each trial can therefore shift the sample centers to
align with the image at pixel resolution.

## Inspect the evidence, not just the signs

![Marginal sampled modules from the opening photograph](_static/soft-closeups.png)

These closeups show faint ink, transitions, and foreground that can mislead the
sampler, especially when the grid is misaligned—a more common problem in oblique
or obstructed views.
The [phase benchmark investigation](phase-benchmark.md) follows one top-border
dot whose evidence changes from −0.070 to +0.040 after a small placement shift.
Calling it "wrong" counts the sign correctly but hides how marginal it was.

For display, invert the represented log-odds:

```python
p_black = np.exp(-np.logaddexp(0.0, weights))
assert np.isfinite(p_black).all()
```

This is the probability represented by the sampled weights under the model,
not a new module posterior inferred from error correction. Keep sampled evidence
separate from a hard decoded symbol. [Locating Codes](searching.md) uses the
fixed border to choose the grid; [LLR Regret](llr-regret.md) uses its evidence to
compare complete valid answers.

## Further reading

G. David Forney, Jr., [“Generalized minimum distance decoding”](https://doi.org/10.1109/TIT.1966.1053873),
*IEEE Transactions on Information Theory*, 12(2), 125–131 (1966).

This short foundational paper shows how to use confidence in received symbols
rather than giving every hard black/white decision equal trust. It develops a
weighted distance and a decoding method that uses reliability information.
It provides the coding-theory motivation for keeping soft evidence; our local
white estimates, cover rejection, and pixel sampling are separate image heuristics.
