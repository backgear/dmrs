# Soft Match

Estimate whether a module at a given point in an image is white or black, and
how strongly the image supports that call. A patch on the edge of ink, in shadow,
or behind a cover may not justify a hard answer. Soft Match returns a signed
weight instead: positive black, negative white, zero no contribution.

The current sampler assumes a **color photo of black ink on white paper**, with
reasonably consistent white balance across the code and surrounding label paper.
It does not account for colored stock, mixed local white balances, or a color
filter. White paper just outside the code provides extra evidence about the local
white level and expected paper color; see
{ref}`the assumptions and current limits <color-photo-assumptions>`.

A small nonzero weight is useful. `+0.05` gives a cheap hint toward black without
forcing the decoder to trust it: choosing white costs only 0.05 nats. Do not round
such evidence to zero merely because it is uncertain. Equally, do not invent a
sign when there is no usable evidence. The current rejection heuristics still
return zero for patches they cannot judge; their calibration is [work in
progress](occlusion-heuristics.md).

## Make one probabilistic call

`Maps.read(x, y, m)` samples patches centered at integer pixel coordinates, with
module pitch `m`. Each patch is compared with nearby paper white, not an absolute
black/white threshold. For example, in the [opening photo](../index.md):

```python
import cv2
import numpy as np
from dmrs.sampling import Maps

image = cv2.imread("docs/_static/label-f.png")  # BGR
maps = Maps(image, module_px=10.5)
llr = maps.read(np.array([198]), np.array([90]), m=10.71)[0]
# About +0.062: a weak black preference, not an erasure.
p_black = np.exp(-np.logaddexp(0.0, -llr))  # about 0.515
```

The represented probability is a model output, not a measured guarantee. See the
[LLR page](module-llr.md) for the sign convention and numerical disagreement costs.

## Inspect marginal grid squares

![Four closeups showing actual sampling patches, signed weights, and known print](../_static/soft-closeups.png)

*Each closeup shows three by three trial grid squares. Red lines are the current
grid; the orange box is the center patch averaged by the sampler. Coordinates
start at zero. “Known print” comes from 9006 for inspection only—it is not supplied
to the sampler. The photograph is not levelled or made to fit the grid.*

| Square (row, column) | Sampled LLR | Represented P(black) | Known print | What to notice |
| --- | ---: | ---: | --- | --- |
| (4, 8) | +0.062 | 0.515 | black | Almost tied; keep the small black hint |
| (6, 4) | +0.143 | 0.536 | black | The patch straddles an ink transition |
| (8, 2) | −0.469 | 0.385 | white | Weak white evidence beside dark foreground |
| (6, 2) | −1.635 | 0.163 | black | A wrong-sign sample: the imperfect grid and patch are not ground truth |

These examples are generated from current samples by
`python tools/make_soft_closeups.py`. The wrong-sign example matters: nonzero
weights are not automatically correct. Small wrong-sign weights are inexpensive
to contradict; large wrong ones can mislead the decoder. Do not turn the shortlist
winner into an acceptance decision without further evidence.

The {ref}`heuristics <sampler-heuristics>` page explains the image clues behind
these weights, their failure cases, and the separate constraints used downstream.

## Why there is a Maps object

A single call needs local white, color, contrast, and illumination information.
Trying hundreds of nearby grids would compute the same image information again
and again. `Maps` prepares it once and stores integral images. Sampling a patch
then takes four lookups per map rather than rescanning its pixels. This trades
per-image setup time and memory for cheap repeated calls.

`Maps` has **no Data Matrix size**. The same object can support 10×10, 12×12,
or other grids; their shape belongs to the sampler or border scorer. Preparation
uses a nominal module pitch for the local-white and contrast neighborhoods, while
`read(..., m)` chooses the patch size for each call. Substantially changing pitch
without rebuilding maps reuses those original neighborhoods as an approximation.

```python
from dmrs.sampling import soft_sampler

sample10 = soft_sampler(image, 10.5, size=10, maps=maps)
sample12 = soft_sampler(image, 10.5, size=12, maps=maps)
```

`soft_sampler` wraps the maps and gathers a whole grid at each trial position.
Soft Match does not itself discover a code anywhere in a photograph; the following
search needs an approximate center and pitch.

## Search from a starting location

Supply the symbol size, an approximate center in image pixels, and a module pitch.
`soft_sampler(image, module_px, size)` prepares the image once and returns
`sample(cx, cy, scale)`. The image must use OpenCV's BGR channel order. Each call
returns a square signed-evidence array: positive black, negative white, zero
neutral. [Occlusion heuristics](occlusion-heuristics.md) decide which image patches cannot
be judged; the [LLR page](module-llr.md) defines the weights.

```python
from dmrs.sampling import soft_sampler
from dmrs.border import border
from dmrs.search import search

sample = soft_sampler(image, module_px=10.5, size=10, maps=maps)
edge = border(10, left_bar=False)
found = search(
    sample, lambda weights, floor: (edge.score(weights), None),
    x=164, y=99, scale=1.0, module_px=10.5,
    reach=1.0, step=0.125, scales=(0.96, 0.98, 1.0, 1.02, 1.04),
)
weights = sample(*found.at)
```

This is the search used in the [opening example](../index.md). `left_bar=False` is
for first-print labels whose left border is too thin to trust. Otherwise keep
the full border: throwing away its evidence costs placement accuracy.

Offsets range from `-reach` to `+reach` modules, in increments of `step` modules.
The default reach is 0.5, step 0.125, and scale factors `(1, 0.98, 1.02)`: 243
hypotheses. Factors closest to 1 come first, then smaller position offsets; stable
ties follow the original enumeration. These are not a continuous optimizer's
convergence guarantees. The best sampled hypothesis may still be off-grid.

`Found` reports the winning `(x, y, scale)`, score, judge result, number tried, and
whether a deadline cut the search short. Pass an absolute `time.monotonic()`
deadline to limit it. At least one hypothesis is evaluated even if it has already
expired, and the deadline is checked **between** hypotheses, not within sampling
or a judge call. This is separate from the planned budgeted **decoder**.

## What the score means

The default example judge sums fixed-border evidence against chance. A matching
confident module adds up to `ln(2)` nats; a confidently contradictory module
subtracts evidence; zero adds nothing. Higher is better. This scores a **grid
hypothesis**, not a decoded text and not a calibrated probability of finding it.
Searching many positions also gives noise more chances to score well.

A caller can instead judge by a candidate-list reading or another score. The
judge receives the best score so far as `floor`; if it can cheaply prove that it
cannot beat the floor, it may return `(-inf, None)`. The current border judge
above ignores that opportunity. A score tie keeps the first hypothesis visited.
See [ranking](../verify.md) for prefilters and list scoring, and [boosts](boost-internals.md) for priors.

## Spend less work on border-only trials

A full 10×10 view samples 100 module patches per hypothesis, and the Python search
calls its sampler and judge for each hypothesis.

For a border-only prefilter, `BorderScan` gathers just the fixed border and scores
many hypotheses in one NumPy operation: 36 modules at 10×10, or 26 without the
left bar. `scores_affine(similarity(...))` also supports rotation and shear.
Its sampling patches stay axis-aligned at the nominal pitch; large rotations,
scale changes, and skew need real-photo validation. A native prototype now scores
affine border batches, as measured below; the full-grid search driver and its
deadline policy remain Python reference code. The main-page timing table measures
**decoding only**.

## Get the sampled probabilities and decoded modules

The search does not consume or destroy the winning samples. Sample the returned
position, gather its data LLRs, and decode:

```python
import numpy as np
from dmrs import spec
from dmrs.regret import llr_of, decode

sp = spec(10)
weights = sample(*found.at)
p_black = np.exp(-np.logaddexp(0.0, -weights))  # full sampled grid
code_llr = llr_of(sp, weights)                # data/parity bits, no border
ranked, examined = decode(sp, code_llr, max_order=2, margin=None, limit=5)
regret, codeword = ranked[0]
text = sp.text_of(list(codeword[:sp.nd]))
if text is not None:
    decoded_black = sp.symbol(text)          # hard grid: True means black
```

`p_black` expresses the image evidence. `decoded_black` expresses one selected
valid symbol. The decoder does not currently return module posterior
probabilities; do not display the hard result as though every recovered module
was observed with certainty. Keep the original weights and the alternative
codewords when inspecting failures.

## Rough preparation and search timings

There is no default rotation/shear search range yet. A useful concrete trial grid
is:

```text
offset x:   −0.5, −0.25, 0, +0.25, +0.5 modules       5 values
offset y:   −0.5, −0.25, 0, +0.25, +0.5 modules       5 values
scale:      0.98, 1.00, 1.02                          3 values
rotation:   −4, −2, 0, +2, +4 degrees                 5 values
x shear:    −0.05, 0, +0.05                           3 values
                                                        ----
                                     5 × 5 × 3 × 5 × 3 = 1,125 trials
```

Shear is dimensionless x displacement per unit y, not an angle. Keeping the
reference search's finer 0.125-module step gives 9×9 offsets instead and
**3,645 trials**. Neither sweep is a detection or recovery guarantee.

Measured on z0, Xeon E5-2650 v2 @ 2.60 GHz, Python 3.14.10, NumPy 2.5.5,
OpenCV 5.1.0, release Rust build. Both OpenCV and Rust use **one thread** here.
Numbers are milliseconds, median of five warmed calls on an otherwise idle
machine. The real label photo is placed on a 640×480 white canvas, then the whole
canvas is doubled for 1280×960. The pitch doubles too; preparation cost depends
on both image size and the pitch-dependent neighborhoods.

| Image | Pitch px | Shared Maps setup ms | Copy maps into Rust ms | Python 1,125 trials ms | Rust 1,125 trials ms | Python 3,645 trials ms | Rust 3,645 trials ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×480 | 10.5 | 26.112 | 1.885 | 8.990 | 4.716 | 32.417 | 14.751 |
| 1280×960 | 21 | 169.762 | 13.069 | 9.393 | 5.023 | 28.044 | 15.712 |

**Maps setup is shared**, using the same Python/OpenCV image pipeline for both
backends; there is no separate Rust implementation of that preparation. The
native prototype takes an owned copy of the three integral maps once, then reuses
it. Both trial paths construct the same affine hypotheses, sample only the 36
border modules, convert to signed weights, score, and select the best. Their
scores are checked against each other outside the timed region. Each native call
also copies its small affine input array and releases the GIL; no Python callback
runs per trial.

The copy is not hidden in the trial figures. For one 1,125-trial batch at VGA,
end-to-end setup plus scoring is roughly **35 ms Python versus 33 ms Rust**.
At 1280×960 it is roughly **179 ms versus 188 ms**: the one-time native copy costs
more than that first batch saves. Native scoring becomes useful when maps are
reused for more trials, sizes, or batches. It also supports a `threads` argument,
but parallel timings are not included in this table.

For comparison, sampling all 100 squares at every hypothesis costs more even
when the judge still uses only the border:

| Image | Python reference search: 243 offset/scale trials ms | Python batched full-grid sampling: 1,125 affine trials ms |
| --- | ---: | ---: |
| 640×480 | 71.965 | 22.857 |
| 1280×960 | 73.683 | 20.951 |

The 243-trial search calls the sampler and judge once per hypothesis; the affine
path batches array operations. Trial count alone therefore does not determine
runtime. There is no native full-grid affine sampler benchmark yet. None of these
times includes codeword decoding or validates the winning grid against text.

### Reuse the native prototype

```python
from dmrs.borderscan import similarity

native = maps.native()  # one owned snapshot; not tied to 10×10 or 12×12
matrices = similarity([163, 164, 165], 99, 10.5, [-2, 0, 2])
scores = native.scores_affine(matrices, size=10, left_bar=False, threads=1)
best_matrix = matrices[np.argmax(scores)]
```

The default sampling patch pitch is the maps' preparation pitch. Override it with
`module_px=` on `scores_affine` when needed; the local-white maps stay unchanged.
Patches remain axis-aligned at that pitch, just as in `BorderScan.scores_affine`,
not rotated or resized with each hypothesis. Rebuild the native snapshot if the
Python integral arrays are modified.

Reproduce with `python benchmarks/soft_match.py` on **z0**, not the workstation.
It checks score parity before timing both trial backends. These figures predate
the removal of one redundant dilation pass from `Maps`.

### Preparation experiments

[Profiling and filter experiments](preparation-experiments.md) found that NumPy
FFT convolution and the first Rust filter prototypes do not beat the full
OpenCV pipeline. Reusing a dilation gives an exact modest improvement, now adopted.
**Recommended for a bounded local search: prepare only the queried region with
its full filter halo.** This took about **4.2 ms at VGA and 26 ms at 1280×960**,
with identical weights and scores in the measured query region. That region-aware
preparation remains experimental until its API enforces valid query bounds.

```{toctree}
:maxdepth: 1

preparation-experiments
```
