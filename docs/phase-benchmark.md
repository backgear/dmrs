# Phase placement benchmark

Native phase placement reduces the work needed to turn a rough center and pitch
into a `Place`. On this machine it takes about 14–19 ms for most 10×10 cases,
versus 105–129 ms for the default `locate` grid search. Both paths include
cropping, orientation estimation, straightening, sampling-map preparation,
quarter-turn selection, and the border report. Neither timing includes decoding.

## Method

Measurements use a release Rust build, CPython 3.15, and an Intel Xeon E5-1650
at 3.20 GHz. OpenCV uses one thread. There are 30 matched synthetic images per
case, seeded 0 through 29, with execution order alternating between strategies.
Images are VGA, with random four-digit symbols, subpixel centers, blur, and
pixel noise. Unless specified otherwise, symbols are 10×10 at 10 px/module.
Starting centers have independent uniform errors of ±1.5 modules on each axis.
The searches run without a deadline and use their default settings.

A placement counts as a hit when its center is within 0.25 module of truth,
its pitch error is at most 3%, and its quarter turn is correct. This measures
geometry, not successful decoding. In particular, a failed pitch criterion
can still leave all module centers inside the right cells.

```sh
uv run --with maturin maturin develop --release
uv run python benchmarks/phase_locate.py --views 30 --real
```

## Synthetic results

Times below are medians, in milliseconds. Grid means the unchanged default
`locate` path; phase means `locate(..., strategy="phase")`.

| Case | Phase ms | Grid ms | Speedup | Phase hits | Grid hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 13.96 | 107.25 | 7.7× | 30/30 | 30/30 |
| Blur, 2 px | 14.24 | 105.18 | 7.4× | 30/30 | 30/30 |
| Pixel noise, standard deviation 20 | 15.62 | 117.56 | 7.5× | 30/30 | 30/30 |
| Two covered rows | 15.20 | 111.59 | 7.3× | 30/30 | 29/30 |
| Four covered rows | 14.92 | 112.94 | 7.6× | 30/30 | 28/30 |
| Seven covered rows | 15.32 | 112.12 | 7.3× | 30/30 | 12/30 |
| Pitch estimate +5% | 17.91 | 129.24 | 7.2× | 30/30 | 30/30 |
| Pitch estimate +10% | 19.29 | 121.21 | 6.3× | 30/30 | 30/30 |
| Pitch estimate −10% | 14.39 | 123.03 | 8.5× | 30/30 | 30/30 |
| Rotation 5° | 15.06 | 113.92 | 7.6× | 30/30 | 30/30 |
| Rotation 10° | 15.06 | 112.70 | 7.5× | 30/30 | 30/30 |
| Rotation 20° | 16.63 | 126.48 | 7.6× | 30/30 | 27/30 |
| Quarter turn | 16.73 | 123.90 | 7.4× | 30/30 | 30/30 |
| Crossing-line clutter | 17.12 | 129.48 | 7.6× | 30/30 | 29/30 |
| Small modules, 4 px | 6.37 | 118.79 | 18.6× | 28/30 | 12/30 |
| 16×16 symbol | 26.54 | 207.49 | 7.8× | 30/30 | 30/30 |

For clean images, median center error was 0.030 module for phase and 0.066 for
grid. Median pitch error was 0.28% for phase and zero for grid, whose scale
candidates include the exact synthetic pitch. Both had 100% median whole-symbol
module agreement on clean images. Covered modules count as non-agreement, so
seven covered rows leave only 30% agreement even when placement is accurate.

The small-module grid misses are mostly pitch errors: its median pitch error
was 4%, while median module agreement was still 100% for both paths. Do not
interpret the hit counts as decode-success rates.

## Obscured photo

On `docs/_static/label-f.png`, using size 10, center estimate `(164, 99)`, and
pitch estimate 10.5 px, 30 alternating runs gave:

| Strategy | Median ms | Center | Pitch | Border agree / gray / wrong | Score |
| --- | ---: | --- | ---: | --- | ---: |
| Phase | 16.89 | (162.11, 96.62) | 10.705 | 27 / 8 / 1 | 14.86 |
| Grid | 120.84 | (162.44, 95.15) | 10.920 | 28 / 8 / 0 | 14.63 |

Phase is 7.2× faster here, but the slightly higher score does not establish a
better placement: it has one wrong border module where grid has none. There is
no ground-truth grid for this photo, and this comparison does not measure decode
success.

### The wrong module was already marginal

The disputed module is `(row=0, col=4)`, the fifth cell in the top timing border,
which should be black. Its signed evidence is −0.07034 at the default grid
placement and +0.03954 at the phase placement. Negative means black; both values
are nearly neutral. The border report counts signs, so this small change turns
an agreement into a disagreement without representing a confident contradiction.

Phase places the sample about 2.4 pixels lower on the same faint, blurred ink dot.
After rounding in the straightened crop, the 5×5 sampling window moves from
`(115,69)` to `(115,71)`. Its mean normalized intensity rises from 0.49287 to
0.50399, just across the sampler's 0.5 black/white threshold. Even the darker
nearby window at `(115,70)` has only −0.12225 evidence for black.

The disputed cell contributes +0.03455 nats to the grid border score and
−0.01996 to the phase score: a loss of only 0.05451 nats. Improvements in other
cells more than offset that loss, producing the overall 0.22911-nat advantage.

A finer local sweep finds a placement with score 15.01469, zero wrong border
modules, and −0.12225 evidence at the disputed cell. The sweep keeps the same
straightening and nominal sampling pitch, searches centers ±2 pixels around
the phase result in 0.25-pixel steps, and pitches 10.4–11.1 in 0.025-pixel steps.
It does not add residual rotation. Thus coarse local refinement contributes to
the sign flip, but the underlying dot was marginal from the start; there is no
strong evidence here of a grossly misplaced grid or a native scoring mismatch.

Reproduce the per-cell inspection and native/reference score comparison:

```sh
uv run python benchmarks/phase_border.py --out /tmp/phase-border.png
```

The optional magnified overlay draws the default sampling window in green and
the phase sampling window in red.

## What the comparison does not establish

The synthetic cases use square modules without perspective distortion. One real
photo is not enough to measure reliability or false-positive rates. Both strategies
share the orientation estimator; a wrong orientation can defeat either path.
Phase placement also assumes that the strongest periodic edges identify the
symbol grid. There is no dense-grid fallback when that assumption fails.

The default grid scores 9,375 affine positions and up to four quarter turns.
Phase scores 25 whole-module offsets, then 225 local affine refinements, also
checking quarter turns. It can therefore skip a better fractional alignment that
the dense grid would find. Keep the strategy opt-in until it has broader photo
and decode tests.
