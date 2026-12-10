# Phase Soft Match

Does reading [boundary steps](steps.md) instead of judging each module against its
local white help, and when does it hurt? Each view is a synthetic code of random
text, rendered at 9 pixels per module with a slight blur and noise, then given one
of four scenes:

| Scene | What it does |
| --- | --- |
| Clean | nothing |
| Blue tape | a translucent blue band over 35–50% of the code, edge slanted ±6° |
| Shadow | a soft-edged shadow at 20–45° dimming 60–75% over about half |
| Opaque cover | a flat random color over 30–40% of the code |

Evidence is read on the exact grid unless stated, so these measure soft matching
alone, not placement. Decoding uses order 3 and a 10-nat margin, capped at 1,000.
Each cell counts 20 codes: **unique right** / **unique wrong** / ambiguous with the
truth listed / ambiguous without it. "Maps tuned" uses the blue-tape options
(`white_span=9, chroma_max=28`). The steps columns are the `contrast` setting.

Measured on z0 (an idle Xeon E5-2650 v2, one core, one OpenCV thread) with
`benchmarks/phase_soft_match.py`; the logs are `logs/phase_soft_match.md` and
`logs/phase_soft_match_faint.md`:

```sh
uv run python benchmarks/phase_soft_match.py --offsets 0,0.15,0.25,0.35 --real
uv run python benchmarks/phase_soft_match.py --offsets 0,0.15,0.25,0.35 --faint
```

## Normal print

| Size | Scene | Maps default | Maps tuned | Steps 1 | Steps 2 | Steps 4 | Steps 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14×14 | Clean | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Blue tape | 11 / 0 / 9 / 0 | 8 / 0 / 12 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Shadow | 6 / 0 / 14 / 0 | 4 / 0 / 12 / 4 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Opaque cover | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Clean | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Blue tape | 5 / 0 / 14 / 1 | 5 / 0 / 11 / 4 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Shadow | 8 / 0 / 12 / 0 | 0 / 0 / 4 / 16 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Opaque cover | 17 / 0 / 3 / 0 | 18 / 0 / 2 / 0 | 19 / 0 / 0 / 1 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |

Steps read every code at contrast 2 and above. Contrast 1 left one 18×18 code
under an opaque cover ambiguous, without the truth in its list.

Wrong module calls tell the other half. Under an opaque cover, steps at contrast 2
call 73 (14×14) and 68 (18×18) modules wrong across 20 codes, about 3.5 per code,
against 4–7 for Maps. Contrast 1 calls 104 and 160 wrong; contrast 6, 38 and 28.
Noise under a flat cover sometimes passes the contrast test. The decoder absorbed
those errors here, but they spend error correction budget that a damaged code
might need. On the other scenes steps call at most 2 modules wrong per 20 codes.

## Faint print

Ink at 55% contrast and twice the noise:

| Size | Scene | Maps default | Maps tuned | Steps 1 | Steps 2 | Steps 4 | Steps 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14×14 | Clean | 0 / **20** / 0 / 0 | 0 / **20** / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Blue tape | 0 / 0 / 0 / 20 | 0 / 3 / 0 / 17 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Shadow | 0 / 0 / 0 / 20 | 0 / 0 / 0 / 20 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 14×14 | Opaque cover | 0 / 2 / 0 / 18 | 0 / **14** / 0 / 6 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Clean | 0 / 9 / 0 / 11 | 0 / **20** / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Blue tape | 0 / 0 / 0 / 20 | 0 / 0 / 0 / 20 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Shadow | 0 / 0 / 0 / 20 | 0 / 0 / 0 / 20 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| 18×18 | Opaque cover | 0 / 0 / 0 / 20 | 0 / 6 / 0 / 14 | 19 / 0 / 0 / 1 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |

Faint ink lands on the white side of the threshold `Maps` uses, so it reads dark
modules as white with confidence and decodes a wrong text uniquely: 31 of 160
codes for default Maps and 63 for tuned. Steps measure the transition, not the
level, and read 159 or 160 of 160 at every contrast, with no unique wrong text.
This is synthetic ink at one contrast; real faded print is not uniform.

## Placement error

The same codes, with the grid moved the given fraction of a module in x and −y.
Each cell totals all eight size and scene rows, 160 codes: unique right / unique
wrong.

| Offset | Maps default | Maps tuned | Steps 1 | Steps 2 | Steps 4 | Steps 6 |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | 107 / 0 | 95 / 0 | 159 / 0 | 160 / 0 | 160 / 0 | 160 / 0 |
| 0.15 | 0 / 0 | 89 / 0 | 159 / 0 | 160 / 0 | 160 / 0 | 160 / 0 |
| 0.25 | 0 / 0 | 58 / 0 | 156 / 2 | 156 / 2 | 155 / 1 | 153 / 2 |
| 0.35 | 0 / 0 | 3 / 0 | 153 / 1 | 121 / 1 | 47 / 2 | 27 / 0 |

Faint print:

| Offset | Maps default | Maps tuned | Steps 1 | Steps 2 | Steps 4 | Steps 6 |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | 0 / 31 | 0 / 63 | 159 / 0 | 160 / 0 | 160 / 0 | 160 / 0 |
| 0.15 | 0 / 40 | 0 / 67 | 157 / 0 | 159 / 0 | 160 / 0 | 159 / 0 |
| 0.25 | 0 / 44 | 0 / 73 | 151 / 4 | 155 / 1 | 153 / 2 | 106 / 2 |
| 0.35 | 0 / 52 | 0 / 80 | 112 / 7 | 77 / 5 | 25 / 0 | 3 / 0 |

Default Maps reads no code uniquely once the grid is 0.15 module off; tuned Maps
degrades more slowly. Steps hold at 0.15 module. At a quarter module they still read
most codes, but every unique wrong text in the normal-print table is under the
opaque cover, where a misplaced grid turns the cover's noise into steps. At 0.35
module the contrast gate sets most boundaries aside, so higher contrast reads fewer
codes; contrast 1 still reads most of them, with many more modules called wrong
(see [What it costs](steps.md#what-it-costs)).

## The real code

The blue-tape fixture (`tests/fixtures/images/blue-tape.png`, 18×18, about 8.7
pixels per module), located with `strategy="phase"`:

| Evidence | Data modules unknown | Wrong | Within 10 nats |
| --- | ---: | ---: | ---: |
| Maps (tuned) | 98 | 0 | 1,000 (capped) |
| Steps, contrast 1 | 19 | 1 | **1** (the true text) |
| Steps, contrast 2 | 35 | 1 | **1** (the true text) |
| Steps, contrast 4 | 96 | 0 | **1** (the true text) |
| Steps, contrast 6 | 102 | 0 | **1** (the true text) |

## Time

Median evidence time per view on z0, over all scenes and offsets, including image
preparation but not decoding:

| Size | Maps default | Maps tuned | Steps, Rust path | Steps, Python reference |
| --- | ---: | ---: | ---: | ---: |
| 14×14 | 2.3 ms | 5.0 ms | 6.4–6.6 ms | 23.4 ms |
| 18×18 | 3.1 ms | 7.0 ms | 10.4–10.8 ms | 44.1 ms |

The Rust path range covers contrast 1 to 6; the Python reference was timed at
contrast 2 on the same views, and the harness checks that both give the same
evidence. Both paths share the image preparation (log planes, blur and the cover
mask), which the Rust path does not speed up. On the blue-tape fixture (278×278
pixels), the median of 30 calls is 50.0 ms for the Python reference and 12.7 ms for
the Rust path, of which 5.8 ms is that shared preparation.

## Still to measure

- Rotated views through `locate`, so placement and evidence are measured together.
- Real faded print and real shadows, rather than the synthetic scenes.
