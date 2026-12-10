# Worked example: boosts on a covered code

The rules are on the [filtering and boosts](../boosts.md) page. This page runs them
twice. The first example shows a boosted truth that is outside the raw top 2. The
second covers 90% of a code and asks how long a candidate list can get. Every
block runs in the test suite.

## Example 1: rescue a truth the raw ranking buries

A 10×10 symbol holds `900612`: three data bytes, each a digit pair. Cover the top five
rows and make two visible modules wrong.

```python
import numpy as np
from dmrs import spec
from dmrs.regret import decode, gb_of, llr_of
from dmrs.reference.regret import decode_np

sp = spec(10)
truth = tuple(sp.codewords("900612"))
view = np.where(sp.symbol("900612"), -2.5, 3.42)  # black -2.5, white +3.42 nats
view[:5] = 0                                      # covered: no evidence
y = llr_of(sp, view)
y[[62, 56]] *= -1                                 # two wrong visible modules

raw, _ = decode(sp, y, max_order=2, margin=None, limit=6)
text = lambda c: sp.text_of(list(c.codeword[:sp.nd]))
assert [text(c) for c in raw[:3]] == ["42R24", "50\x1809", "900612"]
assert [round(c.regret, 1) for c in raw[:3]] == [6.8, 10.0, 11.8]
assert decode(sp, y, max_order=2, margin=None, limit=2)[0][0].codeword != truth  # not in the raw top 2
```

Without a boost the truth is third:

| Rank | Text | Raw regret |
| ---: | --- | ---: |
| 1 | `42R24` | 6.8 |
| 2 | `50`, a control character, `09` | 10.0 |
| 3 | `900612` | 11.8 |

`top_k=2` never returns it. Now say what we know: the data is only digit pairs.

### The per-codeword table

A table gives a boost for every data byte value at every data position.

| Byte value | Meaning | Boost (nats) |
| --- | --- | ---: |
| 130 to 229 | digit pair `00` to `99` | +8 |
| 49 to 58 | single digit `0` to `9` | +4 |
| 0 to 32, 128, 230 to 255 | not printable text | -10 |
| anything else | printable, not a digit | 0 |

```python
table = np.zeros((sp.nd, 256))   # one row per data codeword; parity has no rows
table[:, 130:230] = 8
table[:, 49:59] = 4
table[:, [*range(33), 128, *range(230, 256)]] = -10

ranked, _ = decode(sp, y, max_order=2, margin=None, limit=6, codeword_boost=table)
assert ranked[0].codeword == truth
assert [round(c.rank, 1) for c in ranked[:3]] == [-36.2, -29.3, -29.3]
assert round(ranked[0].regret, 1) == 11.8           # the raw regret is kept
assert decode(sp, y, max_order=2, margin=None, limit=2, codeword_boost=table)[0][0].codeword == truth
```

Each pattern's score now includes the table, so the truth is kept although its raw
regret ranks third. `900612` gets `+8 +8 +8 = +24` nats, so its regret falls by 48:

| Rank | Text | Raw regret | Boost | Adjusted regret |
| ---: | --- | ---: | ---: | ---: |
| 1 | `900612` | 11.8 | +24 | -36.2 |
| 2 | `266954` | 18.7 | +24 | -29.3 |
| 3 | `182409` | 18.7 | +24 | -29.3 |
| 4 | `821602` | 20.0 | +24 | -28.0 |
| 5 | `021139` | 21.8 | +24 | -26.2 |
| 6 | `42R24` | 6.8 | +16 | -25.2 |

**Rank 1 leads rank 2 by 6.9 in adjusted regret, 3.45 nats.** Both gained the same +24, so the
gap is image evidence alone. It is a ranking among digit-pair words, not a proved read.

The same table as a function. `f(index, byte)` is called once per cell and tabulated,
so it costs nothing per pattern:

```python
def digit_pairs(index, byte):
    if 130 <= byte <= 229:
        return 8.0
    if 49 <= byte <= 58:
        return 4.0
    return -10.0 if byte <= 32 or byte == 128 or byte >= 230 else 0.0

again, _ = decode(sp, y, max_order=2, margin=None, limit=6, codeword_boost=digit_pairs)
assert [c.codeword for c in again] == [c.codeword for c in ranked]
reference = decode_np(y, gb_of(sp), 2, 6, codeword_boost=digit_pairs)  # NumPy gives the same
assert [c.codeword for c in reference] == [c.codeword for c in ranked]
```

### The final boost

A boost on the whole text needs `final`. A list and a format check:

```python
import re

the_list = {"900612", "123456"}
fmt = re.compile(r"D?[0-9]+", flags=re.ASCII).fullmatch

by_list, _ = decode(sp, y, max_order=2, margin=None, limit=3, final=lambda t: 8 if t in the_list else 0,
                    max_final_boost=8)
by_format, _ = decode(sp, y, max_order=2, margin=None, limit=3, final=lambda t: 6 if fmt(t) else 0,
                      max_final_boost=6)
assert by_list[0].codeword == truth and by_format[0].codeword == truth
assert abs(by_list[0].rank - (by_list[0].regret - 16)) < 1e-9   # 8 nats: regret falls by 16
```

Declare `max_final_boost` so the decoder can stop early. Without it, the Rust decoder
scores every pattern.

## Example 2: a 90% cover and a short list

Cover the top 90% of the 10×10 data region: seven of eight data rows, plus the border row
above them. Eight codeword modules stay visible out of 64. (The top 90% of *all ten*
rows would leave only the solid bottom edge, which carries no data.)

Score every list member directly, then give each the same illustrative list
bonus, `ln(10^6 / N)` nats. The {ref}`prior discussion <boost-prior-scale>`
explains why list size alone does not determine a member-versus-non-member bonus.
The scores and gaps below are exact for that chosen weight; the weight itself is
not calibrated. The enumerator cannot compare these list members here. Its order-2 patterns reach 301 of the 16 million codewords, and with 56 hidden
bits none of them is a list text.

```python
import math
from dmrs import Candidates
from dmrs.generic import margin_for
from dmrs.regret import bits_of, regret_of

view = np.where(sp.symbol("900612"), -2.5, 3.42)
view[:8] = 0
y = llr_of(sp, view)
assert (y != 0).sum() == 8
bar = margin_for(sp)                      # 14 nats at 10x10
rng = np.random.default_rng(0)
rows = []
for n in (4, 16, 64, 256):
    others = ["".join(map(str, rng.integers(0, 10, 6))) for _ in range(n)]
    texts = ["900612"] + [t for t in others if t != "900612"][:n - 1]
    prior = math.log(10**6 / n)                      # nats a list member gains over the rest
    regret = sorted((regret_of(y, bits_of(sp.codewords(t))) - 2 * prior, t) for t in texts)
    (r1, t1), (r2, t2) = regret[:2]
    gap = (r2 - r1) / 2                              # nats
    # The list reader of the main page scores the same texts: its lead is the same number.
    lead = Candidates(sp, texts).top(view, 2)
    assert abs((lead[0][0] - lead[1][0]) - gap) < 1e-3
    rows.append((n, t1, r1, r2, gap, gap / math.log(2), gap >= bar))
assert all(r[1] == "900612" for r in rows)
assert not any(r[-1] for r in rows)       # at 8 visible modules nothing reaches 14 nats
assert [round(r[4], 2) for r in rows] == [5.92, 5.0, 2.5, 2.5]
```

One draw per list size (`default_rng(0)`; `benchmarks/listgap.py` runs the real study):

| N | ln N | Prior `ln(10^6/N)` | Truth adjusted | Runner-up adjusted | Gap (nats) | Gap (bits) | Clears 14 nats |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 1.39 | 12.4 | -24.9 | -13.0 | 5.9 | 8.5 | no |
| 16 | 2.77 | 11.0 | -22.1 | -12.1 | 5.0 | 7.2 | no |
| 64 | 4.16 | 9.7 | -19.3 | -14.3 | 2.5 | 3.6 | no |
| 256 | 5.55 | 8.3 | -16.5 | -11.5 | 2.5 | 3.6 | no |

The truth still wins each draw. No draw clears the bar. The prior is the same for the two
entries being compared, so it moves both columns and leaves the gap alone.

### Does `log2(N)` bits of evidence suffice?

The guess is that a list of `N` needs only about `log2(N)` bits of lead. The rivals decide
otherwise, and the repo's bar is a separate cost. 200 random six-digit truths per row,
random digit lists, exact scoring, lead of the best text over the second
(`benchmarks/listgap.py`, run on z0). "Wins" counts trials where the truth ranked first;
"clears" those where the lead reached the 14-nat bar (17.1 at 12×12).

| Cover | Visible modules | N | `ln N` | Wins | Median gap (nats) | 10th percentile | Clears |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 32 | 4 | 1.39 | 100% | 39.6 | 31.4 | 100% |
| 50% | 32 | 16 | 2.77 | 100% | 32.1 | 25.3 | 100% |
| 50% | 32 | 64 | 4.16 | 100% | 26.8 | 22.1 | 100% |
| 50% | 32 | 256 | 5.55 | 100% | 22.8 | 18.4 | 99% |
| 70% | 16 | 4 | 1.39 | 100% | 17.8 | 11.8 | 80% |
| 70% | 16 | 16 | 2.77 | 100% | 12.5 | 8.3 | 31% |
| 70% | 16 | 64 | 4.16 | 99% | 9.3 | 5.0 | 0% |
| 70% | 16 | 256 | 5.55 | 99% | 5.9 | 3.4 | 0% |
| 90% | 8 | 4 | 1.39 | 100% | 8.4 | 5.0 | 4% |
| 90% | 8 | 16 | 2.77 | 97% | 5.0 | 2.5 | 0% |
| 90% | 8 | 64 | 4.16 | 85% | 2.5 | 0.0 | 0% |
| 90% | 8 | 256 | 5.55 | 57% | 0.0 | 0.0 | 0% |
| 90%, 12×12 | 8 | 4 | 1.39 | 98% | 5.9 | 2.5 | 0% |
| 90%, 12×12 | 8 | 16 | 2.77 | 94% | 3.4 | 0.0 | 0% |
| 90%, 12×12 | 8 | 64 | 4.16 | 73% | 2.5 | 0.0 | 0% |
| 90%, 12×12 | 8 | 256 | 5.55 | 41% | 0.0 | 0.0 | 0% |

What the table says:

- **The gap shrinks about four times faster than `ln N`.** At 50% it falls 16.8 nats while
  `ln N` rises 4.2. More rivals means a closer best rival, and each visible module can
  separate two texts by only 2.5 or 3.4 nats.
- **`log2(N)` bits is the cost of choosing, not the cost of accepting.** At 90% and
  `N = 4` the lead is 8.4 nats (12 bits), six times `log2(4)`, and 4% of trials clear 14
  nats. The bar prices false accepts; the list size does not replace it.
- **At 90% cover no list reads reliably.** No `N` clears the bar more than 4% of the time.
  Truth wins 97% of trials at `N = 16` and 85% at `N = 64`, but the lead is too small to
  accept. Eight visible modules carry at most 8 × 3.4 = 27 nats and rivals share many
  of them, so the typical lead is 2.5 to 8 nats. The ceiling is the evidence, not the
  search. At 70% a list of 4 reads 80% of the time and 16 reads 31%; at 50% a list of 256
  still reads 99%.
- **12×12 is worse, not better.** The bar grows with the symbol, 17.1 nats against 14, while
  the same eight modules are visible.

### When the truth is not in the list

The list prior then misleads: some list text always wins, and its lead looks like a
read. 200 trials per row, truth removed:

| Cover | N | Gap median (nats) | 90th percentile | Wrong text clears the bar |
| --- | ---: | ---: | ---: | ---: |
| 50% | 4 | 4.3 | 14.1 | 10% |
| 50% | 16 | 2.5 | 8.7 | 3% |
| 50% | 64 | 2.5 | 6.0 | 1% |
| 50% | 256 | 1.8 | 6.2 | 2% |
| 70% | 4 | 3.4 | 9.3 | 1% |
| 90% | 4 | 2.5 | 5.9 | 0% |

A wrong winner usually has a small lead, since no list text fits the image. But a short list
still lets one through: 10% at `N = 4` with half the code visible. The bar protects
against this only as far as the list is long and the image is clear, so a list should not
be trusted to contain the printed text.
