# Module LLR probability

A blurry module need not be forced to black or white. Give it a signed weight,
and a candidate that contradicts a weak observation pays less than one that
contradicts a clear observation.

## Positive, negative, zero

Each module stores `L = ln(P(black) / P(white))`, measured in nats. All internal
views use these signed values; there is no NaN sentinel.

| Weight L | Meaning | P(black) |
| ---: | --- | ---: |
| +3 | strong black | 0.9526 |
| +1 | weak black | 0.7311 |
| 0 | no preference; contributes nothing | 0.5 |
| −0.05 | barely white | 0.4875 |
| −1 | weak white | 0.2689 |
| −3 | strong white | 0.0474 |

The probability interpretation is only as good as the model's calibration. A
weight does not become a measured error rate merely because it has this form.
Zero does not say whether a module was covered or just ambiguous; it says only
that the reader gets no evidence from it. Nonfinite inputs are errors.

Construct weights directly, or convert external P(black) samples through the
inherited channel model:

```python
import numpy as np
from dmrs.evidence import from_probability

weights = np.zeros((10, 10))  # all neutral initially
weights[1, 1] = +3.0         # black
weights[1, 2] = -0.05        # weak white; do not force it to zero
external = from_probability(np.array([0.0, 0.5, 1.0]))
```

`from_probability` includes the demo's asymmetric error weights: black-on-white
0.08, white-on-black 0.03. Input 0.5 maps to zero, but the two endpoints have
different strengths: about +2.50 for black and −3.42 for white.
To convert a literal already-calibrated probability without that channel, use
`L = log1p(-p_black) - log(p_black)`, clipping endpoints first to keep it finite.
The actual-photo work will test both the asymmetry and weak wrong-sign weights.

## Work a top border with one wrong module

The top row of a 10×10 symbol alternates black and white. Suppose column 4 is wrong:
its weight is `-1`, favoring white, though the printed module is black. Every
other sample has strength 3 and the right sign.

```text
column                  0   1   2   3   4   5   6   7   8   9
printed top border      B   W   B   W   B   W   B   W   B   W
sampled LLR            +3  -3  +3  -3  -1  -3  +3  -3  +3  -3
preferred color        B   W   B   W   W   W   B   W   B   W
                                        ^ one wrong module

cost for printed row    0   0   0   0   1   0   0   0   0   0  nats
                        -------------------------------------
total disagreement cost = 1 nat
regret                  = 2 × 1 = 2
```

Choosing black at column 4 loses 1 nat because white is `exp(1)` times as likely
under that sample. It does **not** cost 3 just because the other samples have
strength 3. In code, bit 0 means white and bit 1 means black:

```python
import numpy as np

printed = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
llr = np.array([+3, -3, +3, -3, -1, -3, +3, -3, +3, -3.0])
hard = (llr > 0).astype(np.uint8)
cost_each = np.where(printed != hard, np.abs(llr), 0.0)
cost_nats = cost_each.sum()
regret = 2 * cost_nats
assert cost_nats == 1.0
assert regret == 2.0
```

The equivalent correlation calculation gives the same answer:

```text
sum of absolute weights                 = 9 × 3 + 1 = 28
signed agreement with the printed row    = 9 × 3 − 1 = 26
regret = maximum agreement − agreement   = 28 − 26   =  2
```

Blindly following the samples costs zero, but gives a row that breaks the known
border pattern. The border lets us recognize this wrong module. For interior modules,
Reed–Solomon constraints serve that role; the border itself is not part of the
codeword bits passed to the regret decoder.

## The same row scored against chance

For the expected color, each module adds its log-probability relative to a fair
coin. A match at strength 3 adds about `+0.644560` nats. The wrong module subtracts about
`0.620115`, not a whole 1: **1 nat is the difference between choosing its two
colors**, not its absolute score against chance.

```text
nine matching modules  = 9 × [ln(2) − ln(1 + exp(−3))]
                       = 9 × 0.644559828
one contradictory one  =     ln(2) − ln(1 + exp(+1))
                       =    −0.620114507
                         ---------------------------
printed-border score   =    +5.180923954 nats against chance

sample-preferred row   =    +6.180923954 nats against chance
lead over printed row  =     1.000000000 nat
```

Check the numbers with the same scoring function the border reader uses:

```python
from dmrs.evidence import log_scores

if_black, if_white = log_scores(llr)
score = np.where(printed, if_black, if_white).sum()
np.testing.assert_allclose(score, 5.180923954, atol=1e-9)

# Now make column 7 neutral. It costs nothing for either proposed color.
neutral_llr = llr.copy()
neutral_llr[7] = 0.0
black, white = log_scores(neutral_llr)
assert black[7] == white[7] == 0.0
```

The same addition works across the whole grid or codeword. A regret gap of 6
means a 3-nat likelihood lead—not a probability that the winner is right. These
sums assume independent evidence; neighboring samples may in fact be correlated.

## Recover probabilities for display

Invert the log-odds without overflow:

```python
p_black = np.exp(-np.logaddexp(0.0, -weights))
p_white = np.exp(-np.logaddexp(0.0, weights))
```

These are the probabilities represented by the **sampled weights**, not new
posterior probabilities inferred from Reed–Solomon constraints. Decoding returns
ranked complete codewords, not a probability grid. See [Soft Match](soft-match.md)
for extracting both the sampled grid and the decoded hard symbol.

For arbitrary weights, `log_scores` uses `ln(2) - logaddexp(0, L)` for white
and `ln(2) - logaddexp(0, -L)` for black. A very strong match approaches `ln(2)`
nats; a strong contradiction can subtract much more. Regret gives differences
between candidates, but does not supply this absolute chance baseline.
