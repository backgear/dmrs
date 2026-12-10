# LLR Regret

Suppose a square weakly favors white, but the true code needs it to be black.
A hard reader counts one error either way. A soft reader charges less for
contradicting this faint square than for contradicting a clear one.

`dmrs` stores a signed **log-likelihood ratio** (LLR),
`L = ln(P(black) / P(white))`. Positive favors black, negative favors white,
and zero gives neither color an advantage. The values are finite; there is no
NaN sentinel for a hidden module.

## Weighted disagreement

For a proposed bit, charge `abs(L)` nats when it contradicts the sign of the
sample, and zero when it agrees. Summing over a complete code gives its weighted
disagreement cost. Hidden modules have `L=0`, so either proposed color is free.

![Top border row: column 4 prints black but its sample prefers white](_static/llr-top-row.svg)

For example, the top border should alternate black and white. Give column 4 a
wrong white preference of −1, and every other cell a correct weight of magnitude 3.
You and I can tell the row alternates, and read the gray at column 4 as a faded
black. The evidence is supplied by the soft matcher, which thinks (weakly) that
column 4 is white.

```python
import numpy as np

printed = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])  # 1 = black
llr = np.array([+3, -3, +3, -3, -1, -3, +3, -3, +3, -3.0])
hard = (llr > 0).astype(np.uint8)
cost_nats = np.abs(llr)[printed != hard].sum()
regret = 2 * cost_nats
assert cost_nats == 1.0
assert regret == 2.0
```

The true row loses 1 nat to the sample-preferred row. It does not lose 3 just
because the other samples have strength 3.

## Why regret has a factor of two

The decoder computes the same comparison as a correlation:

```text
regret = sum(abs(L)) - sum(sign_of_candidate * L)
```

Here the candidate sign is +1 for black and −1 for white. A matching sample
subtracts its full magnitude back out. A mismatch instead adds that magnitude,
so **regret is twice the disagreement cost in nats**.

`Candidate.regret` uses those doubled units. A gap of 6 in raw regret represents a
3-nat image-likelihood gap.

Note that [boosts](boosts.md) are also doubled internally, as they adjust regret:
a 2.3-nat boost credits a matching answer 4.6 against the regret used for
ordering. The boost changes only the order: each candidate's `regret` is still its
disagreement with the image, with no boost counted.

## How the decoder searches

A 10×10 code has 24 free data bits, but they need not be taken from the printed
data-byte positions. Reed-Solomon is linear over bits. The decoder sorts all
encoded bits by confidence, then uses elimination to choose a **most-reliable
independent basis** of 24 bits. Their hard decisions define an initial valid
code, including the remaining bits.

(boost-safety-margin)=
Now it tries changing combinations of basis bits, cheapest first, re-encodes each
proposal, and scores it against **all** encoded observations. The first cheap basis
guess need not have the best full score. A proposal's regret would be twice its flip
cost: the other bits can only add to that, never take away. Because proposals are
visited in cost order, once the next proposal's flip cost alone puts it outside the
requested margin of the best found so far, every proposal not yet tried costs at
least as much and is outside too, so the whole search stops, not just one branch of
it. Boosts complicate this: the largest boost any answer could receive is allowed
from that floor as a safety margin.

`max_order` bounds how many basis bits may change, which is not how many modules may
be wrong.[^flip] A wrong module outside the basis costs no flip: Reed-Solomon may be
able to replace it.

`max_order` is not a Reed-Solomon byte-error radius either. Search order 6 on 24
basis bits allows up to 190,051 combinations; larger symbols have more basis bits
and much larger worst cases. The returned list is limited by that order and by
`limit`.

[^flip]: One basis flip can change many modules at once, since every other bit is
    re-derived from the basis.

## Border scores have a different baseline

The border scorer compares a proposed color with chance. For one module:

```text
black score = ln(2) - log(1 + exp(-L))
white score = ln(2) - log(1 + exp(+L))
```

At zero both scores are zero. A strong match approaches `ln(2)` nats; a strong
contradiction can subtract much more. The difference between the two choices is
still `L`, but an absolute border score is not raw regret or the gap between two
complete codewords.

These sums approximate samples as independent. Correlated image artifacts and
miscalibrated weights can overstate the evidence. The [Reed-Solomon](reed-solomon.md)
constraints reduce the valid answers; they cannot fix an incorrect image model
or prove that a lone answer outside a complete search is certain.

## Further reading

Marc P. C. Fossorier and Shu Lin,
[“Soft-decision decoding of linear block codes based on ordered statistics”](https://doi.org/10.1109/18.412683),
*IEEE Transactions on Information Theory*, 41(5), 1379–1396 (1995).

This is the foundational ordered-statistics decoding paper: sort observations
by reliability, choose an independent basis, and improve its initial decisions
by re-encoding nearby proposals. Start with the introduction and Section II
for the reliable-basis construction, then Section IV for reprocessing and its
stopping criterion. The statistical analysis can wait on a first reading.
Our regret-ordered enumeration, result window, and boosts add choices beyond
that basic framework.
