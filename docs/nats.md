# Nats: how much the image tells us

A **nat** is a unit of information. A clear black or white square tells us more than
one blurred into the paper or hidden under a bag. Grayish squares may carry little
information, and a square we cannot judge carries none.

The soft matcher assigns each square a value that represents how likely it is to
be white or black. A positive value favors white; a negative one favors black.
The farther the value is from zero, the more confident the evidence. Zero means
neither color is favored. Brightness alone is not enough: a gray square may still
look clearly black against the nearby paper, while a colored cover may tell us
nothing about the printed square beneath it.

As a rough scale, a clear square carries about +3 or −3 nats, depending on its
color. A 10×10 code has 8×8 interior squares, so a fully visible code can carry
around 8×8×3 = 192 nats of evidence. A 10-nat gap means the better answer is
`e^10` (about 22,000) times as likely as that particular alternative under the
reader's model—not that it is 22,000 times as likely to be correct as wrong,
since there may be many alternatives.

When a possible code disagrees with a square, it pays that square's confidence in
nats. Disagreeing with a clear square costs more than disagreeing with an uncertain
one; a hidden square costs nothing either way. Add those costs across the code and
you get its **loss**. The best answer has the smallest loss.

`decode` returns the answers close to that best one. By default, it includes every
answer the search finds less than 10 nats worse. That allowance is the **margin**.
One answer means the search found no close rival; several mean the image leaves
an ambiguity. The search has limits, and the 10-nat default is a round number,
not a calibrated guarantee that a lone answer is right.

If you know something else about the label, such as its format, you can give
matching answers credit in the same unit. These [boosts](boosts.md) change the
comparison, so the resulting gaps reflect both the image and your assumptions.

## What it costs

The search takes patterns of flipped basis bits cheapest first. It stops when no
unseen pattern can be within `margin` of the best, or after `max_order` flips. The
worst case is every pattern, `C(K, <= max_order)`, at about 0.34 microseconds each
(one thread, 10×10):

| Code (free bits K) | Order 4 | Order 5 | Order 6 (worst) | Patterns at order 6 |
| --- | ---: | ---: | ---: | ---: |
| Plain (24) | 3.4 ms | 17 ms | 67 ms | 190,051 |
| Digit pairs (21) | 1.9 ms | 8.6 ms | 29 ms | 82,160 |
| Digits (12) | 0.2 ms | 0.6 ms | 0.8 ms | 2,510 |

How much of that a view pays depends on its best loss, which grows with the number
of wrong modules, because the margin is measured from the best. 10×10, no cover,
order 6, mean ms over 100 views:

| Wrong modules | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain, margin 10 | 0.2 | 0.9 | 4.7 | 20 | 61 | 62 | 62 |
| Plain, margin 5 | 0.0 | 0.1 | 0.6 | 2.5 | 9.0 | 29 | 62 |
| Plain, margin 2 | 0.0 | 0.1 | 0.1 | 0.6 | 2.9 | 13 | 37 |
| Pairs, margin 10 | 0.1 | 0.5 | 2.3 | 9.2 | 26 | 26 | 26 |
| Digits, margin 10 | 0.0 | 0.1 | 0.2 | 0.5 | 0.7 | 0.7 | 0.7 |

With five or six wrong modules the default reaches the full worst case. The cover
matters less: 30% cover with four wrong costs the same as no cover with four wrong
(65 against 61 ms), and 50% cover is cheaper (11 ms) because most bits tie at cost 0
and the list is capped or small before the search reaches far.

You can lower either knob. A smaller `margin` stops sooner and returns a shorter
list; a smaller `max_order` caps the worst case and may miss a truth that needs more
flips. Known bits (a digits label) cut the worst case from 190,051 patterns to 2,510.
Margin 5 on plain, four wrong, no cover: 9 ms, and the truth was still the only
listed codeword in all 100 views.

**No time limit.** `decode` has no deadline: set `max_order` and `margin` to fit the
budget, and the worst case is the table above. `locate` takes its own `deadline`
([find the grid](index.md)); that budgets a different kind of work.
