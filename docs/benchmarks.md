# Benchmarks

Time and success, measured on **z0** (Intel Xeon E5-2650 v2 at 2.60 GHz, one Rust
thread unless stated), release build, machine idle. Views are synthetic: a code
grid with real-valued evidence (+3.42 white, −2.5 black), the top rows hidden
(cover), and some visible modules wrong. They are not recovery rates on
photographs. Each table names the script and log that made it; run the heavy ones
on z0, not a workstation.

## Time

The cost of a read is set by the order, the code size, and **how far the best
codeword sits from the evidence**, since the margin is measured from it.

![Time to answer by wrong modules](_static/bench-time-by-wrong.svg)

Each wrong module adds about 3 nats to the best codeword's loss, so a 10-nat window
reaches further as wrong modules are added, and in a plain 10×10 symbol it covers every pattern
by four or five wrong modules. A smaller margin or a known-digits code moves the
whole curve down. The table behind the figure is on [nats and margin](nats.md).

The worst case is every pattern at about 0.33 µs, and sets the ceiling per order
(`benchmarks/native_worst.py`, `logs/native_worst.md`, slowest of 50 views of seven
kinds):

| Code | Order 4 | Order 5 | Order 6 | Patterns at 6 |
| --- | ---: | ---: | ---: | ---: |
| Plain (K = 24) | 3.5 ms | 16.3 ms | 62.9 ms | 190,051 |
| Digit pairs (K′ = 21) | 2.1 ms | 8.6 ms | 29.5 ms | 82,160 |
| Digits (K′ = 12) | 0.3 ms | 0.5 ms | 0.8 ms | 2,510 |

The views that reach the full count are real evidence with no cover, a light cover
and four wrong, all-equal reliabilities, and all-unseen. Only cover of 50% and more
prunes: a plain 10×10 then scores about 2,000 patterns (0.6 ms), and at 70% about 250.
Before the one-pass search, an order-by-order escalation scored the same patterns and
ran 2 to 4% slower with no time limit; it was removed.

## Success

![Codewords within 10 nats, by cover](_static/bench-list-by-cover.svg)

![Views where the true codeword is first, by cover](_static/bench-truth-first-by-cover.svg)

![Views with one result, and it is the truth](_static/bench-clear-winner-by-cover.svg)

The x axis is the number of top rows hidden, one row (10%) at a time, with two wrong
visible modules in every view. Plain means any bytes; pairs and digits are a code
known to be digit pairs or single digits. The truth stays in the list up to five rows
hidden for plain and pairs, and up to seven for digits. It stays first to four rows
for plain and pairs, and to five for digits. A clear winner (one result, and it is
the truth) needs three rows or fewer for plain, three for pairs (93 of 100) and four
for digits (70 of 100). Past that the lists are ambiguous, and from six rows (plain)
or seven (pairs) they hit the cap. The 8- and 9-row points have no evidence left, so
the lists are capped ties and the truth appears only by chance
(`benchmarks/native_cover.py`, `logs/native_cover.md`, 100 views per point; margins
other than 10 nats are on [nats and margin](nats.md)).

Up to six wrong modules with no cover, the true codeword was first in all 100 views
for every code. With a digits or digit-pair code, order 4 reached the best any search can do.

Boosts rescue truths the raw order buries (`benchmarks/boost.py`; 50 views per row,
order 2, hidden rows plus wrong modules): 21 → 42 of 50 at 10×10, 32 → 49 at 12×12,
23 → 50 at 16×16, spoiling none ([adding nats back](boosts.md)).

## Reproduce

```sh
python benchmarks/native_wrong.py       # time by margin and wrong modules
python benchmarks/native_window.py      # list size and truth by margin
python benchmarks/native_cover.py       # success by every hidden row, margin 10
python benchmarks/native_worst.py       # slowest views at order 5 and 6
python benchmarks/native_orders.py      # order 2-6 on noisy views
python tools/make_benchmark_figures.py  # redraw the figures from the logs
python tools/make_cover_figures.py      # redraw the cover and margin figures (runs decode)
```

```{toctree}
:hidden:

phase-benchmark
phase-soft-match
```
