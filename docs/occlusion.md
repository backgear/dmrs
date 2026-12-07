# Occlusion and wrong modules

A photograph misleads a reader in two ways, and the decoder treats them very
differently.

- A **hidden** module carries no evidence: a bag covers it, or a shadow makes the
  color a guess. Its log-odds is 0, so either color costs nothing. The code lost
  information, but nothing in the image argues against the truth.
- A **wrong** module carries confident evidence for the wrong color. It
  adds loss to the true codeword and to nothing else.

![A bag partly covers label F](_static/label-f.png)

## What a hidden module costs

A 10×10 symbol has 64 codeword bits and 24 of them are data. Any 24 independent
observed bits fix the other 40, so cover is cheap until too few independent
modules remain. The decoder sorts bits by confidence and builds its guess from the
most reliable 24; a hidden bit sorts last, and when many are hidden, ties among them
leave the guess underdetermined.

Measured on synthetic 10×10 views (top rows hidden, real LLRs +3.42 white and −2.5
black; four modules wrong at 30% cover, two at 50% and 70%), 100 views per row,
default `decode`. "Best" counts views where the true codeword is first; "list" is
the mean number of codewords within 10 nats ([nats and margin](nats.md) has the rest):

| Code | 30% cover | 50% cover | 70% cover |
| --- | --- | --- | --- |
| Plain, any bytes (K = 24) | best 99, list 9 | best 44, list 753 (capped in 36) | truth never in the list |
| Digit pairs known (K = 21) | best 100, list 3 | best 78, list 223 | truth in list in 11; capped |
| Single digits known (K = 12) | best 99, list 1 | best 100, list 3.5 | best 4, list 449; truth in list in 100 |

![30% cover with one wrong module, and with four](_static/cover-wrong.svg)

Each column is one synthetic view of a digit-pair label (`tools/make_cover_figures.py`).
Gray modules are hidden, a red outline marks a wrong module, and each bar chart lists
codewords by how many nats worse than the best they are, with the 10-nat window dashed
and the true codeword in green. The rows add what is known about the label: nothing
(plain), no control characters (a table that gives bytes 0 to 32 a −1,000 nat penalty,
which leaves digit pairs and printable text), and digit pairs only.

- **One wrong module.** The best codeword is the truth, with a loss of 3.4 nats (the
  wrong module). The next codeword is 12.5 nats behind, outside the window: one result
  in all three rows.
- **Four wrong modules.** The best codeword is still the truth, but its loss is 11.8
  nats, and other codewords are only 5 to 10 nats behind it. Plain and
  no-control-characters list 10; digit pairs list 3. The wrong modules did not hide
  anything, but they left the list ambiguous.

![50% and 70% cover, one wrong module each](_static/cover-levels.svg)

The same one wrong module at higher cover:

- **50% cover.** The hidden modules let many codewords sit within a few nats of the
  best: 387 plain, 236 without control characters, 72 with digit pairs. The truth is
  listed in each, among its ties.
- **70% cover.** The best loss is 0 and every listed codeword ties; the lists hit the
  1,000 cap in all three rows. Plain and no-control-characters do not list the truth at
  all. Nothing in the evidence picks it, and the digit-pair rule only gets it into the
  capped list.

Past about half the modules, the evidence does not say which codeword is right;
more search order does not help and the list reports it by growing. Fixing the
bits that a label format implies ([adding nats back](boosts.md)) moves that point
out a long way.

## What a wrong module costs

A wrong module costs its |log-odds| in nats, and the best codeword's loss is the sum
over the wrong modules it disagrees with: about 3 nats each at +3.42/−2.5. That has
two effects.

- **The truth stays first.** In the clean-evidence rows of the benchmark, with up to
  6 wrong modules and no cover, the true codeword was the best in 100 of 100 views
  at every code.
- **The search must reach further.** The margin is measured from the best codeword's
  loss, so a view with five wrong modules (about 15 nats) has to look past more
  flip patterns than a clean one before it can say nothing else is within 10 nats.
  Plain 10×10, margin 10: 0.2 ms with no wrong module, 4.7 ms with 2, 61 ms with 4
  ([benchmarks](benchmarks.md)).

## Order counts flips, not wrong modules

`max_order` bounds how many of the 24 basis bits the search may flip. That is not
the number of wrong modules. A wrong module often falls on a bit outside the basis,
and two can share one byte, so one flip repairs both. Measured on 10×10 with up to
6 wrong modules, the true codeword needed at most four or five flips;
the default `max_order=6` covers it.
