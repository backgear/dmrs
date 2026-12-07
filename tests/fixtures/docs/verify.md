# Verify using decode

**Question:** is this text what the image shows, within 10 nats of probability?
`decode` answers with one of three verdicts, and the third is not a failure.

```python
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5)
place.verify("9006")        # "yes", "no" or "cannot tell"
```

`verify` decodes once and applies one rule (`Reading.verify`, `margin=10.0` nats):
"no" if the expected text is at least `margin` nats behind the best codeword; "yes" if it
is the only codeword within the margin; else "cannot tell".

The same rule on 100 synthetic digit-pair labels per row (`benchmarks/verify.py`,
`logs/verify.md`). Gray is all-zero evidence; noise is random evidence; the
expected text in those rows is an unrelated label.

| View | plain: yes / no / cannot tell | digit pairs known |
| --- | --- | --- |
| true label, nothing hidden | 100 / 0 / 0 | 100 / 0 / 0 |
| true label, 30% cover, 1 wrong | 100 / 0 / 0 | 100 / 0 / 0 |
| true label, 30% cover, 4 wrong | 1 / 0 / 99 | 23 / 0 / 77 |
| true label, 50% or 70% cover | 0 / 0 / 100 | 0 / 0 / 100 |
| **gray, unrelated text** | 0 / 0 / 100 | 0 / 0 / 100 |
| noise, unrelated text | 0 / 98–100 / 0–2 | 0 / 98–100 / 0–2 |

- **Never a wrong "yes".** No unrelated text was accepted in any row.
- **Gray does not answer "no".** With no evidence every codeword ties, so the
  expected text is as likely as any other: "cannot tell" is the correct answer, and
  asking for "no" would claim evidence the image does not have. Noise does say "no",
  because it contradicts the text.
- **"Cannot tell" at high cover is honest.** At 50% cover the true label is one of
  hundreds within the margin; see [occlusion](occlusion.md).

## Is the list size the caller's to scale?

Yes. The margin is fixed in nats, but how much it means depends on how many
codewords the view leaves in reach. Ten nats is a likelihood ratio of about 22,000
against any one rival, and a gray view has hundreds of thousands of rivals. So a
single "yes" is strong only when the list is one long, and the list size is the
evidence of how many rivals exist. This is the same issue as a threshold on the best
score versus a threshold on its share of the total:

- Forney's erasure/list result says to decide by the ratio of the best to the sum of
  the rest, and to erase (here: "cannot tell") when that ratio is small.
  The share is what the list lets you compute: `exp(-loss)` of each listed
  codeword, summed.
- Chase-Pyndiah and the list-based soft-output decoders compute a per-bit
  probability from exactly such a list and need a fallback for codewords outside
  it. Our `capped` flag marks when the list was cut, so the sum is a lower bound.
- Ordered-statistics decoders use the same posterior to decide when to stop.

The papers behind this are listed in [provenance](internal/provenance.md).

## Check membership by hand

`verify` is the short form of this. The expected text is verified when it is among the
codewords `decode` returns:

```python
reading = place.decode()
expected = tuple(reading.spec.codewords("9006"))        # data bytes, then parity
verified = any(c.codeword == expected for c in reading.matches)
alone = verified and len(reading.matches) == 1
```

Read the result by what the list is:

| `verified` | `len(matches)` | It means |
| --- | --- | --- |
| true | 1 | The expected text is the best, and every other codeword in reach is 10 nats worse |
| true | more | The expected text is plausible, but so are others: the view does not exclude them. Decide with a second view or a prior |
| false | any | The expected text is at least 10 nats worse than the best, or it needs more than `max_order` flips |
| false, `capped` | any | The view is too ambiguous to say: more than `limit` codewords are in the margin |

If `verified` is false but the expected text is only a few nats behind (`Reading.verify`
computes the gap exactly, at any order), it is within reach in nats but beyond
`max_order` flips.

## Check a list

For a handful of acceptable texts, put them all in the test:

```python
wanted = {tuple(reading.spec.codewords(t)) for t in actual_label_texts}
hits = [c for c in reading.matches if c.codeword in wanted]
```

Several hits means the evidence does not choose between listed texts. The
[boost](boosts.md) lets list members stay in the list when they are a few nats behind.

## Score a list directly

When the list is the whole truth, you can rank it without searching:

```python
from dmrs import Candidates, reconstruct

candidates = Candidates(reading.spec, actual_label_texts)
ranked_texts = candidates.top(place.weights(), n=5)
reading = reconstruct(reading.spec, place.weights(), candidates)
```

The object encodes each unique text once. On each reading it builds a table of 256
byte scores per codeword position, then gathers the entries for each text, so work
grows with list length and does not enumerate flips. `ranked_texts` holds
`(score, text)` pairs; scores are log-likelihoods against chance in nats, **higher is
better**. `reconstruct` accepts only when the winner beats both the runner-up and
chance by the requested margin:

```text
margin = score(winner) - max(score(runner-up), 0)
```

A regret gap is twice that scale: raw regrets 10 and 16 are a lead of
`(16 - 10) / 2 = 3` nats.

The supplied list is a prior. If the printed text is outside it, a large lead
within the list proves nothing, and a one-item list still competes with chance. The
inherited acceptance thresholds are not calibrated on real photographs.

## What it does not show

- No calibrated acceptance bar. The 10-nat margin is a round number.
- No false-accept rate on real photographs. The synthetic views never gave a wrong
  single result at margin 10, but that is 1,500 views of one symbol size.
