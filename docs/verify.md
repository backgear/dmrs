# Verifying

Suppose the next part should carry `9006`. You do not just want the best-looking
text; you want to know whether the image supports that expected text, contradicts
it, or leaves the question open. Supplying the expected text does not itself
count as image evidence.

`verify` returns **"yes"**, **"no"**, or **"cannot tell"**. The third answer is
necessary: a covered label may be compatible with both the expected text and
several alternatives.

## Verify a placed code

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/label-f.png")
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5, left_bar=False)
assert place.border.worth_decoding
assert place.verify("9006") == "yes"
assert place.verify("1234") == "no"
```

`Place.verify` decodes once, then applies the verdict rule at the requested
margin, 10 nats by default. To inspect alternatives or check several expected
texts without repeating that work, retain the `Reading`:

```python
reading = place.decode(margin=10.0)
assert reading.verify("9006", margin=10.0) == "yes"
assert reading.verify("1234", margin=10.0) == "no"
```

Use the same margin for the decode and the subsequent verification. A list
computed with a narrower window cannot establish that there are no alternatives
inside a wider one.

## The verdict rule

For an ordinary, unboosted read:

- **"no":** the expected codeword's image disagreement cost is at least
  `margin` nats worse than the best returned codeword.
- **"yes":** otherwise, the returned list is uncapped, contains exactly one
  codeword, and that codeword is the encoding of the expected text.
- **"cannot tell":** neither condition holds, or no candidate was returned.

The expected codeword can be scored directly even when it is absent from the
list. A "yes" still depends on the grid, the image model, the search order, and
any restrictions supplied to decoding. It is not a calibrated false-accept
probability. A mathematically valid answer need not be a correctly placed label.

With [boosts](boosts.md), ranking also reflects assumptions. The current verifier
uses raw image regret for its "no" comparison; do not treat an adjusted ranking
gap as a pure image-likelihood gap. Prefer an unboosted read when you need the
straight image-only comparison described above.

## No evidence is not contrary evidence

An all-zero grid ties every valid codeword. It cannot answer "yes", but it also
has no evidence for "no". Random nonzero evidence is different: it will usually
contradict a particular expected text.

Measured on 100 synthetic digit-pair labels per row (`benchmarks/verify.py`), the
rule gave these verdicts. "Digit pairs known" constrains the decoder's free bits;
it is extra information, not extra observed print.

| View | Plain: yes / no / cannot tell | Digit pairs known |
| --- | --- | --- |
| True label, nothing hidden | 100 / 0 / 0 | 100 / 0 / 0 |
| True label, 30% cover, 1 wrong | 100 / 0 / 0 | 100 / 0 / 0 |
| True label, 30% cover, 4 wrong | 1 / 0 / 99 | 23 / 0 / 77 |
| True label, 50% or 70% cover | 0 / 0 / 100 | 0 / 0 / 100 |
| Gray, unrelated expected text | 0 / 0 / 100 | 0 / 0 / 100 |
| Noise, unrelated expected text | 0 / 98–100 / 0–2 | 0 / 98–100 / 0–2 |

No unrelated expected text was accepted in these measured rows. That is a test
result, not a guarantee for arbitrary photographs. Heavy cover honestly produces
"cannot tell" because the truth is one of many possible answers. See
[Occlusion](occlusion.md) for why more searching cannot manufacture the missing
information.
