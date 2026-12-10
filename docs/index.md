# Read partly covered Data Matrix codes

![Label F behind a bag: photograph, fitted grid, and module evidence](_static/covered-label.png)

*This code says **9006**. ZXing-cpp returns no Data Matrix symbol from the
[original photo](_static/label-f.png), even with error results enabled. Yet once
we know where to put the grid, almost every module still carries some evidence:
**all 64 interior squares have some, and six are low confidence**. Some prefer the
wrong color. A cover looks worse to a detector than to a reader that already knows
where to look.*

`dmrs` is not (yet) a general Data Matrix library. Use it after a conventional reader
such as ZXing misses a code where you have good reason to expect one: for example,
one code per bin in a grid of bins, where you know roughly where each code sits
and how big its squares are.

`dmrs` reads square, single-region ECC200 symbols from 10×10 to 26×26 that a bag, a
shadow, or a bad print has damaged. You give it a photo and a rough guess of where
the code is; it does four jobs, in this order:

1. **[Find the squares](searching.md).** Try nearby positions, sizes, and turns
   until the grid's border fits the photo. The border has a fixed pattern, so this
   does not require knowing what the code says.
2. **Check the fit.** Report how many border squares agree with that pattern, how
   many are hidden, and how many disagree. A poor fit is a reason not to try a read.
3. **[Read what is visible](decode.md).** Compare possible codes with the squares in
   the photo. A clear image may leave one answer; a partly covered one may leave
   several. The result includes every answer the search finds close enough to the
   best, with the gaps measured in [nats](nats.md). It does not choose between
   answers the image cannot tell apart.
4. **Use what else you know.** Check an expected text with [`verify`](verify.md), or
   tell the decoder about a known format or list of texts with [boosts](boosts.md).
   That extra information can separate answers that look equally good in the photo.

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/label-f.png")
# a rough center (x, y) and the width of one square, in pixels; no angle or scale to set
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5, left_bar=False)
# left_bar=False: this first-print code has a thin left bar

place.border               # BorderReport(score, agree, gray, wrong, margin)
assert place.border.worth_decoding

reading = place.decode()   # every codeword within 10 nats of the best
print(reading.text, reading.unique)
assert reading.text == "9006" and reading.unique
assert place.verify("9006") == "yes"
```

A single match means every other codeword in reach is at least 10 nats worse. That is
not an acceptance decision: the decoded bytes may not be valid text, and the 10 is a
round number, not a calibrated bar. `verify` turns it into one of "yes", "no", and
"cannot tell".

[How it works](how-it-works.md) explains the code layout, the evidence, and the search
behind these steps. [Benchmarks](benchmarks.md) measures time and recovery on synthetic
views; those numbers are not guarantees for photographs.

```{toctree}
:maxdepth: 2
:titlesonly:
:hidden:

how-it-works
user-docs
future-work
benchmarks
```
