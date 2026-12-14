# dmrs

Read Data Matrix codes partly hidden by a bag, shadow, or damaged print.
`dmrs` uses the visible squares to find possible answers, and tells you when the
image leaves more than one. If you know the code's format or have a list of
possible texts, you can use that information to help the reader.

![A partly covered code, its fitted grid, and the evidence in its squares](https://raw.githubusercontent.com/backgear/dmrs/main/docs/_static/covered-label.png)

This code says **9006**. A conventional barcode detector does not find a symbol
in the photo, but enough evidence remains to read it once the grid is placed.

`dmrs` supports square, single-region ECC200 symbols from **10×10 to 26×26**.
It needs a rough location and square size in pixels; it is not a general barcode
detector that finds every code in an arbitrary photograph.

This is not (yet) a general Data Matrix library. Use it after a conventional reader
such as ZXing misses a code where you have good reason to expect one: for example,
one code per bin in a grid of bins, where you know roughly where each code sits
and how big its squares are.

## Features

| Feature | Status |
| --- | --- |
| Rotation | Works at any angle. The turn is estimated from the image, modulo a quarter turn, and the fixed border settles which quarter. Both locate strategies read a test code at every angle tried from 30° to 45° and at −40° and −45°, in all four quarter turns. |
| Covers and damage | Hidden modules are unknown, not guessed. The decoder lists every text the visible squares allow and says when more than one fits. |
| Translucent covers, shadows, faint print | `evidence="steps"` reads dark-light transitions across module boundaries instead of judging each module against local white. See [Boundary Steps](https://dmrs.readthedocs.io/en/latest/steps.html). |
| Known format or candidate texts | Boosts and known bits narrow the search. |
| Location and scale estimates | The center you give should be within about 1.5 modules and the module size within 5–10%. On one photo of 10×10 codes, rectified to remove the camera angle, the default grid search read every readable code at module sizes from 0.95× to 1.10× the true size. It read most of them up to 1.5 modules off center and none beyond 3. `strategy="phase"` is about 10× faster but less forgiving on that photo; it missed some codes even from an exact estimate. |
| Skew | `strategy="affine"` fits a sheared and squashed grid, for codes photographed at an angle, and chooses among the best fits by boundary steps. On one photo of 13 codes at 5–9 pixels per module, sheared 5–25° and squashed to about 0.7, it read every code from a hand-placed center and module size, where the other strategies read 5. It reaches about 2.5 modules and 0.8–1.25× the module size, and takes about 2 s on one thread (0.35 s on eight). The default strategies still model a turned square: they tolerated about 5° of shear. |
| Several codes in one photo | Locate each code from its own estimate. The search looks only about a dozen modules around the center you give, and in testing it never returned a neighboring code's text, even with codes about 40 modules apart. An estimate far from any code decodes nothing, rather than reading the nearest one. |
| Rectangular, multi-region (32×32 and up), or non-ECC200 symbols | Not supported. |

## Install

From a checkout, with Python 3.11 or later and a Rust toolchain:

```sh
git clone https://github.com/backgear/dmrs.git
cd dmrs
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[image]'
```

The `image` extra installs OpenCV for reading photographs. Rust is needed to build
the fast decoder from source.

## Read a code

Run this from the checkout to try the photograph above:

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/label-f.png")
# Supply a rough center (x, y) and the width of one square, in pixels.
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5, left_bar=False)
# This particular print has a thin left border, so we leave that border out.

if place.border.worth_decoding:
    reading = place.decode()
    print("Best text:", reading.text)
    print("Only one possibility:", reading.unique)
    print("Does it say 9006?", reading.verify("9006"))
else:
    print("The border does not fit well enough to try a read.")
```

Output:

```text
Best text: 9006
Only one possibility: True
Does it say 9006? yes
```

For your own image, change the path, symbol size, center, and square width.
Most codes have a full left border; leave out `left_bar=False` for those.

Module evidence from `Place.weights` and `Maps.read` is signed log-odds: positive for
black, negative for white, zero for unknown. This matches the Data Matrix rule that a
dark module is a one.

## When the image is ambiguous

A covered square contributes no evidence. If several texts fit what remains,
`reading.matches` returns them best first rather than pretending the first is
certain. By default, it keeps answers less than 10
[nats](https://dmrs.readthedocs.io/en/latest/nats.html) behind the best, up to 1,000
results. `reading.capped` tells you when that limit cut the list short. Even a
single result is limited by how far the search looked, and some valid codes do not
contain readable text.

If you already expect a particular text, `reading.verify(text)` returns `"yes"`,
`"no"`, or `"cannot tell"`. If you have hints rather than an expected answer—say,
one to three uppercase letters, or a list of part numbers—use
[boosts](https://dmrs.readthedocs.io/en/latest/boosts.html). A hint can help
distinguish answers, but a wrong assumption can favor the wrong one.

## Learn more

- [Searching](https://dmrs.readthedocs.io/en/latest/searching.html): place the grid and interpret the border report.
- [Decoding](https://dmrs.readthedocs.io/en/latest/decode.html): inspect multiple possibilities.
- [Verifying](https://dmrs.readthedocs.io/en/latest/verify.html): check an expected text: yes, no, or cannot tell.
- [How it works](https://dmrs.readthedocs.io/en/latest/how-it-works.html): the code layout, Reed-Solomon,
  soft evidence, and the decoder's search.
- [Occlusion and wrong squares](https://dmrs.readthedocs.io/en/latest/occlusion.html): what hidden and misleading evidence do.
- [Nats](https://dmrs.readthedocs.io/en/latest/nats.html): confidence, margins, and the cost of a search.
- [Boosts](https://dmrs.readthedocs.io/en/latest/boosts.html): use what you know about the code.
- [Benchmarks](https://dmrs.readthedocs.io/en/latest/benchmarks.html): measured time and recovery on synthetic views,
  not guarantees for photographs.

## Development

Install the test and documentation tools in the same environment:

```sh
python -m pip install -e '.[test,image,docs]'
python -m pytest -m 'not benchmark'
cargo test --manifest-path rust/Cargo.toml
sphinx-autobuild docs /tmp/dmrs-docs/html --port 8000
```

The documentation server runs at <http://localhost:8000>. Timing workloads live in
`benchmarks/`; run them on an idle benchmark machine, not alongside other work.
Generated logs and local documentation backups are not tracked.

## Python-free mobile decoding

The optional Rust `mobile` and `jni` features decode signed evidence or a supplied
image quad without Python. They preserve ranked payload/codeword alternatives and
report deadlines, work limits, and candidate caps. The initial mobile scope is
square single-region Data Matrix with ASCII-mode payloads; QR is not implemented.
See [rust/README.md](rust/README.md) for build commands, the cooperative budget
contract, supported limits, and replay tests. Default Python builds are unchanged.

## License

[MIT](https://github.com/backgear/dmrs/blob/main/LICENSE).
