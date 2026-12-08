# dmrs

Read Data Matrix labels partly hidden by a bag, shadow, or damaged print.
`dmrs` uses the visible squares to find possible answers, and tells you when the
image leaves more than one. If you know the label's format or have a list of
possible texts, you can use that information to help the reader.

![A partly covered label, its fitted grid, and the evidence in its squares](https://raw.githubusercontent.com/backgear/dmrs/main/docs/_static/covered-label.png)

This label says **9006**. A conventional barcode detector does not find a symbol
in the photo, but enough evidence remains to read it once the grid is placed.

`dmrs` supports square, single-region ECC200 symbols from **10×10 to 26×26**.
It needs a rough location and square size in pixels; it is not a general barcode
detector that finds every label in an arbitrary photograph.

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

## Read a label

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
Most labels have a full left border; leave out `left_bar=False` for those.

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
- [Boosts](https://dmrs.readthedocs.io/en/latest/boosts.html): use what you know about the label.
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

## License

[MIT](https://github.com/backgear/dmrs/blob/main/LICENSE).
