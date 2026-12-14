# Bits or Bytes

Flip one square in each of three bytes of a 10×10 Data Matrix and ZXing cannot
read it. Flip all sixteen squares of two bytes and it can. `dmrs` does the
opposite. Both read the same Reed-Solomon code; they differ in what they count as
one mistake.

| 3 wrong squares | 16 wrong squares |
| :---: | :---: |
| ![dm-spread-03](_static/demo-codes/dm-spread-03.png) | ![dm-packed-02](_static/demo-codes/dm-packed-02.png) |
| ZXing: nothing. `dmrs`: `S03` | ZXing: `P02`. `dmrs`: no unique answer |

The images on this page probe that difference and a few others: damaged fixed
patterns, painted-over squares, and odd shapes. Point a phone at any of them. Each
one says something different, so the text on the phone names the image it read.
Click an image for its full size.

## Two ways to count

A conventional decoder works in `GF(256)`: one symbol is one byte. It turns every
square black or white, groups them into bytes, and corrects up to half as many
wrong bytes as there are parity bytes. A byte with one wrong square costs the same
as a byte with eight. A 10×10 symbol has five parity bytes, so the limit is two.

The same code is [linear over `GF(2)`](reed-solomon.md#the-same-code-is-linear-over-bits),
one symbol per square. `dmrs` searches for the codeword that disagrees least with
the squares, weighted by how sure it is of each. Comparing all 2^24 codewords of
the 10×10 shows that any two differ in at least 11 squares. So with five or fewer
wrong squares, wherever they fall, the true codeword is the nearest one.

The price is the packed case. In `P02` the truth is 16 squares from what is
printed, and 210 other codewords are closer than that. A reader that counts
squares cannot get it right however long it searches. A reader that counts bytes
sees two mistakes and fixes both.

`dmrs` counts squares because of what it is for. Its input is a graded opinion on
each square, not a byte, and a shadow or bag edge leaves
[parts of many bytes](dm-codes.md#codeword-placement) doubtful. Forcing those into
bytes first throws away the grading. A solid, confident blot over whole bytes is
the case it gives up, so run a conventional reader first and `dmrs` on what it
misses.

## Which one is a reader?

*Spread* images flip one square in each of several bytes. *Packed* images flip all
eight squares of each damaged byte. A byte-counting reader stops at the same number
of bytes in both columns.

In the tables, `n/10` is how many of ten renderings (two sizes, five turns) read
correctly. ZXing reads 9/10 of the clean Data Matrix, so treat 9 as full marks
there. For `dmrs`, *grid* and *phase* are the two
[`locate` strategies](searching.md), given the rough center and square size of the
saved image; *known* samples the true grid, to separate finding the code from
reading it. `no` means no unique, correct answer. No reader returned a wrong text
for any image here.

### Data Matrix, 10×10

| Image | Change | zxing | grid | phase | known |
| --- | --- | ---: | ---: | ---: | ---: |
| ![dm-clean](_static/demo-codes/dm-clean.png){width=170px} | `OK0`: undamaged control | 9/10 | yes | yes | yes |
| ![dm-spread-02](_static/demo-codes/dm-spread-02.png){width=170px} | `S02`: 2 bytes, 1 module each | 9/10 | yes | yes | yes |
| ![dm-spread-03](_static/demo-codes/dm-spread-03.png){width=170px} | `S03`: 3 bytes, 1 module each | 0/10 | yes | yes | yes |
| ![dm-spread-04](_static/demo-codes/dm-spread-04.png){width=170px} | `S04`: 4 bytes, 1 module each | 0/10 | yes | yes | yes |
| ![dm-spread-05](_static/demo-codes/dm-spread-05.png){width=170px} | `S05`: 5 bytes, 1 module each | 0/10 | yes | yes | yes |
| ![dm-spread-06](_static/demo-codes/dm-spread-06.png){width=170px} | `S06`: 6 bytes, 1 module each | 0/10 | yes | yes | yes |
| ![dm-packed-02](_static/demo-codes/dm-packed-02.png){width=170px} | `P02`: 2 bytes, all 8 modules | 9/10 | no | no | no |
| ![dm-packed-03](_static/demo-codes/dm-packed-03.png){width=170px} | `P03`: 3 bytes, all 8 modules | 0/10 | no | no | no |

### QR, version 1-M

Both QR readers count bytes. They correct five of ten parity bytes' worth, one more
than the standard's table allows for this symbol (it holds two parity bytes back
against misreads).

| Image | Change | zxing | OpenCV |
| --- | --- | ---: | ---: |
| ![qr-clean](_static/demo-codes/qr-clean.png){width=170px} | `OK0`: undamaged control | 10/10 | 10/10 |
| ![qr-spread-04](_static/demo-codes/qr-spread-04.png){width=170px} | `S04`: 4 bytes, 1 module each | 10/10 | 10/10 |
| ![qr-spread-05](_static/demo-codes/qr-spread-05.png){width=170px} | `S05`: 5 bytes, 1 module each | 10/10 | 10/10 |
| ![qr-spread-06](_static/demo-codes/qr-spread-06.png){width=170px} | `S06`: 6 bytes, 1 module each | 0/10 | 0/10 |
| ![qr-spread-08](_static/demo-codes/qr-spread-08.png){width=170px} | `S08`: 8 bytes, 1 module each | 0/10 | 0/10 |
| ![qr-spread-10](_static/demo-codes/qr-spread-10.png){width=170px} | `S10`: 10 bytes, 1 module each | 0/10 | 0/10 |
| ![qr-spread-14](_static/demo-codes/qr-spread-14.png){width=170px} | `S14`: 14 bytes, 1 module each | 0/10 | 0/10 |
| ![qr-packed-04](_static/demo-codes/qr-packed-04.png){width=170px} | `P04`: 4 bytes, all 8 modules | 10/10 | 10/10 |
| ![qr-packed-05](_static/demo-codes/qr-packed-05.png){width=170px} | `P05`: 5 bytes, all 8 modules | 10/10 | 10/10 |
| ![qr-packed-06](_static/demo-codes/qr-packed-06.png){width=170px} | `P06`: 6 bytes, all 8 modules | 0/10 | 0/10 |

## Wrong squares or missing squares

A byte the decoder knows is missing is an *erasure*, and costs
[half as much](reed-solomon.md#errors-and-erasures-are-different) as a wrong one.
Five parity bytes could fill five erasures. To get that, a reader must find the
code and then decide that some squares are neither black nor white.

ZXing and OpenCV do not. Painting whole bytes gray or red stops them at the same
count as flipping them.

| Image | Change | zxing | grid | phase | known |
| --- | --- | ---: | ---: | ---: | ---: |
| ![dm-gray-02](_static/demo-codes/dm-gray-02.png){width=170px} | `G02`: 2 bytes painted gray | 9/10 | yes | yes | yes |
| ![dm-red-02](_static/demo-codes/dm-red-02.png){width=170px} | `R02`: 2 bytes painted red | 9/10 | yes | yes | yes |
| ![dm-gray-03](_static/demo-codes/dm-gray-03.png){width=170px} | `G03`: 3 bytes painted gray | 0/10 | yes | yes | yes |
| ![dm-red-03](_static/demo-codes/dm-red-03.png){width=170px} | `R03`: 3 bytes painted red | 0/10 | no | no | no |

`dmrs` has no erasure flag either, but its evidence is graded. Mid-gray comes out
as weak white (at most 0.6 nats, against 2.4 and up for a clean square), which
barely counts. Red comes out as confident black. Telling it to ignore color sets
those squares to zero, and `R03` then reads:

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/demo-codes/dm-red-03.png")
middle = image.shape[0] / 2
place = dmrs.locate(image, size=10, center=(middle, middle), module_px=12,
                    maps={"chroma_max": 28})
assert place.decode().text == "R03"
```

| Image | Change | zxing | OpenCV |
| --- | --- | ---: | ---: |
| ![qr-gray-05](_static/demo-codes/qr-gray-05.png){width=170px} | `G05`: 5 bytes painted gray | 10/10 | 10/10 |
| ![qr-red-05](_static/demo-codes/qr-red-05.png){width=170px} | `R05`: 5 bytes painted red | 10/10 | 10/10 |
| ![qr-gray-06](_static/demo-codes/qr-gray-06.png){width=170px} | `G06`: 6 bytes painted gray | 0/10 | 0/10 |
| ![qr-red-06](_static/demo-codes/qr-red-06.png){width=170px} | `R06`: 6 bytes painted red | 0/10 | 0/10 |

The other way to lose a square is off the edge of the photo. ZXing does not treat
that as an erasure: it gives up. With a data corner turned downward and the image
cropped from below, both symbologies still read with 0.4 of a square cut past that
corner. Data Matrix fails by 0.6 and QR by 0.9, about where the center of the corner
square leaves the image. `tools/make_demo_codes.py --check` reruns this.

## Damaged fixed patterns

These leave every data and parity byte correct. What fails is finding the code.

### Data Matrix

ZXing is touchy about both the solid L and the alternating clock edges. `dmrs`
scores the border as a whole, but it has been told where to look, so this is not a
like-for-like comparison.

| Image | Change | zxing | grid | phase | known |
| --- | --- | ---: | ---: | ---: | ---: |
| ![dm-l-1](_static/demo-codes/dm-l-1.png){width=170px} | `F00`: 1 module missing from the left bar | 8/10 | yes | yes | yes |
| ![dm-l-2](_static/demo-codes/dm-l-2.png){width=170px} | `F01`: 2 separate gaps in the left bar | 0/10 | yes | yes | yes |
| ![dm-l-4](_static/demo-codes/dm-l-4.png){width=170px} | `F02`: 4 separate gaps, left and bottom | 0/10 | yes | yes | yes |
| ![dm-l-gap](_static/demo-codes/dm-l-gap.png){width=170px} | `F03`: one gap 4 modules long | 8/10 | yes | yes | yes |
| ![dm-l-corner](_static/demo-codes/dm-l-corner.png){width=170px} | `F05`: the corner of the L missing | 1/10 | yes | yes | yes |
| ![dm-l-left-gone](_static/demo-codes/dm-l-left-gone.png){width=170px} | `F04`: left bar gone, bottom corner kept | 0/10 | no | no | yes |
| ![dm-clock-1](_static/demo-codes/dm-clock-1.png){width=170px} | `F06`: 1 module wrong on the top clock edge | 3/10 | yes | yes | yes |
| ![dm-clock-2](_static/demo-codes/dm-clock-2.png){width=170px} | `F07`: 1 wrong on each clock edge | 1/10 | yes | yes | yes |
| ![dm-clock-4](_static/demo-codes/dm-clock-4.png){width=170px} | `F08`: 2 wrong on each clock edge | 0/10 | yes | yes | yes |
| ![dm-clock-solid](_static/demo-codes/dm-clock-solid.png){width=170px} | `F09`: both clock edges solid black | 0/10 | no | yes | yes |
| ![dm-clock-gone](_static/demo-codes/dm-clock-gone.png){width=170px} | `F10`: both clock edges white | 0/10 | no | no | yes |

### QR

ZXing reads with no timing lines at all, but one wrong square in the middle of one
finder stops it. OpenCV is the reverse on timing.

| Image | Change | zxing | OpenCV |
| --- | --- | ---: | ---: |
| ![qr-timing-1](_static/demo-codes/qr-timing-1.png){width=170px} | `F00`: 1 timing module wrong | 10/10 | 0/10 |
| ![qr-timing-3](_static/demo-codes/qr-timing-3.png){width=170px} | `F01`: 3 timing modules wrong | 10/10 | 0/10 |
| ![qr-timing-solid](_static/demo-codes/qr-timing-solid.png){width=170px} | `F02`: both timing lines solid black | 10/10 | 0/10 |
| ![qr-timing-gone](_static/demo-codes/qr-timing-gone.png){width=170px} | `F03`: both timing lines white | 10/10 | 0/10 |
| ![qr-finder-core-1](_static/demo-codes/qr-finder-core-1.png){width=170px} | `F04`: white dot in one finder center | 0/10 | 0/10 |
| ![qr-finder-core-gone](_static/demo-codes/qr-finder-core-gone.png){width=170px} | `F05`: one finder center white | 0/10 | 0/10 |
| ![qr-finder-ring-2](_static/demo-codes/qr-finder-ring-2.png){width=170px} | `F06`: 2 nicks in one finder ring | 0/10 | 0/10 |
| ![qr-finder-ring-gone](_static/demo-codes/qr-finder-ring-gone.png){width=170px} | `F07`: one finder ring white | 0/10 | 0/10 |
| ![qr-finder-one-gone](_static/demo-codes/qr-finder-one-gone.png){width=170px} | `F08`: one finder entirely white | 0/10 | 0/10 |
| ![qr-finder-all-nicked](_static/demo-codes/qr-finder-all-nicked.png){width=170px} | `F09`: 1 module nicked from each ring | 0/10 | 8/10 |

## Other finder shapes

A QR reader looks for a line crossing dark, light, dark, light, dark in the ratio
1:1:3:1:1. Any shape nested inside itself about one point keeps that ratio on every
line through the point, so circles are not special. ZXing reads hexagons and
squares turned 45° as readily. Triangles work only marginally, and only with the
centroid where the finder's center belongs: the reader takes the grid's position
from that point. OpenCV is much stricter.

| Image | Change | zxing | OpenCV |
| --- | --- | ---: | ---: |
| ![qr-finder-rounded](_static/demo-codes/qr-finder-rounded.png){width=170px} | `ROU`: rounded squares | 10/10 | 4/10 |
| ![qr-finder-circle](_static/demo-codes/qr-finder-circle.png){width=170px} | `CIR`: circles | 10/10 | 0/10 |
| ![qr-finder-octagon](_static/demo-codes/qr-finder-octagon.png){width=170px} | `OCT`: octagons | 10/10 | 0/10 |
| ![qr-finder-hexagon](_static/demo-codes/qr-finder-hexagon.png){width=170px} | `HEX`: hexagons | 10/10 | 0/10 |
| ![qr-finder-diamond](_static/demo-codes/qr-finder-diamond.png){width=170px} | `DIA`: squares turned 45° | 10/10 | 0/10 |
| ![qr-finder-triangle](_static/demo-codes/qr-finder-triangle.png){width=170px} | `TRI`: triangles, centroid on the finder center | 2/10 | 0/10 |
| ![qr-finder-triangle-boxed](_static/demo-codes/qr-finder-triangle-boxed.png){width=170px} | `TRB`: triangles fitted inside the 7×7 box | 0/10 | 0/10 |

## Other square shapes

A reader samples near the center of each square. Shrink it, grow it, or reshape it,
and the sample is right as long as the center keeps its color and the neighbors
stay out of it. Finding the code is what suffers.

### Data Matrix

Shapes break up the solid L, which ZXing needs. `dmrs` can read nearly all of these
from the true grid, but with circles, hexagons, or diamonds both strategies fail:
the shared first step estimates the code's turn from edge directions, and gets
about 45° on an upright code. *Phase* fails where *grid* succeeds only at 155%. The
crescent leaves the center white, and nothing reads it.

| Image | Change | zxing | grid | phase | known |
| --- | --- | ---: | ---: | ---: | ---: |
| ![dm-module-square-50](_static/demo-codes/dm-module-square-50.png){width=170px} | `Q50`: squares, 50% | 0/10 | yes | yes | yes |
| ![dm-module-square-70](_static/demo-codes/dm-module-square-70.png){width=170px} | `Q70`: squares, 70% | 0/10 | yes | yes | yes |
| ![dm-module-square-130](_static/demo-codes/dm-module-square-130.png){width=170px} | `Q30`: squares, 130% | 10/10 | yes | yes | yes |
| ![dm-module-square-155](_static/demo-codes/dm-module-square-155.png){width=170px} | `Q55`: squares, 155% | 3/10 | yes | no | yes |
| ![dm-module-circle-60](_static/demo-codes/dm-module-circle-60.png){width=170px} | `C60`: circles, 60% | 0/10 | no | no | yes |
| ![dm-module-circle-90](_static/demo-codes/dm-module-circle-90.png){width=170px} | `C90`: circles, 90% | 4/10 | no | no | yes |
| ![dm-module-hexagon-100](_static/demo-codes/dm-module-hexagon-100.png){width=170px} | `H00`: hexagons | 4/10 | no | no | yes |
| ![dm-module-diamond-100](_static/demo-codes/dm-module-diamond-100.png){width=170px} | `D00`: diamonds | 7/10 | no | no | yes |
| ![dm-module-diamond-135](_static/demo-codes/dm-module-diamond-135.png){width=170px} | `D35`: diamonds, 135% | 5/10 | no | no | yes |
| ![dm-module-triangle-100](_static/demo-codes/dm-module-triangle-100.png){width=170px} | `T00`: triangles | 1/10 | yes | yes | yes |
| ![dm-module-triangle-135](_static/demo-codes/dm-module-triangle-135.png){width=170px} | `T35`: triangles, 135% | 2/10 | yes | yes | yes |
| ![dm-module-gibbous-100](_static/demo-codes/dm-module-gibbous-100.png){width=170px} | `GIB`: gibbous moons (center black) | 0/10 | yes | yes | yes |
| ![dm-module-moon-100](_static/demo-codes/dm-module-moon-100.png){width=170px} | `MON`: crescent moons (center white) | 0/10 | no | no | no |

### QR

Finders stay square here, and ZXing and OpenCV read most shapes.

| Image | Change | zxing | OpenCV |
| --- | --- | ---: | ---: |
| ![qr-module-square-50](_static/demo-codes/qr-module-square-50.png){width=170px} | `Q50`: squares, 50% | 10/10 | 5/10 |
| ![qr-module-square-70](_static/demo-codes/qr-module-square-70.png){width=170px} | `Q70`: squares, 70% | 10/10 | 10/10 |
| ![qr-module-square-130](_static/demo-codes/qr-module-square-130.png){width=170px} | `Q30`: squares, 130% | 10/10 | 10/10 |
| ![qr-module-square-155](_static/demo-codes/qr-module-square-155.png){width=170px} | `Q55`: squares, 155% | 10/10 | 0/10 |
| ![qr-module-circle-60](_static/demo-codes/qr-module-circle-60.png){width=170px} | `C60`: circles, 60% | 10/10 | 10/10 |
| ![qr-module-circle-90](_static/demo-codes/qr-module-circle-90.png){width=170px} | `C90`: circles, 90% | 10/10 | 10/10 |
| ![qr-module-hexagon-100](_static/demo-codes/qr-module-hexagon-100.png){width=170px} | `H00`: hexagons | 10/10 | 10/10 |
| ![qr-module-diamond-100](_static/demo-codes/qr-module-diamond-100.png){width=170px} | `D00`: diamonds | 10/10 | 10/10 |
| ![qr-module-diamond-135](_static/demo-codes/qr-module-diamond-135.png){width=170px} | `D35`: diamonds, 135% | 10/10 | 10/10 |
| ![qr-module-triangle-100](_static/demo-codes/qr-module-triangle-100.png){width=170px} | `T00`: triangles | 10/10 | 10/10 |
| ![qr-module-triangle-135](_static/demo-codes/qr-module-triangle-135.png){width=170px} | `T35`: triangles, 135% | 10/10 | 10/10 |
| ![qr-module-gibbous-100](_static/demo-codes/qr-module-gibbous-100.png){width=170px} | `GIB`: gibbous moons (center black) | 10/10 | 10/10 |
| ![qr-module-moon-100](_static/demo-codes/qr-module-moon-100.png){width=170px} | `MON`: crescent moons (center white) | 1/10 | 10/10 |

## One phone

Motorola's camera app (`com.motorola.camera.Camera` 9.1.31.20, Android), scanning
live. Its APK bundles Google's ML Kit barcode scanning, whose native library is
`libbarhopper_v3.so`, and a detector class named `MLKitBarcodeDetector`. The ZXing
classes in it cover only QR codes, so ML Kit is what reads Data Matrix here. That
library is closed source, so how it corrects errors is inferred from the results below.

| Image | Result |
| --- | --- |
| `dm-spread-03` | read (reported as `503`, taken to be `S03`) |
| `dm-spread-04`, `-05`, `-06` | no read |
| `dm-packed-02` | read |
| `dm-gray-03` | read |

Failing `S04` while reading `P02` points to a byte-counting decoder. Reading `S03`
and `G03` is more than one clean pass of such a decoder can do. A likely reason,
not yet tested, is that a live scan tries many frames, and in some frame noise
moves one square back to the right color, leaving two wrong bytes. Scanning a saved
image, which gives the reader one frame, would test this.

## Reproducing

```sh
uv run python tools/make_demo_codes.py --check
```

This rewrites the images in `docs/_static/demo-codes/` and prints the table values,
measured with zxing-cpp 3.2.1 and OpenCV 5.1.0. They are clean synthetic images: a
photograph of a screen or a print adds blur, glare, and perspective, and a phone's
reader may be neither of these two.
