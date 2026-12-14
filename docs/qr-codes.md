# QR Codes

`dmrs` reads Data Matrix, not QR. This page asks what its ideas would buy on QR: how much
damage a code can take, and what decoding from evidence adds. The limits are arithmetic;
the last section tests one photograph.

## Same code, different shape

A QR code protects its bytes with [Reed-Solomon](reed-solomon.md) over `GF(256)`, as Data
Matrix does. Four things differ:

- **The printer chooses the parity.** Levels L, M, Q and H correct about 7, 15, 25 and
  30 percent of bytes, at twice that in parity (20 to 64 percent of a version 4 symbol).
- **Blocks are interleaved.** Data Matrix up to 26×26 is one block; version 4 at level H
  is four, so a damaged patch spreads over all of them. Every block must decode.
- **Bytes are 2×4 stripes**, not [scattered](dm-codes.md#codeword-placement).
- **The format bits are a tiny second code:** 15 bits, stored twice, 32 valid values.

## Three kinds of damage

These curves are exact for a decoder that corrects up to its guarantee,
`2 * errors + erasures <= parity_bytes`; they are not benchmarks. A block has `n` bytes,
`e` of them parity.

- **Flipped modules**, each wrong with probability *p*. A byte is wrong if any of its eight
  modules is, `q = 1 - (1 - p)^8` (one byte in thirteen at 1% flips), and a block decodes
  while at most `e // 2` bytes are wrong.
- **Scattered cover**, each module covered independently. A reader that knows the cover
  has erasures and decodes while at most `e` bytes are lost; one that does not sees
  covered modules wrong half the time, the flips curve at half the cover. They nearly
  agree: knowing helps little when every lost byte is a different one.
- **One covered patch** removes whole bytes, the same fraction from each block. A block
  decodes while that fraction is at most `e / n` (knows) or `e // 2 / n` (does not): a
  step, since the model ignores edge bytes a patch half-covers.

![Recovery probability against damage for a version 4 QR code, three kinds of damage, four levels](_static/qr-recovery.svg)

## The same damage at the bit level

A byte decoder charges a whole byte for one damaged module, but the code is also linear
over bits ([see](reed-solomon.md)), so a bit decoder charges one bit. For long blocks,
flips are recoverable only while `1 - H(p) > R` (`R` is data bits over codeword bits, `H`
the binary entropy) and erasures only while the covered fraction is below `1 - R`. The
curves use the finite-length approximation for blocks of 200 to 700 bits.

![Recovery probability for a version 4 QR code seen by a bit-level decoder: flips, scattered cover, and Gaussian noise](_static/qr-recovery-bits.svg)

Under noise (±1 plus Gaussian σ, version 4, level Q), success falls through 50% at σ of
0.55 for a hard-decision byte decoder, 0.81 for bits on thresholded modules, and 0.98
keeping the real value (soft evidence adds 17 to 23 percent in σ across levels).

These bound the best decoder; the native search here stops at a fixed number of patterns.

## Where the limits sit

Tolerance for damage on a version 4 (33×33) symbol: the fraction of modules at which
success falls through 50%.

| Level | Flipped, byte decoder | Flipped, bit decoder | Erased, byte decoder | Erased, bit decoder |
| --- | ---: | ---: | ---: | ---: |
| L | 1.4% | 3.1% | 2.8% | 20% |
| M | 2.2% | 6.8% | 5.0% | 35% |
| Q | 3.3% | 11.7% | 8.1% | 51% |
| H | 3.6% | 16.2% | 9.8% | 61% |

"Erased" means scattered modules that the reader knows are covered. One solid patch is
different: it removes whole bytes, so a byte decoder survives 20, 36, 52 and 64% at L to H,
and a bit decoder gains nothing. The bit columns bound the best decoder, not the search here.

<details>
<summary>Versions 1 to 6, including patches the reader does not know about</summary>

A patch erases whole bytes, so its limits equal capacity.

| Version | Level | Blocks | Data / parity bytes | Flips, byte decoder | Flips, any decoder | Patch, knows | Patch, does not | Scattered, knows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (21×21) | L | 1 | 19 / 7 | 1.9% | 4.6% | 26.9% | 11.5% | 4.2% |
| 1 (21×21) | M | 1 | 16 / 10 | 3.0% | 7.5% | 38.5% | 19.2% | 6.3% |
| 1 (21×21) | Q | 1 | 13 / 13 | 3.6% | 11.0% | 50.0% | 23.1% | 8.7% |
| 1 (21×21) | H | 1 | 9 / 17 | 4.9% | 16.8% | 65.4% | 30.8% | 13.0% |
| 2 (25×25) | L | 1 | 34 / 10 | 1.7% | 3.7% | 22.7% | 11.4% | 3.4% |
| 2 (25×25) | M | 1 | 28 / 16 | 2.7% | 6.9% | 36.4% | 18.2% | 5.7% |
| 2 (25×25) | Q | 1 | 22 / 22 | 3.7% | 11.0% | 50.0% | 25.0% | 8.6% |
| 2 (25×25) | H | 1 | 16 / 28 | 4.9% | 16.1% | 63.6% | 31.8% | 12.2% |
| 3 (29×29) | L | 1 | 55 / 15 | 1.4% | 3.4% | 21.4% | 10.0% | 3.1% |
| 3 (29×29) | M | 1 | 44 / 26 | 2.7% | 7.1% | 37.1% | 18.6% | 5.8% |
| 3 (29×29) | Q | 2 | 34 / 36 | 3.3% | 11.5% | 51.4% | 25.7% | 7.9% |
| 3 (29×29) | H | 2 | 26 / 44 | 4.2% | 15.8% | 62.9% | 31.4% | 10.7% |
| 4 (33×33) | L | 1 | 80 / 20 | 1.4% | 3.1% | 20.0% | 10.0% | 2.8% |
| 4 (33×33) | M | 2 | 64 / 36 | 2.2% | 6.8% | 36.0% | 18.0% | 5.0% |
| 4 (33×33) | Q | 2 | 48 / 52 | 3.3% | 11.7% | 52.0% | 26.0% | 8.1% |
| 4 (33×33) | H | 4 | 36 / 64 | 3.6% | 16.2% | 64.0% | 32.0% | 9.8% |
| 5 (37×37) | L | 1 | 108 / 26 | 1.3% | 3.0% | 19.4% | 9.7% | 2.7% |
| 5 (37×37) | M | 2 | 86 / 48 | 2.2% | 6.8% | 35.8% | 17.9% | 5.0% |
| 5 (37×37) | Q | 4 | 62 / 72 | 3.0% | 12.3% | 52.9% | 26.5% | 7.5% |
| 5 (37×37) | H | 4 | 46 / 88 | 3.8% | 17.0% | 64.7% | 32.4% | 10.4% |
| 6 (41×41) | L | 2 | 136 / 36 | 1.2% | 3.3% | 20.9% | 10.5% | 2.6% |
| 6 (41×41) | M | 4 | 108 / 64 | 1.9% | 7.2% | 37.2% | 18.6% | 4.6% |
| 6 (41×41) | Q | 4 | 76 / 96 | 3.2% | 13.0% | 55.8% | 27.9% | 8.2% |
| 6 (41×41) | H | 4 | 60 / 112 | 3.9% | 16.7% | 65.1% | 32.6% | 10.5% |

</details>

## A damaged label

```{image} _static/qr-photo-warp.svg
:alt: A photographed QR code warped onto its fitted module grid
:width: 100%
```

A phone reads this product-box code. The photo has a washed-out patch near the bottom and
halftone printing, so modules are not clean black or white; shrinking averages the
halftone, so a reader's scale changes whether it succeeds.

The grid is fitted only to modules the standard fixes (finders, timing, alignment), so it
cannot reward an accidental fit of the text. It also settles the size: only version 11
(61×61) puts them where the photo has them (11 of 423 disagree, against 56 for 10 and 70
for 12).

```{image} _static/qr-photo-evidence.svg
:alt: Signed evidence per module; orange outlines mark confident modules the decoded symbol disagrees with
:width: 100%
```

```{image} _static/qr-layout.svg
:alt: Layout of a version 11 QR code at level H: fixed patterns in black and white, and each data and parity byte tinted and outlined
:width: 100%
```

The format bits give level H and mask 2, with the next-best word 10 modules worse. That is
11 blocks of 12 or 13 data and 24 parity bytes, so each corrects 12 wrong bytes. The 204
confident modules that disagree with the decoded symbol gather in the washed-out patch.
Interleaving spread it over all 11 blocks, which needed 8, 8, 9, 11, 11, 10, 12, 12, 12,
10 and 11 byte repairs: three at the limit.

The result is a 133-byte JSON string containing the GTIN and serial printed beside the
code, which were not used to choose it. barhopper returns it character for character. The
text is not shown.

| This code | Count | Share |
| --- | ---: | ---: |
| Fixed-pattern modules that agree with the standard | 412 of 423 | 97% |
| Codeword modules whose evidence sign matches the decoded symbol | 2,965 of 3,232 | 92% |
| Bytes with at least one wrong module | 114 of 404 | 28% |
| Worst block, in wrong bytes against the 12 it can correct | 12 | at its limit |
| Modules with weak evidence | 181 of 3,721 | 5% |

| Reader | Input | Reads it? |
| --- | --- | --- |
| `zxing-cpp` | the full 4080-pixel photo | no: checksum failures only |
| `zxing-cpp`, fixed-threshold binarizer | photo shrunk to 960 or 2400 pixels wide | yes |
| `zxing-cpp`, fixed-threshold binarizer | photo shrunk to 640, 1280 or 1600 pixels wide | no |
| `zxing-cpp`, pure mode (no detector) | our rectified grid, thresholded to black and white | yes |
| barhopper (the phone's decoder) | the full 4080-pixel photo | found, not read |
| barhopper | a 1280-pixel preview | yes |
| soft decoder from `benchmarks/qr_soft.py` (not in `dmrs`, which reads Data Matrix) | our rectified evidence | yes, and one code only |

"One code only": nothing else within 80 evidence units passes the acceptance bound (units
not calibrated, lists capped at 20), so unique under that bound, not proven. Every reader
that succeeds returns the same string.

### Why it was readable, and how much room is left

The 267 wrong modules form one patch that packs 2.3 of them into each byte it hits: 114
wrong bytes. At random positions they would hit about 202, about 18 per block against 12
correctable, and in 4,000 random placements the byte decoder never succeeded.
Interleaving spread the patch evenly, so all 11 blocks passed.

To measure room, flip extra random codeword modules (sign flipped, confidence kept); 24
trials each:

| Extra flipped modules | Byte decoder | Byte decoder, weak bytes as erasures | Bit repair, hard decisions | Bit repair, soft evidence |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 24 of 24 | 24 of 24 | 0 of 24 | 24 of 24 |
| about 15 (0.5%) | 1 of 24 | 22 of 24 | 0 of 24 | 24 of 24 |
| about 31 (1%) | 0 of 24 | 10 of 24 | 0 of 24 | 20 of 24 |
| about 47 (1.5%) | 0 of 24 | 2 of 24 | 0 of 24 | 13 of 24 |
| about 64 (2%) | 0 of 24 | 0 of 24 | 0 of 24 | 7 of 24 |
| about 95 (3%) | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |

- **Byte decoder:** none.
- **With weak bytes as erasures** (evidence below 0.25; an error costs two parity units, an
  erasure one): 4 of 24 units spare in the worst block; half the trials fail at about 30
  extra wrong modules.
- **Bit repair, soft evidence:** about 50 extra, 19 percent over the 267 already wrong.
- **Bit repair, hard decisions:** none with this search. Thresholded modules tie, so it
  flips an arbitrary information set, which holds about 8 of each block's roughly 24 wrong
  bits. That is the search's limit: the capacity bound here is 16.8% wrong modules, twice
  the 8.3% observed.

Success means the best answer is the true symbol. Every soft-evidence success was also the
only list entry, and every failure was no answer, never a wrong one.

Thresholding the same rectified evidence for `zxing-cpp` in pure mode gives the same
string, so the full frame failed at placing and binarizing the grid. The photo cannot show
soft evidence beating hard decisions: three blocks were at their limit, not past it.

## What this leaves out

- **Structure.** The model damages only codeword modules. Real damage also hits finders,
  timing and format bits: in `benchmarks/qr_sweep.py`, zxing-cpp's 50% point fell from
  about 1 to 4% flips to about 0.4 to 1% once those were not spared.
- **A fit is not a reading.** A valid codeword need not be the printed one, as for
  [Data Matrix](dm-codes.md); the caution applies per block. The limits table covers
  versions 1 to 6; the photo is version 11.

The figures and the limits table come from `tools/make_qr_recovery_figure.py` and
`tools/make_qr_photo_figure.py`.
