# DM Codes

A Data Matrix symbol stores bytes in black and white squares called **modules**.
Some modules tell a reader where the grid is; the rest carry encoded data and
error correction. Finding the grid and recovering the bytes are different jobs.

`dmrs` supports square, single-region [ECC200](https://en.wikipedia.org/wiki/Data_Matrix#Data_Matrix_ECC_200) symbols from 10×10 through 26×26.
It does not implement rectangular symbols, larger multi-region layouts, or every
Data Matrix text encoding mode. Its text encoder and interpreter use ASCII mode,
including the two-digits-per-byte shortcut.

## Start with a 10×10 symbol

The left and bottom borders are solid black. The top and right borders alternate
black and white. Together they supply a known pattern for position, pitch, and
orientation. They do not tell us what the code says.

Inside that border, the 8×8 region holds 64 bits: eight bytes, called **codewords**
in Data Matrix terminology. Three bytes hold data and five hold Reed-Solomon
parity. Here, a *complete codeword* in decoder discussions means the whole valid
sequence of data and parity bytes, not just one of those eight bytes.

The bits of a byte are scattered through the region by the [ECC200 placement
rules](https://github.com/zxing/zxing/blob/361a5f091ce45655be4ec7ffbadb33985be2938c/core/src/main/java/com/google/zxing/datamatrix/encoder/DefaultPlacement.java); they are not printed as a horizontal run of eight modules. Hiding one row
therefore damages parts of several bytes.

(codeword-placement)=
![Codeword placement in a 10×10 symbol: each byte's eight modules, tinted and outlined](_static/placement-10x10.svg)

Most bytes sit in an L-shaped block of eight modules, the "utah" shape: a row of two
over two rows of three. A byte that runs off one edge of the region wraps to the
opposite edge, so d0, d2, p0, and p3 above are each split in two.

For comparison, here is the smallest QR code, version 1 at level M, drawn with the
same module size. It is 21 modules on a side instead of 10, so it covers about 4.4
times the area when both are printed with the same module pitch. It also holds more:
16 data and 10 parity bytes against 3 and 5. Much of the rest goes to the three
finder squares, the timing lines, and the format bits.

![Codeword placement in a 21×21 version 1 QR code, at the same module size](_static/placement-qr-21x21.svg)

The figures omit the blank margin a printed symbol needs: one module on each side for
Data Matrix and four for QR. With margins the squares are 12 and 29 modules wide.

## Encoding

```python
from dmrs import spec

sp = spec(10)
data = sp.data_codewords("9006")
codeword = sp.codewords("9006")
assert data == [220, 136, 129]
assert codeword == data + sp.parity(data)
assert sp.symbol("9006").shape == (10, 10)
```

ASCII mode packs `90` as `130 + 90 = 220` and `06` as `130 + 6 = 136`.
The third data byte, 129, starts padding.[^pairs] The five parity bytes ([Reed-Solomon](reed-solomon.md), actually) are determined
by those three bytes; they do not add five more bytes of payload.

[^pairs]: The ASCII encoding rules pack two adjacent digits into one byte, so `9006`
    takes two bytes, not four, and the third is left over for padding. Three bytes
    therefore hold up to six digits (`123456` is 142, 164, 186), or one letter and
    four digits (`A1234` is 66, 142, 164). A letter, or an unpaired last digit,
    costs a whole byte.

## Symbol sizes

More modules provide room for both more data and more parity. ECC200 lists only
these square sizes up to 26×26; there is no 11×11 or 13×13, and `spec()` rejects
any other size:

| Symbol | Data bytes | Parity bytes | Encoded bits |
| --- | ---: | ---: | ---: |
| 10×10 | 3 | 5 | 64 |
| 12×12 | 5 | 7 | 96 |
| 14×14 | 8 | 10 | 144 |
| 16×16 | 12 | 12 | 192 |
| 18×18 | 18 | 14 | 256 |
| 20×20 | 22 | 18 | 320 |
| 22×22 | 30 | 20 | 400 |
| 24×24 | 36 | 24 | 480 |
| 26×26 | 44 | 28 | 576 |
| *QR 21×21 (version 1, level M)* | *16* | *10* | *only 208* |

Some layouts leave fixed interior modules after the codeword bits are placed: the
12×12, 16×16, 20×20, and 24×24 each have four. Like the border, those fixed
modules are not extra payload.

The bits spent on the border are the cost of making the code easy to find, much as
the three finder squares are on a QR code. In a 10×10 symbol, 36 of the 100 modules
are border and carry no data; at 26×26 it is 100 of 676. A Data Matrix is therefore
less data-dense than an idealized code where every module could be spent on bytes,
but its solid L and alternating edges give position, pitch, and orientation from a
small, known pattern. That pattern is also what `dmrs` scores to place a grid on a
covered code.

A larger code can carry more data, but its unconstrained decoder also has more free
data bits to search.

The caller supplies the size, and it is used twice. Placement needs it to know which
border to look for: how long the solid L is and how many times the far edges
alternate.[^corners] Decoding gets it because the size *is* the data shape: it fixes
how many data and parity bytes there are, where each of their bits sits, and which
Reed-Solomon code checks them. A 12×12 view read as a 10×10 is not a noisy 10×10; it
is a different, garbage code. `dmrs` does not discover the size by trying every
layout and keeping whichever text looks best, because each extra layout is another
chance for an accidental fit.

[^corners]: A solid edge says where its line is, but not where along that line the
    grid sits. An alternating edge does: each visible black-white pair fixes the
    module pitch and the grid's phase along that edge, so an open stretch of it
    places the grid even when the corners are covered. A hidden border module scores
    zero rather than counting against a placement, so the score needs only the
    modules that can be seen. The pattern repeats every two modules, so one stretch
    alone leaves shifts of two modules open; the rest of the visible border, such as
    the solid L, decides between them.

## Three views of the same square

Keep these representations separate:

- **Printed symbol:** a hard grid, where `True` means black.
- **Sampled evidence:** a signed grid, positive for black, negative for white,
  and zero when neither color has usable support.
- **Decoded answer:** one complete valid sequence of bytes consistent enough
  with that evidence to remain in the returned list.

Decoding may infer hidden modules from the code's constraints. That does not
make those modules observed. [Nats](nats.md) distinguishes the payload capacity
from the strength of the evidence, and [Reed-Solomon](reed-solomon.md) explains
how the parity constrains the missing bits.
