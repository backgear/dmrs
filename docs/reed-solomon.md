# Reed-Solomon

A partly hidden code can still be read because the printed bytes are not free to
vary independently. ECC200 adds Reed-Solomon parity: change the data, and many
parity bits change too. The visible squares can therefore rule out a data value
whose own squares are hidden, when its parity contradicts what is in view.

## Background

A 10×10 symbol stores three data bytes and five parity bytes. For each possible
three-byte payload there is exactly one corresponding parity sequence.

```python
from dmrs import spec

sp = spec(10)
data = sp.data_codewords("9006")
assert len(data) == 3
assert len(sp.parity(data)) == 5
assert sp.codewords("9006") == data + sp.parity(data)
```

The standard way of doing this uses arithmetic over `GF(256)`: each field
element is a byte, addition is XOR, and multiplication follows the ECC200 field
rules. This is not ordinary integer arithmetic modulo 256. Within the supported
symbol sizes, the data and parity form one Reed-Solomon block.

Change one data byte of `9006`, from 136 to 137, and all five parity bytes
change as well, so the two valid sequences differ in six bytes. That is the
smallest gap Reed-Solomon allows: any two valid sequences differ in at least one
more byte than there are parity bytes. Coding theory calls the number of
differing bytes the distance. A **bounded-distance decoder** corrects any
received sequence that is less than half that smallest distance from a valid one
(here, at most two wrong bytes), and gives up on anything farther away. Inside
that radius the answer is unique and guaranteed; outside it the decoder reports
failure, or occasionally returns the wrong valid sequence.

## Errors and erasures are different

The bound above counts wrong bytes whose positions the decoder must find. An
**erasure** is a byte the decoder already knows is missing, so it only has to
fill it in, at half the cost. With both, the guarantee is
`2 * errors + erasures <= parity_bytes`. Five parity bytes permit two errors,
five erasures, or one error and three erasures.

That does not say a 10×10 code can tolerate only five hidden squares, nor that
five hidden rows are guaranteed recoverable. A byte occupies eight
{ref}`scattered module positions <codeword-placement>`. Covering part of several
bytes is different from losing whole bytes, and a soft gray module is not a
definite byte error.

`dmrs` retains that finer evidence instead of first forcing all eight modules
into a hard byte. The likelihood search can return candidates outside the usual
bounded-distance radius, but its order limit is a different bound—not a stronger
unconditional correction guarantee.

## The same code is linear over bits

Addition in `GF(256)` is XOR, which treats each bit independently. Multiplying
by a fixed byte does mix the eight bits of a byte, but always by the same 8×8
bit matrix, so it is linear over XOR too. Every parity byte is a sum of such
products, so Reed-Solomon is linear over bits as well: the complete encoded bit
sequence is a binary linear function of the data bits. The cost is size. Three
data bytes become 24 data bits, and a 10×10 symbol has a 24×64 binary generator
matrix.

An observed bit supplies one constraint on those 24 free bits. Enough
**independent, correct** constraints determine the payload even if many other
bits are hidden. Merely counting visible modules is not enough: some constraints
may be dependent, and a confidently wrong observation can point to the wrong
payload.

The [LLR-regret search](llr-regret.md) chooses a reliable independent basis,
re-encodes proposals, and scores them against every observed encoded bit. Border
modules are not part of that generator matrix; they are used to place the grid.
[Bits or Bytes](bits-or-bytes.md) has test images that separate bit decoders from
byte decoders.

## What parity cannot recover

If two valid complete codes agree on every module with nonzero evidence, the
image cannot distinguish them. More search can expose the tie but cannot choose
the truth. A format rule or a list of known texts may help, but those are extra
assumptions: see [Boosts](boosts.md).

Likewise, a mathematically valid codeword does not prove that the grid was placed
correctly or that its data is supported text. Preserve the border report, the
sampled evidence, and the alternative answers when inspecting a read.
