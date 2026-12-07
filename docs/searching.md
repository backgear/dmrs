# Searching

Give `dmrs.locate` a photo, the symbol size, and a rough center and module size in
pixels. It tries nearby positions, sizes, and turns, using the fixed border pattern
to find a fit. It returns a `Place`.

Constructing a `Place` is fairly expensive. This is the image-processing stage:
probabilistic soft matching decides how likely each square is to be black or
white, and which patches carry no usable evidence. The search uses that evidence
to decide where the grid fits the image.

Once you have a `Place`, `place.weights()` gives you a grid of modules with those
confidence values, ready to [decode](decode.md). Decoding works from that evidence;
it does not search the photo again.

`place.border` reports how many border squares agree with the pattern, how many
are hidden, and how many disagree. Check `place.border.worth_decoding` before
trying to read the contents. A border fit tells you where to look, not what the
label says.
