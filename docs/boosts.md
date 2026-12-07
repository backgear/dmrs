# Help the reader with what you know

Suppose a bag hides half a label. Several texts may fit the visible squares equally
well. Looking harder at the same photo cannot separate them, but knowing that the
label contains one to three uppercase letters—or comes from a list of part
numbers—may help.

A **boost** gives an answer credit for fitting what you know. The reader measures
that credit in [nats](nats.md), the same unit it uses for the evidence in the photo.
If an answer gets an 8-nat boost, it can disagree with the photo by 8 nats more and
still tie an answer with no boost. This changes which answers the reader returns,
not just their order after the search.

There are two choices. If you are certain about a property, make it a rule: fix
bits with `known=` and the reader will never return an answer that breaks it.
This also makes the search smaller and faster. If the property is only usually
true, use a boost instead. You can give credit to particular data-byte values with
`codeword_boost`, or write a function with `final` that gives credit to a whole text,
for example when it appears in your list.

Either way, the reader is relying on your assumption. A wrong rule excludes the
true label altogether; a wrong preference can put another answer ahead of it.
A large gap after boosting means the photo **and your assumption** favor that answer,
not that the photo alone proves it.

You can also discard answers after reading them. That is simpler, but it only
works on the returned list. By default, the reader keeps at most 1,000 answers.
When that many fit within the margin, the image usually leaves very little to
distinguish them, and almost all must be wrong. Filtering that list cannot recover
the true answer if it was left out. A boost lets your hints influence which
answers make the list in the first place.

## Known bits (a rule)

Suppose a 10×10 label is exactly three uppercase letters. In ASCII mode, `A` to
`Z` are stored as bytes 66 to 91. All those bytes start with the bits `010`.
The decoder can fix those bits and search only the rest:

```python
sp = place.decode().spec
assert sp.nd == 3                         # a 10×10 symbol has three data bytes
known = {8 * i + bit: value
         for i in range(sp.nd)
         for bit, value in enumerate((0, 1, 0))}
letter_reading = place.decode(known=known)
```

This fixes nine of the 24 data bits, making the search smaller. It does not
restrict the remaining values to letters: a few other bytes also start with
`010`. It is a partial rule, not a complete format check.

This example requires **exactly three** letters. Shorter text needs padding bytes,
which do not share those fixed bits. For one to three letters, use the whole-text
check below instead. `known` cannot be combined with a table or `final` yet.

## Per-byte table

`codeword_boost` is a table of shape `(sp.nd, 256)`, or `f(index, byte)`. Entry
`table[i, v]` is the boost, in nats, for data byte `i` having value `v`; the total is
the sum over data bytes. It is a sum of separate byte preferences, not a joint prior.
The values are encoded data bytes, not characters: in ASCII mode, uppercase
letters `A` to `Z` are bytes 66 to 91. Shorter labels also need padding, so a
whole-text check is simpler for the one-to-three-letter example.

## Whole-text callback

`final(text)` receives the decoded ASCII-mode text, and returns nats. If the bytes
are not valid text, it is not called and the boost is 0. Use a deterministic
callback; results are cached. `max_final_boost` (at least 0) bounds what it can
return: with it, the decoder widens its window by `2 * max_final_boost` and stops;
without it, the decoder scores every pattern the order allows.

For example, give an 8-nat preference to texts of one to three uppercase letters:

```python
import re

format_ok = re.compile(r"[A-Z]{1,3}").fullmatch
letter_reading = place.decode(
    final=lambda text: 8.0 if format_ok(text) else 0.0,
    max_final_boost=8.0,
)
```

The 8 nats is an example preference, not a calibrated value. Texts outside the
format can still win if they fit the image much better. A boost shared by all
matching texts cannot tell those texts apart.

## Filter a returned list

A postfilter removes entries and does not boost:

```python
import re

format_ok = re.compile(r"[A-Z]{1,3}").fullmatch
sp = reading.spec
shortlist = [(c.regret, t) for c in reading.matches
             if (t := sp.text_of(list(c.codeword[:sp.nd]))) is not None and format_ok(t)]
```

It keeps raw regrets and the existing order. It can leave nothing even when the right
text sits just outside the list, and a single survivor does not mean it led the
rejected words. A format and a printed list make different assumptions: to make either
affect which codewords survive, express it as a `final` boost.

## Measured

These measurements used digit labels, not the uppercase-letter example above.
Synthetic views, 50 per row, hidden rows plus wrong modules, order 2, with a table
of +8 for digit pairs and +4 for single digits (boost of −10 for unsupported bytes):

| Size | Text | Hidden rows | Wrong modules | Truth first without | Truth first with | Rescued | Spoiled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | `900612` | 5 | 2 | 21 | 42 | 21 | 0 |
| 12 | `9006123456` | 6 | 1 | 32 | 49 | 17 | 0 |
| 16 | `900690069006900690069006` | 7 | 2 | 23 | 50 | 27 | 0 |

No acceptance rule is applied and the boost spoiled none; that is not a false-accept
guarantee on real photographs. A boost does not widen the flip patterns the order
allows.
