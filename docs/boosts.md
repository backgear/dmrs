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

Suppose a 10×10 label is exactly three uppercase letters. In ASCII mode, uppercase
letters `A` to `Z` are bytes 66 to 91, and digit pairs `00` to `99` are bytes 130 to
229; `sp.data_codewords(text)` gives the bytes for any text. Every letter byte
starts with the bits `010`. Three letters therefore fix 9 of the 24 data bits,
leaving 15 free. That adds 9 bits back to the budget Reed-Solomon uses: the visible
squares no longer have to pin those bits down, so all their constraints go toward
the 15 that remain. The decoder fixes them and searches only the rest:

```python
sp = place.decode().spec
assert sp.nd == 3                         # a 10×10 symbol has three data bytes
known = {8 * i + bit: value
         for i in range(sp.nd)
         for bit, value in enumerate((0, 1, 0))}
letter_reading = place.decode(known=known)
```

Fixing those bits also makes the search smaller. It does not restrict the remaining
values to letters: a few other bytes also start with `010`. It is a partial rule,
not a complete format check.

This example requires **exactly three** letters. Shorter text needs padding bytes,
which do not share those fixed bits. For one to three letters, use the whole-text
check below instead. `known` cannot be combined with a table or `final` yet.

## Per-byte table

`codeword_boost` is a table of shape `(sp.nd, 256)`, or `f(index, byte)`. Entry
`table[i, v]` is the boost, in nats, for data byte `i` having value `v`; the total
is the sum over data bytes. It is a sum of separate byte preferences.[^joint] The
values are stored data bytes, not characters; `sp.data_codewords(text)` gives them
for any text. Shorter labels also need padding, so a whole-text check is simpler for
the one-to-three-letter example.

[^joint]: This isn't a joint prior: a per-byte table can't express a preference that
    depends on two or more bytes together.

## Whole-text callback

`final(text)` receives the decoded ASCII-mode text, and returns nats. If the bytes
are not valid text, it is not called and the boost is 0. Use a deterministic
callback; results are cached. `max_final_boost` (at least 0) bounds what it can
return. Omitting it is allowed and treated as infinite; specifying it allows the
search to {ref}`terminate earlier <boost-safety-margin>`.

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

## Why not just filter yourself?

The obvious approach is to decode without hints and discard answers that do not
fit the format:

```python
import re

format_ok = re.compile(r"[A-Z]{1,3}").fullmatch
sp = reading.spec
shortlist = [(c.regret, t) for c in reading.matches
             if (t := sp.text_of(list(c.codeword[:sp.nd]))) is not None and format_ok(t)]
```

This looks equivalent to a rule or a boost, but the filter sees only the list the
decoder returned: at most `limit` answers (1,000 by default), and only those within
the margin of the best. Suppose the image is ambiguous enough that 1,000 wrong texts
fit it better than the true one. The list fills with them, `reading.capped` is
set, and the filter rejects every entry. You are left with nothing, and no way to
know what came after: the true text might have been number 1,001, or nowhere at
all.

A single survivor is weak evidence too. It keeps its raw regret and its place in
the list, but it may have trailed many rejected texts that fit the image better,
and the filter does not say by how much.

Known bits and boosts act during the search, so they change which answers make the
list in the first place. Express a fixed format as `known`, byte preferences as a
table, and whole-text formats as `final`.

## Benchmarks

All views here are synthetic: a printed symbol turned into evidence of +3.42 nats
for white and −2.5 for black, then corrupted. **Corrupted** is the share of modules
damaged, a mix of two things: whole rows hidden from the top (zero evidence) and a few
visible modules flipped to the wrong color. `scene` in `benchmarks/boost.py` and
`benchmarks/boost_bounds.py` give the exact mix for each row. There is no image
preparation. Times are decoding alone, on one thread, measured on a 12-core
workstation rather than an idle benchmark machine. Those two scripts regenerate the
tables.

### Does a boost help the right answer win?

Each row decodes 50 views of a digit label twice: without a boost, and with a
per-byte table that gives +8 nats to a digit pair, +4 to a single digit, and −10 to
bytes no label uses. The search tries changing up to two basis bits (order 2) and
keeps only its best answer. Each cell is the share of views whose **top result is
the right text**. **Rescued** is the share where the boost made the top result right
when it was wrong without; **spoiled** is the reverse.

| Size | Text | Corrupted | Top right, no boost | Top right, boosted | Rescued | Spoiled |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | `900612` | 52% | 42% | 84% | 42% | 0% |
| 12 | `9006123456` | 51% | 64% | 98% | 34% | 0% |
| 16 | `900690069006900690069006` | 45% | 46% | 100% | 54% | 0% |

A right top result is not an accepted one: no margin or acceptance rule is applied. The boost spoiled
none here because every label fits the table's assumption; the next table shows what
happens when one does not. A boost reorders what the search finds. It does not let
the search try more flip patterns than the order allows.

### How large should a boost be?

The same views and table, scaled so a digit pair gets 0 to 3 nats in half-nat steps
(single digits and unused bytes scale with it). The last two rows are letter labels,
which the digit table is wrong about. Each cell is the share of views whose top result
is the right text.

| Size | Text | Corrupted | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | `900612` | 52% | 42% | 66% | 72% | 74% | 80% | 80% | 82% |
| 12 | `9006123456` | 51% | 64% | 92% | 98% | 98% | 98% | 98% | 98% |
| 16 | `900690069006900690069006` | 45% | 46% | 92% | 98% | 100% | 100% | 100% | 100% |
| 10 | `ABC` (wrong table) | 52% | 46% | 38% | 26% | 14% | 0% | 0% | 0% |
| 12 | `ABCDE` (wrong table) | 51% | 50% | 54% | 48% | 2% | 0% | 0% | 0% |

On these views the optimal value appears around 1 nat. By then digit labels have
most of the benefit, and past 2 nats little changes; the 8-nat table above does no
better than 3. Going higher is offset by the risk of forcing the decoder to see
numbers where there aren't any. In the 0% entries the letter labels stop resolving:
the table outweighs what the image says, and the top result becomes an invented,
mostly-digit text such as `7317F` or `565667O27`. At 1 nat the true letters still
come out on top in 26% and 48% of views.

The right text also stayed within 10 nats of the top result in at least 96% of views
in every cell. A wrong boost of this size demotes the truth but doesn't remove it
from the returned list. A caller who checks an expected text, or looks past the top
result, would still find it, where specifying known bits would throw away entries
too early.

### What do known bits save?

The `ABC` label at 10×10, 10 views per row, order 6, 10-nat margin, `limit` 1,000,
median of 5 runs per view. Known bits take their true values, three per byte from
the most significant; 9 known bits is the uppercase-letter rule above. **Capped** is
the share of views where more answers fit the margin than the list kept.

| Corrupted | Known bits | Free bits | **Median ms** | Patterns examined | Capped | Top right |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 51% | 0 | 24 | **5.24** | 8562 | 0% | 100% |
| 51% | 3 | 21 | **2.08** | 4600 | 0% | 100% |
| 51% | 6 | 18 | **0.83** | 1904 | 0% | 100% |
| 51% | 9 | 15 | **0.38** | 786 | 0% | 100% |
| 51% | 12 | 12 | **0.22** | 344 | 0% | 100% |
| 51% | 15 | 9 | **0.14** | 130 | 0% | 100% |
| 61% | 0 | 24 | **7.90** | 2446 | 100% | 0% |
| 61% | 3 | 21 | **7.63** | 3542 | 70% | 10% |
| 61% | 6 | 18 | **4.11** | 2934 | 0% | 30% |
| 61% | 9 | 15 | **1.22** | 1317 | 0% | 80% |
| 61% | 12 | 12 | **0.40** | 500 | 0% | 100% |
| 61% | 15 | 9 | **0.17** | 151 | 0% | 100% |

At 51% corrupted, every three known bits roughly halve the time. At 61%, the
unconstrained search fills its list in every view and its top result is never right;
with the letter rule's 9 bits it is right in 80% of views. That is the budget from
[Known bits](#known-bits-a-rule): the visible squares now constrain 15 free bits
instead of 24.

### What does `max_final_boost` save?

The `ABC` views again, with `final` giving 8 nats to one to three uppercase letters,
order 6, 10-nat margin. Without a bound: one run per view. With a bound: median of
5. All settings returned identical lists.

| Corrupted | Seed | **Without (ms)** | **Bound 8 (ms)** | Bound 32 (ms) | Bound 128 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 31% | 0 | **32020.8** | **71.8** | 141.8 | 146.8 |
| 31% | 1 | **31785.9** | **30.3** | 138.9 | 147.0 |
| 31% | 2 | **31318.6** | **66.9** | 146.3 | 153.1 |
| 51% | 0 | **24962.4** | **98.5** | 105.8 | 107.9 |
| 51% | 1 | **24370.6** | **108.7** | 106.8 | 107.8 |
| 51% | 2 | **24296.6** | **98.8** | 105.9 | 107.1 |

Without a bound, the decoder calls `final` in Python on all 190,051 patterns the
order allows, which takes 24 to 32 seconds. A bound equal to what `final` really
returns (8) is 220 to 1,050 times faster. A larger bound is still correct but widens
the window: 32 or 128 costs 2 to 5 times the tight bound at 31% corrupted, and about
the same at 51%. Declare the smallest bound that is true.
