# Decode

`Place.decode` takes a placed grid's module evidence and returns the valid codewords that explain it
best. Hidden modules have log-odds 0; wrong ones are just evidence that points the
wrong way. The pages after this one explain what comes back and how to read it.

## Call it

```python
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5)
reading = place.decode()           # options below go here: place.decode(margin=6.0)
reading.text                       # best codeword as ASCII-mode text, or None
reading.unique                     # exactly one codeword within the margin, list not capped
reading.capped                     # the list was cut at `limit`: the view does not decide
for candidate in reading.matches:  # best first
    print(candidate.regret / 2, candidate.codeword)
```

`reading.matches` holds every valid codeword within `margin` nats of the best. A list of
one is a clear winner; a longer list is an ambiguity; `capped` means the view does not
decide ([reading the list](nats.md)). To decode evidence you built yourself, see
[the low-level call](internal/regret-osd.md).

## Options

```text
place.decode(max_order=6, margin=10.0, limit=1000, threads=1,
             *, known=None, codeword_boost=None, final=None, max_final_boost=None)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `max_order` | 6 | Most basis flips the search tries. Worst case `C(K, <= max_order)` patterns: 190,051 at 10×10, about 60 ms |
| `margin` | 10.0 | Nats. Return every codeword whose loss is within this of the best. `None`: the best `limit`, whatever their gap |
| `limit` | 1000 | Most codewords kept. If it cut the list, `capped` is true |
| `threads` | 1 | Rayon threads; they help only when thousands of patterns remain |
| `known` | none | `{data-bit index: value}` for bits the label format fixes ([adding nats back](boosts.md)) |
| `codeword_boost`, `final`, `max_final_boost` | none | Nats you add back for what you know about the label ([adding nats back](boosts.md)) |

Lower `margin` or `max_order` to stop sooner. The search has no clock: the cost is
fixed by those two options and by how many bits tie ([nats and margin](nats.md)).

## What comes back

A `Reading` with `matches`, `text`, `unique`, `capped`, `examined` (flip patterns scored),
`spec` and `llr`. Each match unpacks as `(regret, codeword)`: `regret` is twice the loss
in nats, `.rank` the adjusted regret (regret minus twice any boost), lower better, and the
list is sorted by `.rank`. `codeword` is a tuple of byte values, data first and then
parity.

## Limits

- Each pattern flips bits of the most reliable independent 24 (at 10×10), so the
  search reaches only codewords within `max_order` flips of the evidence. A
  codeword that needs more is never listed, however near.
- The list is not an acceptance decision. Check that the bytes decode to text and
  agree with what else you know ([verify](verify.md)).
