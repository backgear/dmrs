# Decoding

Once the grid is placed, `place.decode()` compares possible codes with the visible
squares. It returns the best answers and the gaps between them, measured in
[nats](nats.md). A clear image may leave one answer; a covered image may leave
several that it cannot tell apart.

If you are not confident what you are looking at but have hints—a format, a list
of possible labels, or some known digits—see [boosts](boosts.md).

## More than one possible answer

The reader does not have to choose a single answer. `reading.matches` lists the
possibilities in decreasing probability: best first, then answers that fit less
well. By default, it returns those less than 10 nats behind the best, within the
search limits. Tied answers stay tied; their order is not evidence for one over
another. If you use [boosts](boosts.md), the order includes those preferences too.

![30% cover with one wrong square, and with four](_static/cover-wrong.svg)

Gray squares are hidden; red outlines mark squares giving the wrong evidence.
The bars show possible answers, with the true one in green. A shorter bar means a
better fit, and the dashed line marks the 10-nat window. With one wrong square
(left), only the true answer is close enough to return. With four (right), several
answers fit well enough. Each row adds a different assumption about the label;
knowing it contains digit pairs removes some of the alternatives.

![50% and 70% cover, one wrong square each](_static/cover-levels.svg)

With more hidden, many answers fit equally well. At 70% cover, these lists reach
the 1,000-answer limit. Picking the first would hide the ambiguity, not resolve it.

### Print the possibilities

This example reads the opening photograph and prints up to five answers. The gap
is measured from the best answer, so the first is always at zero. It is not a
percentage probability.

```python
import cv2
import dmrs

image = cv2.imread("docs/_static/label-f.png")
place = dmrs.locate(image, size=10, center=(164, 99), module_px=10.5, left_bar=False)
reading = place.decode()

print(f"Possibilities: {len(reading.matches)}; capped: {reading.capped}")
if reading.matches:
    best_rank = reading.matches[0].rank
    for candidate in reading.matches[:5]:
        text = reading.spec.text_of(list(candidate.codeword[:reading.spec.nd]))
        label = repr(text) if text is not None else f"bytes {candidate.codeword[:reading.spec.nd]}"
        gap = (candidate.rank - best_rank) / 2
        print(f"{label}: {gap:.2f} nats behind best")
```

For this photograph:

```text
Possibilities: 1; capped: False
'9006': 0.00 nats behind best
```

A more damaged view can print several lines, as the diagrams show. A gap of 2 nats
means the best answer is about 7.4 times as likely as that alternative under the
reader's model. It does not give the best answer's probability against all the
alternatives together.

`reading.unique` means there is exactly one answer and the list was not capped.
`reading.capped` means the return limit cut the list short: there are more
possibilities than it shows. Even a unique result is limited by how far the search
looked, and the bytes need not be valid text.

## Bound the work and interpret the result

`place.decode()` accepts the options of `dmrs.regret.decode`:

| Option | Default | Job |
| --- | ---: | --- |
| `margin` | 10.0 | Keep answers within this many nats of the best found |
| `max_order` | 6 | Change at most this many most-reliable basis bits |
| `limit` | 1,000 | Return at most this many complete codewords |
| `threads` | 1 | Native decoder worker threads |

`margin=None` instead returns the best `limit` candidates reached, regardless
of their gaps. Smaller order or margin can reduce runtime, but narrows the
search; it does not increase confidence in the first answer. Decoding has no
deadline. The deadline accepted by `locate` only budgets placement.

`reading.examined` counts the search patterns examined. `candidate.regret`
is twice the image disagreement cost in nats; `candidate.rank` also includes
any boosts. The [LLR Regret](llr-regret.md) page explains those units and why
search order is not a count of damaged modules.

If you have an expected text, [Verifying](verify.md) explains how to ask whether
the evidence supports it without treating a guess as an observation.
