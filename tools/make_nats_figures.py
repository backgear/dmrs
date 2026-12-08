"""Draw a half-observed symbol and the decoder's actual alternatives.

    uv run python tools/make_nats_figures.py

No text-format filter or boost is applied. Clean candidate symbols are drawn
from the returned data/parity bytes, including candidates that are not text.
"""

from html import escape
from pathlib import Path

import numpy as np

from dmrs import spec
from dmrs.regret import decode, llr_of

ROOT = Path(__file__).resolve().parents[1]
SP = spec(10)


def example():
    truth = SP.symbol("9006")
    weights = np.where(truth, -3., 3.)
    weights[1:9, 5:9] = 0.
    matches, examined = decode(SP, llr_of(SP, weights), max_order=6, margin=10., limit=1000)
    return truth, weights, matches, examined


def minimal_examples():
    """Retain 24 independent observations from the left half, then remove one."""
    truth = SP.symbol("9006")
    pivots, selected = {}, []
    for r in range(1, 9):
        for c in range(1, 5):
            k, b = np.argwhere(np.all(SP.cells == (r, c), axis=2))[0]
            column = SP.generator_bits[:, 8*k+b].copy()
            for pivot, row in sorted(pivots.items()):
                if column[pivot]:
                    column ^= row
            if column.any():
                pivots[int(np.flatnonzero(column)[0])] = column
                selected.append((r, c))
    assert len(selected) == 24
    examples = []
    for count in (24, 23):
        weights = np.zeros((10, 10))
        rr, cc = np.array(selected[:count]).T
        weights[rr, cc] = np.where(truth[rr, cc], -3., 3.)
        matches, examined = decode(SP, llr_of(SP, weights), max_order=6, margin=10., limit=5000)
        examples.append((count, weights, matches, examined))
    return examples


def grid(codeword):
    """Draw exactly the returned bytes, without a text round trip."""
    assert list(codeword[SP.nd:]) == SP.parity(list(codeword[:SP.nd]))
    symbol = SP.border()
    for r, c, value in SP.residual:
        symbol[r, c] = bool(value)
    for k, byte in enumerate(codeword):
        for b, (r, c) in enumerate(SP.cells[k]):
            symbol[r, c] = bool((byte >> (7-b)) & 1)
    return symbol


def draw(symbol, x, y, cell, hidden=None):
    parts = []
    for r in range(SP.size):
        for c in range(SP.size):
            color = "#c7c7c7" if hidden is not None and hidden[r, c] else ("#171717" if symbol[r, c] else "white")
            parts.append(f'<rect x="{x+c*cell}" y="{y+r*cell}" width="{cell}" height="{cell}" '
                         f'fill="{color}" stroke="#888" stroke-width="0.45"/>')
    return parts


def label(text, x, y, size=14):
    return f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}" fill="#333">{escape(text)}</text>'


def save(path, width, height, title, parts):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif" role="img">',
           f'<title>{escape(title)}</title>', f'<rect width="{width}" height="{height}" fill="white"/>',
           *parts, '</svg>']
    path.write_text("\n".join(svg) + "\n")


def main():
    truth, weights, matches, examined = example()
    assets = ROOT / "docs" / "_static"
    parts = draw(truth, 40, 24, 24, hidden=weights == 0)
    parts.append(label("Left half observed; right half unknown", 160, 292, 13))
    save(assets / "nats-half-observed.svg", 320, 320,
         "9006 with only the left half of its interior observed", parts)

    parts = []
    for i, candidate in enumerate(matches[:4]):
        symbol = grid(candidate.codeword)
        x = 20 + i*170
        parts.extend(draw(symbol, x, 20, 14))
        text = SP.text_of(list(candidate.codeword[:SP.nd]))
        if text is None:
            parts.append(label("Not ASCII-mode text", x+70, 185, 12))
            data = " ".join(f"{b:02X}" for b in candidate.codeword[:SP.nd])
            parts.append(label(f"data: {data}", x+70, 205, 12))
        else:
            parts.append(label(repr(text), x+70, 185))
        loss = (candidate.rank - matches[0].rank) / 2
        mismatches = int(((symbol != truth) & (weights != 0)).sum())
        parts.append(label(f"{loss:g} nats behind best", x+70, 227, 12))
        parts.append(label(f"{mismatches} visible differences", x+70, 247, 12))
        print(f"{i}: text={text!r}; data={candidate.codeword[:SP.nd]}; "
              f"gap={loss:g} nats; visible differences={mismatches}")
    save(assets / "nats-half-candidates.svg", 700, 270,
         "Four actual decoder candidates for the half-observed 9006 symbol", parts)
    print(f"Returned {len(matches)} candidates; capped={matches.capped}; examined={examined}")
    for count, _, candidates, examined in minimal_examples():
        best = [c for c in candidates if abs(c.regret - candidates[0].regret) < 1e-8]
        texts = [SP.text_of(list(c.codeword[:SP.nd])) for c in best]
        print(f"{count} independent observations: {len(candidates)} candidates; "
              f"capped={candidates.capped}; best={texts!r}; examined={examined}")


if __name__ == "__main__":
    main()
