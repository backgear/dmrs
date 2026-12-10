"""Verdicts of "is this text what the image shows?" on true labels, gray and noise. Run on z0.

    python benchmarks/verify.py [--views 100]

verdict: "no" if the expected text is `margin` nats or more behind the best codeword; "yes" if it is the
only codeword within the margin; otherwise "cannot tell". Gray is all-zero evidence; noise is Gaussian LLRs.
For true labels: digit-pair label, +2.5 black / -3.42 white, top rows hidden, some visible modules wrong.
For gray and noise the expected text is a random digit-pair label unrelated to the image.
"""
import argparse

import numpy as np

from dmrs import spec
from dmrs.regret import bits_of, decode, llr_of, regret_of

ap = argparse.ArgumentParser()
ap.add_argument("--views", type=int, default=100)
a = ap.parse_args()
SP = spec(10)
PAIRS = {8 * i: 1 for i in range(SP.nd)}
rng = np.random.default_rng(0)


def verdict(y, expected, margin=10.0, **kw):
    m, _ = decode(SP, y, 6, margin, 1000, **kw)
    behind = (regret_of(y, bits_of(expected)) - m[0].regret) / 2
    if behind >= margin:
        return "no"
    if len(m) == 1 and m[0].codeword == expected:
        return "yes"
    return "cannot tell"


def label():
    d = [int(x) for x in rng.integers(130, 230, SP.nd)]
    return tuple(d + SP.parity(d))


def grid(cw):
    g = SP.border()
    for r, c, v in SP.residual:
        g[r, c] = bool(v)
    for k, b in enumerate(cw):
        for i in range(8):
            r, c = SP.cells[k, i]
            g[r, c] = (b >> (7 - i)) & 1
    return g


print("| Code | View | yes | no | cannot tell |\n| --- | --- | ---: | ---: | ---: |")
for name, kw in (("plain", {}), ("digit pairs known", {"known": PAIRS})):
    rows = []
    for cover, wrong in ((0, 0), (0.3, 1), (0.3, 4), (0.5, 1), (0.7, 1)):
        c = {"yes": 0, "no": 0, "cannot tell": 0}
        for _ in range(a.views):
            e = label()
            v = np.where(grid(e), 2.5, -3.42)
            v[:round(cover * 10)] = 0
            y = llr_of(SP, v)
            if wrong:
                y[rng.choice(np.flatnonzero(y), wrong, replace=False)] *= -1
            c[verdict(y, e, **kw)] += 1
        rows.append((f"true label, {int(cover * 100)}% cover, {wrong} wrong", c))
    for what, sd in (("gray (no evidence)", 0), ("noise, sd 1", 1), ("noise, sd 3", 3)):
        c = {"yes": 0, "no": 0, "cannot tell": 0}
        for _ in range(a.views):
            y = np.zeros(64) if sd == 0 else -rng.normal(0, sd, 64)  # negated to keep the published views
            c[verdict(y, label(), **kw)] += 1
        rows.append((what + ", unrelated text", c))
    for what, c in rows:
        print(f"| {name} | {what} | {c['yes']} | {c['no']} | {c['cannot tell']} |", flush=True)
