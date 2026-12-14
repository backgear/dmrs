# How it Works

A covered code leaves two different problems: finding the grid, and deciding
which valid codes fit the evidence at that grid. `dmrs` keeps those decisions
separate. The fixed border helps place the squares; soft evidence and the error
correction code help read their contents.

These pages follow the information from the printed symbol to the decoder:

```{toctree}
:maxdepth: 1
:titlesonly:

DM Codes <dm-codes>
QR Codes <qr-codes>
Nats <nats>
Soft Matching <soft-matching>
Boundary Steps <steps>
Occlusion <occlusion>
LLR Regret <llr-regret>
Reed-Solomon <reed-solomon>
Bits or Bytes <bits-or-bytes>
```

For the photo interface rather than the underlying model, start with
[Locating Codes](searching.md).
