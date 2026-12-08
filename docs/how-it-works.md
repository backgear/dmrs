# How it Works

A covered label leaves two different problems: finding the grid, and deciding
which valid codes fit the evidence at that grid. `dmrs` keeps those decisions
separate. The fixed border helps place the squares; soft evidence and the error
correction code help read their contents.

These pages follow the information from the printed symbol to the decoder:

```{toctree}
:maxdepth: 1
:titlesonly:

DM Codes <dm-codes>
Nats <nats>
Soft Matching <soft-matching>
Occlusion <occlusion>
LLR Regret <llr-regret>
Reed-Solomon <reed-solomon>
```

For the photo interface rather than the underlying model, start with
[Locating Codes](searching.md).
