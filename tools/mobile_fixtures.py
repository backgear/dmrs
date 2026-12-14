"""Record Python ECC200 placement/generator vectors for the Python-free reader."""
from pathlib import Path
import argparse
import json

import numpy as np
from dmrs.generic import SIZES, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--android-fixtures", type=Path)
    args = parser.parse_args()
    vectors = []
    symbols = []
    for n in SIZES:
        sp = spec(n)
        vectors.append(dict(
            size=n, cells=sp.cells.reshape(-1, 2).tolist(),
            generator_codewords=np.packbits(sp.generator_bits, axis=1).tolist(),
            codewords=sp.codewords("hi!"),
            evidence=np.where(sp.symbol("hi!"), 4., -4.).ravel().tolist(),
        ))
        for text in ("hi!", "0012" if n == 10 else "D0001"):
            symbols.append(dict(size=n, text=text, rows=[
                "".join("1" if v else "0" for v in row) for row in sp.symbol(text)
            ]))
    target = Path(__file__).resolve().parents[1] / "rust/tests/fixtures/mobile.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(vectors, separators=(",", ":")) + "\n")
    if args.android_fixtures:
        args.android_fixtures.parent.mkdir(parents=True, exist_ok=True)
        args.android_fixtures.write_text(json.dumps(symbols, indent=2) + "\n")


if __name__ == "__main__":
    main()
