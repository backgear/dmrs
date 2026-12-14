"""How much damage does zxing-cpp tolerate, and how does soft decoding compare?

Grid: damage type x structure (protected / unprotected) x severity x EC level x 12
symbols (versions 1-6, random payloads). Everything is generated in memory from --seed.

Damage types
  flips        independent module flips at rate p
  opaque       1-3 rectangles, covering a fraction of modules, filled black, white or color
  gray         same, filled with one gray level (40-215)
  translucent  same, alpha 0.25-0.85 over black, white, gray or color

Structure
  protected    finders, separators, timing, alignment and format modules are never
               damaged, so failures are Reed-Solomon limits, not lost detection
  unprotected  damage lands anywhere, as in a real scratch

Decoders: zxing normal, zxing is_pure (no detector), and qr_soft on graded luminance
evidence with and without the cover mask. Success means the exact payload text, or for
qr_soft the exact data codewords. Wrong decodes are counted apart from failures.
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

sys.path.insert(0, str(Path(__file__).parent))
import qr_corpus as qc  # noqa: E402
import qr_soft as qs  # noqa: E402

FLIPS = [0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06]
COVER = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.22, 0.28]
TYPES = ["flips", "opaque", "gray", "translucent"]


def one(job):
    i, kind, protect, sev_i, ec, seed = job
    rng = np.random.default_rng([seed, i])
    version = int(rng.integers(1, 7))
    text, black = qc.make_symbol(rng, version, ec)
    size = black.shape[0]
    keep = ~qs.LAYOUTS[version].func if protect else np.ones_like(black)
    cover = np.zeros_like(black)
    flip = np.zeros_like(black)
    fill, alpha = 255, 1.0
    if kind == "flips":
        p = FLIPS[sev_i]
        flip = (rng.random(black.shape) < p) & keep
    else:
        cover = qc.occlude(rng, size, COVER[sev_i]) & keep
        if kind == "opaque":
            _, fill, alpha = qc.pick_fill(rng, "v2")
            while _ in ("gray", "translucent") or _.startswith(("gray", "translucent")):
                _, fill, alpha = qc.pick_fill(rng, "v2")
        elif kind == "gray":
            fill = int(rng.integers(40, 216))
        else:
            while True:
                lab, fill, alpha = qc.pick_fill(rng, "v2")
                if lab.startswith("translucent"):
                    break
    img = qc.render(black ^ flip, cover, fill, alpha)
    zx = {}
    for name, pure in (("zxing", False), ("pure", True)):
        out = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode,
                                     is_pure=pure, try_rotate=False, try_invert=False)
        zx[name] = "none" if not out else ("ok" if out[0].text == text else "wrong")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    c = (4 + np.arange(size)) * 8 + 4
    ev = (127.5 - gray[np.ix_(c, c)]) / 127.5
    want, _, _ = qs.truth_data(version, black)
    row = {"i": i, "kind": kind, "protect": protect, "sev": sev_i, "ec": ec,
           "version": version, "damaged": int((cover | flip).sum()), "size": size, **zx}
    for name, e in (("soft", ev), ("soft_told", np.where(cover, 0.0, ev))):
        for tag, osd in (("", None), ("_osd", (2, ARGS.osd))):
            if osd and not ARGS.osd:
                continue
            res = qs.decode_symbol(version, e, top=4, chase=ARGS.chase, step=2, osd=osd)
            row[name + tag] = "none" if res is None else ("ok" if res[0] == want else "wrong")
    return row


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=12, help="symbols per cell")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--chase", type=int, default=0)
    ap.add_argument("--osd", type=int, default=0, help="OSD information sets (0 = off)")
    ap.add_argument("--kinds", nargs="*", default=TYPES)
    ap.add_argument("--out", type=Path, default=Path.home() / "qr-sweep.jsonl")
    ARGS = ap.parse_args()
    jobs, i = [], 0
    for kind in ARGS.kinds:
        for protect in (True, False):
            for s in range(10):
                for ec in "LMQH":
                    for _ in range(ARGS.per):
                        jobs.append((i, kind, protect, s, ec, ARGS.seed))
                        i += 1
    with mp.Pool(initializer=_init, initargs=(ARGS,)) as pool:
        rows = pool.map(one, jobs, chunksize=8)
    with open(ARGS.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {ARGS.out}")


def _init(a):
    global ARGS
    ARGS = a


if __name__ == "__main__":
    main()
