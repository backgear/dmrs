"""Build a synthetic corrupted-QR corpus and record what zxing-cpp decodes.

Each sample is a random QR (version 1-6, EC level L/M/Q/H, random payload) with one
corruption recipe applied in module space, then rendered at 8 px/module with a 4-module
quiet zone. Recipes:

  noise   independent module flips at rate p (0 to 0.05; 0 to 0.02 when mixed)
  occlude 1-3 rectangles covering a target fraction of modules (0 to 0.30; 0 to 0.15 when mixed), filled
          white, black or mid-gray (128, the "unknown" case)
  mixed   both

zxing is run twice: normally (detector + decoder), and with is_pure=True, which skips
detection and so isolates format-info and Reed-Solomon decoding. A gap between the two
means the damage broke finding the symbol rather than correcting it.

Files in --out: images/NNNN.png, truth.npz (module matrices), index.jsonl (recipe,
damage counts, zxing outcomes). Reproducible from --seed.
"""

import argparse
import json
import string
import time
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

PX, QUIET = 8, 4
EC = ["L", "M", "Q", "H"]
# Data bytes capacity (byte mode) for version x level, versions 1..6.
BYTES = {1: (17, 14, 11, 7), 2: (32, 26, 20, 14), 3: (53, 42, 32, 24),
         4: (78, 62, 46, 34), 5: (106, 84, 60, 44), 6: (134, 106, 74, 58)}


def make_symbol(rng, version, ec):
    cap = BYTES[version][EC.index(ec)]
    n = max(1, int(cap * rng.uniform(0.5, 0.9)))
    text = "".join(rng.choice(list(string.ascii_letters + string.digits), n))
    b = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.QRCode,
                                ec_level=ec, version=version)
    black = np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0
    assert b.text == text
    return text, black


def occlude(rng, size, frac):
    """Return a boolean cover mask of about `frac` of the modules, from 1-3 rectangles."""
    cover = np.zeros((size, size), bool)
    k = int(rng.integers(1, 4))
    for _ in range(k):
        area = frac * size * size / k
        aspect = np.exp(rng.uniform(-0.7, 0.7))
        h = int(np.clip(round(np.sqrt(area * aspect)), 1, size))
        w = int(np.clip(round(area / h), 1, size))
        r = int(rng.integers(0, size - h + 1))
        c = int(rng.integers(0, size - w + 1))
        cover[r:r + h, c:c + w] = True
    return cover


def render(black, cover, fill, alpha=1.0):
    """Draw modules as 8 px squares; covered modules blend toward `fill`.

    `fill` is a gray level (int) or a BGR triple; alpha 1 is opaque, less is
    semitransparent, so the symbol shows through at (1 - alpha) contrast.
    """
    base = np.where(black, 0.0, 255.0)[..., None] * np.ones(3)
    f = np.broadcast_to(np.asarray(fill, float), (3,))
    img = np.where(cover[..., None], alpha * f + (1 - alpha) * base, base)
    img = np.kron(img, np.ones((PX, PX, 1)))
    img = np.rint(img).astype(np.uint8)
    return np.pad(img, ((QUIET * PX,) * 2, (QUIET * PX,) * 2, (0, 0)), constant_values=255)


def pick_fill(rng, damage):
    """Return (label, fill, alpha). v1 keeps the original black/white/128 opaque fills."""
    if damage == "v1":
        g = int(rng.choice([0, 128, 255]))
        return f"gray{g}", g, 1.0
    kind = str(rng.choice(["black", "white", "gray", "color", "translucent"]))
    colors = {"black": 0, "white": 255}
    if kind in colors:
        return kind, colors[kind], 1.0
    if kind == "gray":
        g = int(rng.integers(40, 216))
        return f"gray{g}", g, 1.0
    if kind == "color":
        bgr = [int(x) for x in rng.integers(0, 256, 3)]
        return "color", bgr, 1.0
    base = rng.choice(["black", "white", "gray", "color"])
    f = (0 if base == "black" else 255 if base == "white" else int(rng.integers(40, 216))
         if base == "gray" else [int(x) for x in rng.integers(0, 256, 3)])
    a = round(float(rng.uniform(0.25, 0.85)), 3)
    return f"translucent-{base}", f, a


def run_zxing(img, pure):
    t = time.perf_counter()
    out = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode,
                                 is_pure=pure, try_rotate=False, try_invert=False)
    return (out[0].text if out else None), 1000 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", type=Path, default=Path.home() / "qr-corpus")
    ap.add_argument("--damage", choices=["v1", "v2"], default="v1",
                    help="v2 adds gray levels, color and semitransparent occluders")
    args = ap.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    truth, rows = {}, []
    for i in range(args.n):
        version = int(rng.integers(1, 7))
        ec = EC[i % 4]  # balanced across levels
        kind = ("noise", "occlude", "mixed")[int(rng.integers(0, 3))]
        text, black = make_symbol(rng, version, ec)
        size = black.shape[0]
        p = float(rng.uniform(0, 0.05 if kind == 'noise' else 0.02)) if kind != "occlude" else 0.0
        frac = float(rng.uniform(0, 0.30 if kind == 'occlude' else 0.15)) if kind != "noise" else 0.0
        cover = occlude(rng, size, frac) if frac > 0 else np.zeros_like(black)
        label, fill, alpha = pick_fill(rng, args.damage)
        flip = (rng.random(black.shape) < p) & ~cover
        seen = black ^ flip
        img = render(seen, cover, fill, alpha)
        name = f"{i:04d}"
        cv2.imwrite(str(args.out / "images" / f"{name}.png"), img)
        truth[name] = black
        truth[name + "_cover"] = cover
        got, ms = run_zxing(img, False)
        got_pure, ms_pure = run_zxing(img, True)
        rows.append({
            "id": name, "version": version, "size": size, "ec": ec, "kind": kind,
            "text": text, "flip_rate": round(p, 4), "flips": int(flip.sum()),
            "cover_frac": round(float(cover.mean()), 4), "fill": label, "alpha": alpha,
            "covered": int(cover.sum()),
            "zxing": got, "zxing_ok": got == text, "zxing_ms": round(ms, 3),
            "pure": got_pure, "pure_ok": got_pure == text,
        })
    np.savez_compressed(args.out / "truth.npz", **truth)
    with open(args.out / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} samples to {args.out}")


if __name__ == "__main__":
    main()
