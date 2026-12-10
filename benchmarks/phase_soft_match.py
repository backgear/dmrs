"""Compare module evidence from Maps with boundary steps, on synthetic labels with known text.

uv run python benchmarks/phase_soft_match.py --offsets 0,0.15,0.25,0.35
uv run python benchmarks/phase_soft_match.py --faint
uv run python benchmarks/phase_soft_match.py --offsets none --real

Each view is a random-text label rendered at 9 pixels per module with a slight blur and noise, then given
one scene: clean, translucent blue tape, a soft shadow, or an opaque cover. Evidence is read on the true grid
moved by `offset` modules in x and -y, so the tables measure soft matching, not placement. Decoding uses
order 3, a 10-nat margin and a 1,000-answer cap. Evidence time covers preparing Maps or the steps planes and
reading the grid, not decoding. Steps time is the native path; the NumPy reference is timed on the same view
at contrast 2 and must agree with it.
"""

import argparse
from pathlib import Path
import string
import time

import cv2
import numpy as np

import dmrs
from dmrs import spec
from dmrs.regret import decode, llr_of
from dmrs.sampling import Maps
from dmrs import steps
from dmrs.reference.steps import step_evidence as reference_evidence
from dmrs.steps import step_weights

PAPER = np.array([175, 212, 233], np.float32)  # BGR cream
INK = np.array([35, 45, 70], np.float32)  # BGR dark brown
FAINT = PAPER * 0.45 + INK * 0.55
PX = 9.0
TUNED = dict(white_span=9, chroma_max=28.0)
OUTCOMES = ("unique right", "unique wrong", "ambiguous, truth listed", "ambiguous, truth missing")
FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "images" / "blue-tape.png"
TAPE_TEXT = "SNxpTjRh74_001_v"


def render(sym, ink, px=PX, margin=3, blur=0.9):
    """The symbol in ink on paper, drawn 4x larger and area-resampled, then blurred. -> (image, center)."""
    n, s = sym.shape[0], 4
    side = int(round((n + 2 * margin) * px))
    big = np.empty((side * s, side * s, 3), np.float32)
    big[:] = PAPER
    for r in range(n):
        for c in range(n):
            if sym[r, c]:
                y0, y1 = int(round((margin + r) * px * s)), int(round((margin + r + 1) * px * s))
                x0, x1 = int(round((margin + c) * px * s)), int(round((margin + c + 1) * px * s))
                big[y0:y1, x0:x1] = ink
    img = cv2.resize(big, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), blur), (side / 2, side / 2)


def slant_mask(shape, frac, angle_deg, soft, top=True):
    """(H, W, 1) weight: 1 on one side of a slanted line at `frac` of the height, soft over `soft` pixels."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    line = h * frac + (x - w / 2) * np.tan(np.radians(angle_deg))
    d = (line - y) if top else (y - line)
    return np.clip(0.5 + d / max(soft, 1e-3), 0, 1)[..., None]


def tape(img, rng):
    m = slant_mask(img.shape[:2], rng.uniform(0.35, 0.5), rng.uniform(-6, 6), 1.5)
    tint = np.array([0.85, 0.55, 0.12], np.float32)  # transmits blue, absorbs red
    haze = np.array([150, 95, 25], np.float32) * rng.uniform(0.25, 0.45)
    under = cv2.GaussianBlur(img, (0, 0), 1.2) * tint + haze
    return img * (1 - m) + under * m


def shadow(img, rng):
    m = slant_mask(img.shape[:2], rng.uniform(0.4, 0.6), rng.uniform(20, 45), 12, top=False)
    return img * (1 - m * rng.uniform(0.6, 0.75))


def opaque(img, rng):
    m = slant_mask(img.shape[:2], rng.uniform(0.3, 0.4), rng.uniform(-8, 8), 2.0)
    color = rng.uniform(40, 220, 3).astype(np.float32)
    return img * (1 - m) + color * m


SCENES = {"clean": lambda img, rng: img, "blue tape": tape, "shadow": shadow, "opaque cover": opaque}


def finish(img, rng, noise):
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


def grid_view(maps, cx, cy, n):
    cols, rows = np.meshgrid(np.arange(n) - n / 2 + 0.5, np.arange(n) - n / 2 + 0.5)
    return maps.read(np.round(cx + cols * PX).astype(int), np.round(cy + rows * PX).astype(int), PX)


def outcome(sp, view, truth, order):
    m, _ = decode(sp, llr_of(sp, np.ascontiguousarray(view)), order, 10.0, 1000)
    if len(m) == 1 and not m.capped:
        return OUTCOMES[0] if m[0].codeword == truth else OUTCOMES[1]
    return OUTCOMES[2] if any(c.codeword == truth for c in m) else OUTCOMES[3]


def views(size, scene, seeds, faint):
    """Yield (symbol, codewords, image, center) for each seed; the same labels for every method and offset."""
    sp = spec(size)
    alphabet = list(string.ascii_letters + string.digits + "_")
    for seed in range(seeds):
        rng = np.random.default_rng(1000 * size + seed)
        text = "".join(rng.choice(alphabet, max(2, sp.nd - 2)))
        sym = sp.symbol(text)
        img, center = render(sym, FAINT if faint else INK)
        img = finish(SCENES[scene](img, rng), rng, 6.0 if faint else 3.0)
        yield sym, tuple(sp.codewords(text)), img, center


def synthetic(args, contrasts):
    methods = ["maps default", "maps tuned"] + [f"steps {c:g}" for c in contrasts]
    for offset in args.offsets:
        print(f"\n## offset {offset:g} module{', faint print' if args.faint else ''}: "
              f"{args.seeds} labels per row, order {args.order}")
        print("cells: unique right / unique wrong / ambiguous with truth / ambiguous without; "
              "modules: wrong / set aside (interior); ms: evidence per view")
        for size in args.sizes:
            sp = spec(size)
            inner = np.zeros((size, size), bool)
            inner[1:-1, 1:-1] = True
            for scene in SCENES:
                counts = {m: dict.fromkeys(OUTCOMES, 0) for m in methods}
                wrong = dict.fromkeys(methods, 0)
                aside = dict.fromkeys(methods, 0)
                ms = {m: [] for m in methods + ["steps 2 (python)"]}
                for sym, truth, img, (cx, cy) in views(size, scene, args.seeds, args.faint):
                    gx, gy = cx + offset * PX, cy - offset * PX
                    A = np.array([[PX, 0.0, gx], [0.0, PX, gy]])
                    for meth in methods:
                        t0 = time.perf_counter()
                        if meth == "maps default":
                            v = grid_view(Maps(img, PX), gx, gy, size)
                        elif meth == "maps tuned":
                            v = grid_view(Maps(img, PX, **TUNED), gx, gy, size)
                        else:
                            v = step_weights(img, A, size, sp.border(), contrast=float(meth.split()[1]),
                                             chroma_max=TUNED["chroma_max"])
                        ms[meth].append(time.perf_counter() - t0)
                        ok = (v > 0) == ~sym
                        wrong[meth] += int((~ok & (v != 0) & inner).sum())
                        aside[meth] += int(((v == 0) & inner).sum())
                        counts[meth][outcome(sp, v, truth, args.order)] += 1
                        if meth == "steps 2":
                            t0 = time.perf_counter()
                            planes, cover = steps._prepare(img, TUNED["chroma_max"])
                            ref = reference_evidence(np.stack(planes), cover, np.asarray(A, float), size,
                                                     sp.border(), 2.0)[-1]
                            ms["steps 2 (python)"].append(time.perf_counter() - t0)
                            if not ((ref != 0) == (v != 0)).all() or not np.allclose(ref, v, rtol=1e-9, atol=1e-9):
                                raise AssertionError("Rust steps disagree with the reference")
                print(f"\n{size}x{size} {scene}")
                for meth in methods:
                    cells = " / ".join(str(counts[meth][k]) for k in OUTCOMES)
                    print(f"  {meth:14s} {cells:18s} | modules wrong {wrong[meth]:4d} set aside {aside[meth]:5d}"
                          f" | {1e3 * np.median(ms[meth]):6.2f} ms")
                print(f"  {'steps 2 (python)':14s} {'':18s} | {'':33s} | {1e3 * np.median(ms['steps 2 (python)']):6.2f} ms")


def real(order):
    img = cv2.imread(str(FIXTURE))
    place = dmrs.locate(img, 18, (92, 89), 8.7, maps=TUNED, strategy="phase")
    sp = spec(18)
    truth = sp.symbol(TAPE_TEXT)
    codewords = tuple(sp.codewords(TAPE_TEXT))
    inner = np.zeros((18, 18), bool)
    inner[1:-1, 1:-1] = True
    print(f"\n## blue-tape fixture, phase placement, order {order}, 10-nat margin, cap 1000")
    print("evidence | data modules unknown | wrong | within 10 nats | truth listed")
    rows = [("maps (tuned)", {}), *((f"steps, contrast {c:g}", dict(evidence="steps", contrast=c))
                                   for c in (1.0, 2.0, 4.0, 6.0))]
    for name, kw in rows:
        w = place.weights(**kw)
        reading = place.decode(**kw, max_order=order, margin=10.0, limit=1000)
        listed = any(c.codeword == codewords for c in reading.matches)
        print(f"{name} | {int(((w == 0) & inner).sum())} | {int(((w != 0) & ((w > 0) == truth) & inner).sum())}"
              f" | {len(reading.matches)}{' (capped)' if reading.matches.capped else ''} | {listed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--sizes", default="14,18")
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--offsets", default="0", help="grid errors in modules, comma-separated, or 'none'")
    ap.add_argument("--contrasts", default="1,2,4,6")
    ap.add_argument("--faint", action="store_true", help="ink at 55%% contrast and twice the noise")
    ap.add_argument("--real", action="store_true", help="also read the blue-tape fixture")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    args.sizes = [int(s) for s in args.sizes.split(",")]
    args.offsets = [] if args.offsets == "none" else [float(s) for s in args.offsets.split(",")]
    synthetic(args, [float(c) for c in args.contrasts.split(",")])
    if args.real:
        real(args.order)


if __name__ == "__main__":
    main()
