"""Damaged and restyled Data Matrix and QR codes for probing what a reader tolerates.

    python tools/make_demo_codes.py           # write docs/_static/demo-codes/*.png
    python tools/make_demo_codes.py --check   # also read every case with zxing-cpp, OpenCV (QR) and dmrs (DM)

Damage is exact: whole modules are inverted or painted over, so a reader that fails has failed on the bytes or
the fixed patterns, not on blur or lighting. Each payload names its case, so a phone says which image it read.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

import dmrs
from dmrs import spec
from dmrs.place import Reading
from dmrs.regret import decode, llr_of
from dmrs.sampling import Maps

OUT = Path(__file__).resolve().parents[1] / "docs" / "_static" / "demo-codes"
SCALE = 12  # pixels per module in the saved images
SUPER = 4  # shapes are drawn this much larger, then averaged down
QUIET = {"dm": 2, "qr": 4}  # white modules around the symbol
FINDERS = ((0, 0), (0, 14), (14, 0))  # top-left module of each QR version 1 finder
INKS = {"gray": (128, 128, 128), "red": (0, 0, 255)}  # BGR


@dataclass
class Case:
    name: str  # file stem
    kind: str  # "dm" or "qr"
    text: str
    grid: np.ndarray  # True = black
    module: str = "square"  # shape of data modules
    finder: str | None = None  # shape of QR finder patterns; None draws them as modules
    size: float = 1.0  # data module size, as a fraction of the pitch
    hidden: tuple = ()  # (row, col) modules painted over with `ink`
    ink: str = "gray"


def dm_grid(text):
    return spec(10).symbol(text).copy()


def qr_grid(text):
    code = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.QRCode, ec_level="M")
    grid = np.array(code.to_image(scale=1, add_quiet_zones=False)) < 128
    if grid.shape != (21, 21):
        raise ValueError(f"{text!r} does not fit a version 1 symbol")
    return grid


def qr_fixed():
    """Version 1 modules that are not codeword bits: finders, separators, timing, format, dark module."""
    fixed = np.zeros((21, 21), dtype=bool)
    fixed[:9, :9] = fixed[:9, 13:] = fixed[13:, :9] = True
    fixed[6, :] = fixed[:, 6] = True
    return fixed


def codeword_cells(kind):
    """cells[k] is the eight (row, col) modules of codeword k."""
    if kind == "dm":
        return [[tuple(map(int, rc)) for rc in cw] for cw in spec(10).cells]
    fixed, order = qr_fixed(), []
    for pair, right in enumerate((20, 18, 16, 14, 12, 10, 8, 5, 3, 1)):
        for r in range(21) if pair % 2 else reversed(range(21)):
            order += [(r, c) for c in (right, right - 1) if not fixed[r, c]]
    return [order[i:i + 8] for i in range(0, len(order), 8)]


def flip(grid, cells):
    for r, c in cells:
        grid[r, c] ^= True
    return grid


def rs_cases():
    """Wrong bits spread one per byte, against the same or more wrong bits packed into whole bytes."""
    for kind, make, spread, packed in (("dm", dm_grid, (2, 3, 4, 5, 6), (2, 3)),
                                       ("qr", qr_grid, (4, 5, 6, 8, 10, 14), (4, 5, 6))):
        cells = codeword_cells(kind)
        step = len(cells) // max(packed)
        yield Case(f"{kind}-clean", kind, "OK0", make("OK0"))
        for n in spread:
            text = f"S{n:02d}"  # n codewords with one wrong module each
            which = [round(i * (len(cells) - 1) / (n - 1)) for i in range(n)]
            yield Case(f"{kind}-spread-{n:02d}", kind, text,
                       flip(make(text), [cells[k][(3 * i + 1) % 8] for i, k in enumerate(which)]))
        for n in packed:
            text = f"P{n:02d}"  # n codewords with all eight modules wrong
            yield Case(f"{kind}-packed-{n:02d}", kind, text,
                       flip(make(text), [rc for i in range(n) for rc in cells[i * step]]))


def erasure_cases():
    """Whole codewords painted neither black nor white: one more than half the parity can correct as errors."""
    for kind, make, counts in (("dm", dm_grid, (2, 3)), ("qr", qr_grid, (5, 6))):
        cells = codeword_cells(kind)
        step = len(cells) // 8
        for n in counts:
            for ink in INKS:
                text = f"{ink[0].upper()}{n:02d}"
                hidden = tuple(rc for i in range(n) for rc in cells[i * step])
                yield Case(f"{kind}-{ink}-{n:02d}", kind, text, make(text), hidden=hidden, ink=ink)


def pattern_cases():
    """Damage to the fixed patterns only; every codeword stays correct."""
    dm = {
        "l-1": [(4, 0)],
        "l-2": [(3, 0), (6, 0)],
        "l-4": [(2, 0), (6, 0), (9, 3), (9, 7)],
        "l-gap": [(r, 0) for r in (3, 4, 5, 6)],
        "l-left-gone": [(r, 0) for r in range(9)],
        "l-corner": [(9, 0), (8, 0), (9, 1)],
        "clock-1": [(0, 4)],
        "clock-2": [(0, 3), (4, 9)],
        "clock-4": [(0, 3), (0, 6), (3, 9), (6, 9)],
        "clock-solid": [(0, c) for c in range(1, 10, 2)] + [(r, 9) for r in range(0, 9, 2)],
        "clock-gone": [(0, c) for c in range(0, 10, 2)] + [(r, 9) for r in range(1, 9, 2)],
    }
    for i, (name, cells) in enumerate(dm.items()):
        text = f"F{i:02d}"
        yield Case(f"dm-{name}", "dm", text, flip(dm_grid(text), cells))

    across, down = [(6, c) for c in range(8, 13)], [(r, 6) for r in range(8, 13)]
    ring = [(r, c) for r in range(7) for c in range(7) if max(abs(r - 3), abs(c - 3)) == 3]
    core = [(r, c) for r in range(2, 5) for c in range(2, 5)]
    qr = {
        "timing-1": lambda g: flip(g, [(6, 10)]),
        "timing-3": lambda g: flip(g, across[1:4]),
        "timing-solid": lambda g: paint(g, across + down, True),
        "timing-gone": lambda g: paint(g, across + down, False),
        "finder-core-1": lambda g: flip(g, [(3, 3)]),
        "finder-core-gone": lambda g: paint(g, core, False),
        "finder-ring-2": lambda g: flip(g, [(0, 3), (3, 0)]),
        "finder-ring-gone": lambda g: paint(g, ring, False),
        "finder-one-gone": lambda g: paint(g, ring + core, False),
        "finder-all-nicked": lambda g: flip(g, [(r + 3, c) for r, c in FINDERS]),
    }
    for i, (name, damage) in enumerate(qr.items()):
        text = f"F{i:02d}"
        yield Case(f"qr-{name}", "qr", text, damage(qr_grid(text)))


def paint(grid, cells, value):
    for r, c in cells:
        grid[r, c] = value
    return grid


def shape_cases():
    for shape in ("rounded", "circle", "octagon", "hexagon", "diamond", "triangle", "triangle-boxed"):
        text = "TRB" if shape == "triangle-boxed" else shape[:3].upper()
        yield Case(f"qr-finder-{shape}", "qr", text, qr_grid(text), finder=shape)
    for text, shape, size in (("C90", "circle", 0.9), ("C60", "circle", 0.6), ("H00", "hexagon", 1.0),
                              ("D00", "diamond", 1.0), ("D35", "diamond", 1.35),
                              ("T00", "triangle", 1.0), ("T35", "triangle", 1.35),
                              ("Q50", "square", 0.5), ("Q70", "square", 0.7),
                              ("Q30", "square", 1.3), ("Q55", "square", 1.55),
                              ("MON", "moon", 1.0), ("GIB", "gibbous", 1.0)):
        for kind, make in (("dm", dm_grid), ("qr", qr_grid)):
            yield Case(f"{kind}-module-{shape}-{round(size * 100)}", kind, text, make(text),
                       module=shape, size=size, finder="square" if kind == "qr" else None)


def outline(shape):
    """A unit shape about (0, 0) spanning -1..1, as (x, y) vertices."""
    def polygon(n, turn):
        a = np.radians(turn) + 2 * np.pi * np.arange(n) / n
        return np.stack([np.cos(a), np.sin(a)], axis=1)

    if shape == "square":
        return polygon(4, 45) * np.sqrt(2)
    if shape == "rounded":
        corners = [polygon(64, 0)[i:i + 17] * 0.5 + off for i, off in
                   zip((0, 16, 32, 48), ((.5, .5), (-.5, .5), (-.5, -.5), (.5, -.5)))]
        corners[-1] = np.vstack([polygon(64, 0)[48:], polygon(64, 0)[:1]]) * 0.5 + (.5, -.5)
        return np.vstack(corners)
    if shape == "circle":
        return polygon(64, 0)
    if shape == "octagon":
        return polygon(8, 22.5) / np.cos(np.pi / 8)
    if shape == "hexagon":
        return polygon(6, 0)  # flat top and bottom, points left and right
    if shape == "diamond":
        return polygon(4, 0)
    if shape == "triangle":  # point up, centroid at (0, 0), as wide as the square
        return np.array([(0.0, -4 / 3), (1.0, 2 / 3), (-1.0, 2 / 3)])
    if shape == "triangle-boxed":  # the same triangle slid down into the square, centroid below the middle
        return np.array([(0.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    if shape in ("moon", "gibbous"):  # a disc with a bite from the right; only the gibbous covers its center
        d = 0.8 if shape == "moon" else 1.3  # how far right the biting unit circle sits
        a, b = np.arccos(d / 2), np.pi - np.arccos(d / 2)
        outer = np.linspace(a, 2 * np.pi - a, 48)
        inner = np.linspace(2 * np.pi - b, b, 24)
        return np.vstack([np.stack([np.cos(outer), np.sin(outer)], axis=1),
                          np.stack([np.cos(inner) + d, np.sin(inner)], axis=1)])
    raise ValueError(shape)


def fill(canvas, shape, cx, cy, half, value, unit):
    """Draw `shape` centred at (cx, cy) modules with half-width `half` modules."""
    pts = outline(shape) * half
    if shape == "triangle-boxed":  # nest about the outer triangle's centroid, keeping 1:1:3:1:1 through it
        pts += (0.0, (3.5 - half) / 3)
    pts = (pts + (cx, cy)) * unit
    cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], int(value), cv2.LINE_8, shift=4)


def render(case, scale=SCALE):
    q = QUIET[case.kind]
    n = case.grid.shape[0] + 2 * q
    unit = scale * SUPER
    canvas = np.full((n * unit, n * unit), 255, dtype=np.uint8)
    skip = np.zeros_like(case.grid)
    if case.finder:
        for r, c in FINDERS:
            skip[r:r + 7, c:c + 7] = True
    for r, c in zip(*np.nonzero(case.grid & ~skip)):
        fill(canvas, case.module, c + q + 0.5, r + q + 0.5, case.size / 2, 0, unit)
    if case.finder:
        for r, c in FINDERS:
            for half, value in ((3.5, 0), (2.5, 255), (1.5, 0)):
                fill(canvas, case.finder, c + q + 3.5, r + q + 3.5, half, value, unit)
    image = cv2.resize(canvas, (n * scale, n * scale), interpolation=cv2.INTER_AREA)
    if case.hidden:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for r, c in case.hidden:
            image[(r + q) * scale:(r + q + 1) * scale, (c + q) * scale:(c + q + 1) * scale] = INKS[case.ink]
    return image


def all_cases():
    yield from rs_cases()
    yield from erasure_cases()
    yield from pattern_cases()
    yield from shape_cases()


def views(image):
    """The saved image at several turns and sizes: one lucky rendering should not decide a result."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for scale in (0.5, 1.0):
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = small.shape
        side = int(1.5 * w)
        for degrees in (0, 7, 45, 90, 183):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
            M[:, 2] += (side - w) / 2
            yield cv2.warpAffine(small, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=255)


def read_zxing(case, image):
    fmt = zxingcpp.BarcodeFormat.DataMatrix if case.kind == "dm" else zxingcpp.BarcodeFormat.QRCode
    return [b.text for b in zxingcpp.read_barcodes(image, formats=fmt)]


def read_opencv(case, image):
    text = cv2.QRCodeDetector().detectAndDecode(image)[0]
    return [text] if text else []


def read_dmrs(case):
    """Three reads of the saved Data Matrix image. "grid" and "phase" are `locate` strategies, given the rough
    center and module size. "known" samples the true grid, separating placement from the module evidence."""
    image = render(case)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    middle = image.shape[0] / 2
    readings = {s: dmrs.locate(image, size=10, center=(middle, middle), module_px=SCALE, strategy=s).decode()
                for s in ("grid", "phase")}
    at = ((np.arange(10) + QUIET["dm"] + 0.5) * SCALE).astype(int)
    x, y = np.meshgrid(at, at)
    view = Maps(image, SCALE).read(x, y, SCALE)
    sp = spec(10)
    matches, _ = decode(sp, llr_of(sp, view), 3, 10.0, 1000, 8)
    readings["known"] = Reading(sp, matches, 0, llr_of(sp, view))
    out = []
    for name, reading in readings.items():
        verdict = "no"
        if reading.unique and reading.text is not None:
            verdict = "yes" if reading.text == case.text else f"WRONG {reading.text!r}"
        out.append(f"{name} {verdict:3}")
    return " ".join(out)


def score(case, reader):
    got = [reader(case, v) for v in views(render(case))]
    right = sum(case.text in g for g in got)
    wrong = sorted({t for g in got for t in g if t != case.text})
    return f"{right}/{len(got)}" + (f" WRONG {wrong}" if wrong else "")


def bit_distances(case):
    """Compare the symbol with all 2^24 10x10 codewords, counting wrong modules. Returns the code's minimum
    distance, the true codeword's distance, and how many codewords are strictly closer than the truth."""
    sp = spec(10)

    def pack(bits):
        return np.packbits(bits, axis=-1).view(">u8").astype(np.uint64)[..., 0]

    rows = pack(sp.generator_bits)
    tables = []
    for i in range(3):
        table = np.zeros(1, np.uint64)
        for b in range(8):  # most significant bit first
            table = np.stack([table, table ^ rows[8 * i + b]], axis=1).ravel()
        tables.append(table)
    words = ((tables[0][:, None] ^ tables[1]).ravel()[:, None] ^ tables[2]).ravel()
    seen = pack(case.grid[sp.cells[:, :, 0], sp.cells[:, :, 1]].reshape(-1))
    truth = pack(np.unpackbits(np.array(sp.codewords(case.text), np.uint8)))
    minimum = int(np.bitwise_count(words[1:]).min())
    from_truth = int(np.bitwise_count(truth ^ seen))
    return minimum, from_truth, int((np.bitwise_count(words ^ seen) < from_truth).sum())


def edge_cuts(kind, degrees):
    """Turn a data corner downward and crop the image from below, `cut` modules past that corner.
    Returns {cut: whether zxing still reads it}."""
    text = "CUT"
    case = Case("cut", kind, text, (dm_grid if kind == "dm" else qr_grid)(text))
    image = render(case)
    h, q, n = image.shape[0], QUIET[kind], case.grid.shape[0]
    M = cv2.getRotationMatrix2D((h / 2, h / 2), degrees, 1.0)
    M[:, 2] += h / 2
    turned = cv2.warpAffine(image, M, (2 * h, 2 * h), borderValue=255)
    corners = np.array([(q, q), (q + n, q), (q + n, q + n), (q, q + n)]) * SCALE
    lowest = (corners @ M[:, :2].T + M[:, 2])[:, 1].max()
    return {cut: text in read_zxing(case, turned[:int(lowest - cut * SCALE)]) for cut in (0, 0.2, 0.4, 0.6, 0.9)}


def main():
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--check", action="store_true")
    check = args.parse_args().check
    OUT.mkdir(parents=True, exist_ok=True)
    for case in all_cases():
        cv2.imwrite(str(OUT / f"{case.name}.png"), render(case), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if check:
            row = f"{case.name:28} {case.text:5} zxing {score(case, read_zxing):8}"
            if case.kind == "qr":
                row += f" opencv {score(case, read_opencv)}"
            else:
                row += f" dmrs: {read_dmrs(case)}"
            print(row, flush=True)
        if check and case.kind == "dm" and case.name.startswith(("dm-spread", "dm-packed")):
            minimum, wrong, closer = bit_distances(case)
            print(f"    bits: minimum distance {minimum}; truth {wrong} modules away; {closer} codewords closer")
    if check:
        for kind, degrees in (("dm", -145), ("qr", -45)):
            print(f"{kind} cut past the image edge (modules: read) {edge_cuts(kind, degrees)}")


if __name__ == "__main__":
    main()
