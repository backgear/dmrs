"""Refine border places on the tape photo with shear and perspective, with and without color rejection.

    python benchmarks/border_refine.py PHOTO_RX PHOTO_TAPE

Starts from the best affine places (native scan), then hill-climbs eight parameters: the six affine entries (rotation,
scale, shear, shift) plus two perspective terms. Scores each candidate with the Python reader (Maps.read).
"""
import sys, cv2, numpy as np

from dmrs.sampling import Maps
from dmrs.border import border
from dmrs.borderscan import similarity

src = open(__import__("pathlib").Path(__file__).with_name("border_real.py")).read().replace("\nmain()\n", "\n")
ns = {}; exec(compile(src, "br", "exec"), ns)
CASES, crop = ns["CASES"], ns["crop"]

def project(P, u, v):
    d = 1 + P[:, 6:7] * u + P[:, 7:8] * v
    return (P[:, 0:1] * u + P[:, 1:2] * v + P[:, 2:3]) / d, (P[:, 3:4] * u + P[:, 4:5] * v + P[:, 5:6]) / d

def score(maps, edge, size, P, m):
    u = edge.cols - size / 2 + 0.5; v = edge.rows - size / 2 + 0.5
    x, y = project(P, u[None], v[None])
    e = maps.read(np.round(x).astype(int), np.round(y).astype(int), m)
    return edge.score_samples(e), e

def climb(maps, edge, size, P0, m, pitch, rng, rounds=60, n=300, free=(True,) * 8):
    P = P0.copy(); s, _ = score(maps, edge, size, P[None], m); s = s[0]
    sd = np.array([.04 * pitch / 1, .04 * pitch, .3 * pitch, .04 * pitch, .04 * pitch, .3 * pitch, .004 / pitch * 10, .004 / pitch * 10]) / 4
    sd = sd * np.array(free)
    for r in range(rounds):
        k = 0.97 ** r
        C = P[None] + rng.normal(0, 1, (n, 8)) * sd * k
        C[0] = P
        sc, _ = score(maps, edge, size, C, m)
        i = int(np.argmax(sc))
        if sc[i] > s: s, P = sc[i], C[i]
    return s, P

def run(name, reject_color, sizes, perspective=True, shear=True, topk=12):
    c = CASES[name]; img = crop(sys.argv[1] if name == "rx" else sys.argv[2], c)
    maps = Maps(img, c["maps"], reject_color=reject_color); native = maps.native()
    h, w = img.shape[:2]; rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.arange(-10, w + 10, 2.0), np.arange(-10, h + 10, 2.0), indexing="ij"); xs, ys = xs.ravel(), ys.ravel()
    for size in sizes:
        edge = border(size); starts = []
        for pitch in np.arange(*c["pitch"], 0.5):
            for deg in (-6, -3, 0, 3, 6):
                A = similarity(xs, ys, pitch, deg); s = native.scores_affine(A, size=size, left_bar=True, threads=8)
                for i in np.argsort(s)[-3:]: starts.append((s[i], pitch, A[i]))
        starts.sort(key=lambda t: -t[0]); res = []
        for s0, pitch, A in starts[:topk]:
            P0 = np.array([A[0,0], A[0,1], A[1-1,2], A[1,0], A[1,1], A[1,2], 0, 0])
            free = (True,) * 6 + ((perspective,) * 2)
            if not shear: free = (True,) * 6 + (False, False)
            s, P = climb(maps, edge, size, P0, c["maps"], pitch, rng, free=free)
            res.append((s, P, pitch))
        res.sort(key=lambda t: -t[0]); s, P, pitch = res[0]
        _, e = score(maps, edge, size, P[None], c["maps"]); e = e[0]
        kind = np.where(e == 0, "gray", np.where((e < 0) == edge.black, "ok", "wrong"))
        cx = P[2]; cy = P[5]
        far = [r for r in res[1:] if np.hypot(r[1][2] - cx, r[1][5] - cy) >= pitch]
        print(f"{name} color_rejected={reject_color} size {size}: start {starts[0][0]:.1f} -> {s:.1f}  ok/gray/wrong {(kind=='ok').sum()}/{(kind=='gray').sum()}/{(kind=='wrong').sum()}  margin {s-far[0][0] if far else float('nan'):.1f}  g,h={P[6]:.4f},{P[7]:.4f}", flush=True)
        yield size, s, P, kind, img

if __name__ == "__main__":
    for rc in (True, False):
        for _ in run("tape", rc, (10, 12, 14, 16, 18, 20)): pass
