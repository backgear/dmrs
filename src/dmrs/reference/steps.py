"""Boundary-step evidence in NumPy: the reference for `dmrs.rust.step_evidence`.

`dmrs.steps` prepares the whole-image planes with OpenCV and hands them to `step_evidence`, here or in Rust.
The constants are shared: the Rust kernel uses the same values.
"""

import numpy as np

from ..generic import SIZES
REACH = 0.3  # modules either side of a boundary where the step is measured
BAND = 0.3  # half-length of the stretch of boundary sampled, in modules
TAPS = 7  # samples along that stretch; the median is kept
RADIUS = 2.5  # modules: the neighborhood that sets a boundary's color direction and contrast
NOISE = 0.2  # least noise width, as a fraction of the local contrast
OUTLIER = 0.05  # probability that a step is unrelated to the modules (a crease, a cover edge)
BORDER = 20.0  # nats on each border module
CHROMA_MAX = 28.0
MIN_STEP = 0.03  # least local contrast, in log brightness, worth reading


def _edges(n):
    """Boundaries as (before, after) module indices, row-major, with midpoints in (row, col) module units."""
    pairs, mid = [], []
    for r in range(n):
        for c in range(n - 1):
            pairs.append((r * n + c, r * n + c + 1))
            mid.append((r, c + 0.5))
    for r in range(n - 1):
        for c in range(n):
            pairs.append((r * n + c, (r + 1) * n + c))
            mid.append((r + 0.5, c))
    return np.array(pairs), np.array(mid, float)


def _sample(planes, A, u, v):
    """Float32 bilinear samples with replicated borders and unfused lerps.

    OpenCV remap dispatches to fused arithmetic on some CPUs. Separate NumPy
    operations keep the reference's rounding independent of that dispatch and
    match the native sampler, including at the cover/contrast thresholds.
    """
    x = (A[0, 0] * u + A[0, 1] * v + A[0, 2]).astype(np.float32)
    y = (A[1, 0] * u + A[1, 1] * v + A[1, 2]).astype(np.float32)
    fx, fy = np.floor(x), np.floor(y)
    a, b = x - fx, y - fy
    height, width = planes[0].shape
    x0 = np.clip(fx, 0, width - 1).astype(np.intp)
    x1 = np.clip(fx + 1, 0, width - 1).astype(np.intp)
    y0 = np.clip(fy, 0, height - 1).astype(np.intp)
    y1 = np.clip(fy + 1, 0, height - 1).astype(np.intp)
    out = []
    for p in planes:
        top = p[y0, x0] + a * (p[y0, x1] - p[y0, x0])
        bottom = p[y1, x0] + a * (p[y1, x1] - p[y1, x0])
        out.append(top + b * (bottom - top))
    return np.stack(out, axis=-1)


def _steps(planes, A, n):
    """(boundaries, channels) log-brightness step, after minus before, in `_edges` order."""
    t = np.linspace(-BAND, BAND, TAPS)
    r, c = np.meshgrid(np.arange(n), np.arange(n - 1), indexing="ij")
    ub = (c + 1 - n / 2)[..., None] + 0 * t
    vb = (r - n / 2 + 0.5)[..., None] + t
    h = _sample(planes, A, ub + REACH, vb) - _sample(planes, A, ub - REACH, vb)
    r, c = np.meshgrid(np.arange(n - 1), np.arange(n), indexing="ij")
    vb = (r + 1 - n / 2)[..., None] + 0 * t
    ub = (c - n / 2 + 0.5)[..., None] + t
    v = _sample(planes, A, ub, vb + REACH) - _sample(planes, A, ub, vb - REACH)
    k = len(planes)
    return np.concatenate([np.median(h, axis=-2).reshape(-1, k), np.median(v, axis=-2).reshape(-1, k)])


def _regions(cov, A, n):
    """Per module: 1 under the cover, 0 clear, -1 cut by the cover's edge. `cov` is the float32 cover mask."""
    t = np.linspace(-0.4, 0.4, 5)
    du, dv = np.meshgrid(t, t)
    r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    u = (c - n / 2 + 0.5)[..., None, None] + du
    v = (r - n / 2 + 0.5)[..., None, None] + dv
    frac = _sample([cov], A, u, v)[..., 0].mean(axis=(-1, -2))
    return np.where(frac >= 0.9, 1, np.where(frac <= 0.1, 0, -1)).ravel()


def _boundary_loglik(s, scale, noise):
    """(boundaries, 2, 2): log-likelihood of each step for (white before, white after) in {0, 1}^2."""
    ll = np.empty((len(s), 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            g = np.exp(-0.5 * ((s - scale * (b - a)) / noise) ** 2) / noise
            ll[:, a, b] = np.log((1 - OUTLIER) * g + OUTLIER / (4 * scale))
    return ll


def _propagate(pairs, ll, unary, iters=60, damp=0.5):
    """Loopy sum-product over the module grid. unary (modules, 2) log-potentials for (black, white)."""
    fwd = np.zeros((len(pairs), 2))  # messages to the "after" module
    back = np.zeros((len(pairs), 2))  # messages to the "before" module
    a, b = pairs[:, 0], pairs[:, 1]
    for _ in range(iters):
        inc = unary.copy()
        np.add.at(inc, b, fwd)
        np.add.at(inc, a, back)
        x = (inc[a] - back)[:, :, None] + ll
        nf = np.logaddexp(x[:, 0, :], x[:, 1, :])
        y = (inc[b] - fwd)[:, None, :] + ll
        nb = np.logaddexp(y[:, :, 0], y[:, :, 1])
        nf -= nf.max(1, keepdims=True)
        nb -= nb.max(1, keepdims=True)
        fwd = damp * fwd + (1 - damp) * nf
        back = damp * back + (1 - damp) * nb
    inc = unary.copy()
    np.add.at(inc, b, fwd)
    np.add.at(inc, a, back)
    return inc[:, 0] - inc[:, 1]


def _row_percentile(a, count, q):
    """np.percentile (linear) of the first `count[i]` entries of each sorted row of `a`; 0 where count is 0."""
    pos = (np.maximum(count, 1) - 1) * (q / 100.0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(count, 1) - 1)
    rows = np.arange(len(a))
    lo = np.where(count > 0, lo, 0)
    hi = np.where(count > 0, hi, 0)
    base = np.where(count > 0, a[rows, lo], 0.0)  # an empty row is all inf: read nothing from it
    top = np.where(count > 0, a[rows, hi], 0.0)
    return base + (pos - lo) * (top - base)


def step_evidence(planes, cover, affine, size, border, contrast=2.0):
    """Steps, gate and belief propagation for an `n`x`n` grid placed by `A` on prepared planes.

    `planes` (3, H, W) float32 blurred log brightness per channel; `cover` (H, W) float32 mask; `border`
    (n, n) bool, the fixed pattern in the grid's orientation (True = black). -> (step, scale, noise, kept,
    region, weights): per boundary in `_edges` order, per module (int8: 1 covered, 0 clear, -1 cut), and the
    (n, n) log-odds, positive black, zero where nothing was measured or on the border.
    """
    planes, cov = np.asarray(planes), np.asarray(cover)
    A, n, border = np.asarray(affine, float), size, np.asarray(border)
    if not np.isfinite(contrast) or contrast <= 0:
        raise ValueError("contrast must be positive and finite")
    if n not in SIZES:
        raise ValueError("size must be a supported square size")
    if A.shape != (2, 3) or not np.isfinite(A).all():
        raise ValueError("affine must be a finite 2x3 matrix")
    if planes.ndim != 3 or planes.shape[0] != 3 or cov.shape != planes.shape[1:]:
        raise ValueError("planes must be (3, H, W) and cover (H, W)")
    if border.shape != (n, n):
        raise ValueError("border must be (size, size)")
    pairs, mid = _edges(n)
    e3 = _steps(list(planes), A, n)
    region = _regions(cov, A, n)
    keep = (region[pairs[:, 0]] >= 0) & (region[pairs[:, 0]] == region[pairs[:, 1]])
    side = region[pairs[:, 0]]
    near = (np.hypot(mid[:, None, 0] - mid[None, :, 0], mid[:, None, 1] - mid[None, :, 1]) <= RADIUS)
    near &= keep[None, :] & (side[:, None] == side[None, :])
    # each boundary's color direction: the principal axis of its neighbors' channel steps
    M = np.einsum("ij,jk,jl->ikl", near.astype(np.float64), e3, e3)
    _, U = np.linalg.eigh(M)
    u = U[:, :, -1]
    u *= np.where(u.sum(1) < 0, -1.0, 1.0)[:, None]  # brighter in every channel is positive
    s = np.where(keep, np.einsum("ik,ik->i", e3, u), 0.0)
    a = np.sort(np.where(near, np.abs(s)[None, :], np.inf), axis=1)  # each row: its neighbors, then inf
    count = near.sum(1)
    c = _row_percentile(a, count, 90)  # a transition: about half of all boundaries are one
    flat = _row_percentile(a, count, 30) / 0.385  # noise width, from the 30th percentile of a half-normal
    keep &= (count > 0) & (c >= MIN_STEP) & (c >= contrast * flat)
    small = (a < 0.4 * c[:, None]).sum(1)  # rows are sorted, so these are each row's first entries
    med = 1.4826 * _row_percentile(a, small, 50)
    scale = np.where(keep, c, 1.0)
    noise = np.where(keep, np.maximum(np.where(small >= 4, med, NOISE * c), NOISE * c), 1.0)

    ll = _boundary_loglik(s, scale, noise)
    ll[~keep] = 0.0
    fixed = np.zeros((n, n), bool)
    fixed[0] = fixed[-1] = fixed[:, 0] = fixed[:, -1] = True
    unary = np.zeros((n * n, 2))
    w = (np.where(border, -BORDER, BORDER) * fixed).ravel()
    unary[:, 1] += w / 2
    unary[:, 0] -= w / 2
    out = _propagate(pairs, ll, unary)
    touched = np.zeros(n * n, bool)
    touched[pairs[keep, 0]] = touched[pairs[keep, 1]] = True
    out[(region == -1) | ~touched] = 0.0
    out = out.reshape(n, n)
    out[fixed] = 0.0  # the border is known, not measured; the decoder ignores it anyway
    return s, scale, noise, keep, region.astype(np.int8), out


STEP_CLIP = 2.0  # nats: the most one boundary can add to or take from a border score


def _ring_expectation(n, turn, left_bar):
    """(n + 2)^2 module colors around and on the border, 1 white, 0 black, -1 unknown (the data area).

    The outer ring is the quiet zone, white. Without the left bar its column is unknown."""
    from ..generic import spec

    N = n + 2
    E = np.full((N, N), -1)
    E[0, :] = E[-1, :] = E[:, 0] = E[:, -1] = 1
    ring = np.zeros((n, n), bool)
    ring[0] = ring[-1] = ring[:, 0] = ring[:, -1] = True
    inner = np.where(ring, np.where(np.rot90(spec(n).border(), turn), 0, 1), -1)
    if not left_bar:
        inner[:, 0] = -1
    E[1:-1, 1:-1] = inner
    return E.ravel()


def step_border(planes, affine, size, left_bar=True, clip=STEP_CLIP):
    """Border evidence from boundary steps: (4, K) nats for K grids at each quarter turn (row 0 only, and
    the others -inf, without the left bar).

    Every boundary between two modules of known color (the quiet zone, the border ring) votes for the
    pattern: the log-likelihood of its measured step under the expected colors, less the average over all
    four color pairs, clipped to +-`clip` nats so a cover edge or a crease cannot outvote the rest. The step
    is the mean over channels of the log-brightness step; its scale is the 90th percentile of the grid's
    own steps (at least 0.02), and the noise a quarter of that.

    Unlike `Maps`, this reads transitions rather than levels, so a blurred thin bar, gray at its center,
    still counts as an edge.
    """
    planes = np.asarray(planes)
    A = np.asarray(affine, float).reshape(-1, 2, 3)
    if size not in SIZES:
        raise ValueError("size must be a supported square size")
    if not np.isfinite(A).all():
        raise ValueError("affine maps must be finite")
    if planes.ndim != 3 or planes.shape[0] != 3:
        raise ValueError("planes must be (3, H, W)")
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be positive and finite")
    N = size + 2
    pairs, _ = _edges(N)
    turns = range(4) if left_bar else range(1)
    expect = [_ring_expectation(size, t, left_bar) for t in turns]
    out = np.full((4, len(A)), -np.inf)
    for k, a in enumerate(A):
        s = _steps(list(planes), a, N).astype(float).sum(1) / 3
        sc = max(float(np.percentile(np.abs(s), 90)), 0.02)
        ll = _boundary_loglik(s, sc, 0.25 * sc)
        flat = ll.reshape(len(s), 4)
        norm = np.logaddexp(np.logaddexp(np.logaddexp(flat[:, 0], flat[:, 1]), flat[:, 2]), flat[:, 3]) - np.log(4)
        for t, e in zip(turns, expect):
            before, after = e[pairs[:, 0]], e[pairs[:, 1]]
            known = (before >= 0) & (after >= 0)
            vote = ll[known, before[known], after[known]] - norm[known]
            out[t, k] = float(np.clip(vote, -clip, clip).sum())
    return out
