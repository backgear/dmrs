//! Boundary-step evidence: the native counterpart of `dmrs.steps`.
//!
//! Python still prepares the whole-image planes with OpenCV (log brightness blurred per channel, and the
//! cover mask from Lab chroma), because OpenCV's color conversion and blur have their own fixed-point and
//! kernel conventions. Everything per boundary runs here: bilinear sampling, the cover regions, the local
//! principal-color projection, the contrast gate, the pairwise likelihoods, and belief propagation.
//!
//! The invariant is that each step reproduces the NumPy reference's arithmetic closely enough that the set
//! of kept boundaries is identical and the floating-point outputs agree to rounding. In particular the
//! bilinear sample uses explicit float32 lerps across x and then y, with replicated borders and no
//! fused multiply-add. The NumPy reference uses the same operations rather than OpenCV `remap`, whose
//! CPU dispatch can fuse the lerps and change their rounding.
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const REACH: f64 = 0.3;
const BAND: f64 = 0.3;
const TAPS: usize = 7;
const RADIUS: f64 = 2.5;
const NOISE: f64 = 0.2;
const OUTLIER: f64 = 0.05;
const BORDER: f64 = 20.0;
const MIN_STEP: f64 = 0.03;
const ITERS: usize = 60;
const DAMP: f64 = 0.5;

/// Owned float32 planes, channel-major, sampled with unfused bilinear lerps and replicated borders.
pub struct Planes {
    pub data: Vec<f32>,
    pub count: usize,
    pub height: usize,
    pub width: usize,
}

impl Planes {
    /// Bilinear sample of every plane at pixel (x, y), written into `out`.
    fn sample(&self, x: f32, y: f32, out: &mut [f32]) {
        let (fx, fy) = (x.floor(), y.floor());
        let (a, b) = (x - fx, y - fy);
        let clip = |i: f32, n: usize| (i.max(0.0) as usize).min(n - 1);
        let (x0, x1) = (clip(fx, self.width), clip(fx + 1.0, self.width));
        let (y0, y1) = (clip(fy, self.height), clip(fy + 1.0, self.height));
        let plane = self.height * self.width;
        for (k, o) in out.iter_mut().enumerate().take(self.count) {
            let p = &self.data[k * plane..(k + 1) * plane];
            let (f00, f01) = (p[y0 * self.width + x0], p[y0 * self.width + x1]);
            let (f10, f11) = (p[y1 * self.width + x0], p[y1 * self.width + x1]);
            let top = f00 + a * (f01 - f00);
            let bottom = f10 + a * (f11 - f10);
            *o = top + b * (bottom - top);
        }
    }
}

/// Grid (u = column, v = row, centered) to pixel, rounded to float32 as in the reference.
fn pixel(a: &[f64; 6], u: f64, v: f64) -> (f32, f32) {
    ((a[0] * u + a[1] * v + a[2]) as f32, (a[3] * u + a[4] * v + a[5]) as f32)
}

/// `np.linspace(-half, half, num)`: arange times step, plus start, with the last entry set to stop.
fn linspace(half: f64, num: usize) -> Vec<f64> {
    let step = (half - -half) / (num - 1) as f64;
    let mut t: Vec<f64> = (0..num).map(|i| i as f64 * step + -half).collect();
    t[num - 1] = half;
    t
}

/// Boundaries as (before, after) module indices and (row, col) midpoints, in the reference order.
pub fn edges(n: usize) -> (Vec<(usize, usize)>, Vec<(f64, f64)>) {
    let mut pairs = Vec::with_capacity(2 * n * (n - 1));
    let mut mid = Vec::with_capacity(2 * n * (n - 1));
    for r in 0..n {
        for c in 0..n - 1 {
            pairs.push((r * n + c, r * n + c + 1));
            mid.push((r as f64, c as f64 + 0.5));
        }
    }
    for r in 0..n - 1 {
        for c in 0..n {
            pairs.push((r * n + c, (r + 1) * n + c));
            mid.push((r as f64 + 0.5, c as f64));
        }
    }
    (pairs, mid)
}

/// Per boundary and channel, the median over the taps of the step in the planes, after minus before.
fn steps(planes: &Planes, a: &[f64; 6], n: usize) -> Vec<[f32; 3]> {
    let t = linspace(BAND, TAPS);
    let half = n as f64 / 2.0;
    let mut out = Vec::with_capacity(2 * n * (n - 1));
    let (mut s0, mut s1) = ([0f32; 3], [0f32; 3]);
    let mut taps = [[0f32; TAPS]; 3];
    let mut finish = |taps: &mut [[f32; TAPS]; 3]| {
        let mut e = [0f32; 3];
        for (k, row) in taps.iter_mut().enumerate().take(planes.count) {
            row.sort_by(f32::total_cmp);
            e[k] = row[TAPS / 2];
        }
        out.push(e);
    };
    for r in 0..n {
        for c in 0..n - 1 {
            let ub = (c + 1) as f64 - half;
            let vb = r as f64 - half + 0.5;
            for (i, ti) in t.iter().enumerate() {
                let (x, y) = pixel(a, ub - REACH, vb + ti);
                planes.sample(x, y, &mut s0);
                let (x, y) = pixel(a, ub + REACH, vb + ti);
                planes.sample(x, y, &mut s1);
                for k in 0..3 {
                    taps[k][i] = s1[k] - s0[k];
                }
            }
            finish(&mut taps);
        }
    }
    for r in 0..n - 1 {
        for c in 0..n {
            let vb = (r + 1) as f64 - half;
            let ub = c as f64 - half + 0.5;
            for (i, ti) in t.iter().enumerate() {
                let (x, y) = pixel(a, ub + ti, vb - REACH);
                planes.sample(x, y, &mut s0);
                let (x, y) = pixel(a, ub + ti, vb + REACH);
                planes.sample(x, y, &mut s1);
                for k in 0..3 {
                    taps[k][i] = s1[k] - s0[k];
                }
            }
            finish(&mut taps);
        }
    }
    out
}

/// NumPy's float32 add-reduce of a contiguous run: the first value, plus the pairwise sum of the rest.
fn numpy_sum(v: &[f32]) -> f32 {
    let (first, rest) = (v[0], &v[1..]);
    let m = rest.len();
    let pairwise = if m < 8 {
        rest.iter().fold(-0.0f32, |s, &x| s + x)
    } else {
        let mut r = [0f32; 8];
        r.copy_from_slice(&rest[..8]);
        let mut i = 8;
        while i < m - m % 8 {
            for j in 0..8 {
                r[j] += rest[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < m {
            s += rest[i];
            i += 1;
        }
        s
    };
    first + pairwise
}

/// Per module: 1 under the cover, 0 clear, -1 cut by the cover's edge.
fn regions(cover: &Planes, a: &[f64; 6], n: usize) -> Vec<i8> {
    let t = linspace(0.4, 5);
    let half = n as f64 / 2.0;
    let mut out = Vec::with_capacity(n * n);
    let mut v = [0f32; 25];
    let mut s = [0f32; 1];
    for r in 0..n {
        for c in 0..n {
            for (i, dv) in t.iter().enumerate() {
                for (j, du) in t.iter().enumerate() {
                    let (x, y) = pixel(a, c as f64 - half + 0.5 + du, r as f64 - half + 0.5 + dv);
                    cover.sample(x, y, &mut s);
                    v[i * 5 + j] = s[0];
                }
            }
            let frac = numpy_sum(&v) / 25.0;
            out.push(if frac >= 0.9 {
                1
            } else if frac <= 0.1 {
                0
            } else {
                -1
            });
        }
    }
    out
}

/// Unit eigenvector of the largest eigenvalue of a symmetric 3x3 matrix, by cyclic Jacobi rotations.
pub fn principal(m: [[f64; 3]; 3]) -> [f64; 3] {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off == 0.0 || off <= 1e-300 || off <= diag * f64::EPSILON * 1e-3 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let k = (0..3).fold(0, |k, i| if a[i][i] > a[k][k] { i } else { k });
    [v[0][k], v[1][k], v[2][k]]
}

/// `np.percentile(..., method="linear")` of a sorted slice; 0 for an empty one.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    let count = sorted.len();
    if count == 0 {
        return 0.0;
    }
    let pos = (count - 1) as f64 * (q / 100.0);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(count - 1);
    let (base, top) = (sorted[lo], sorted[hi]);
    base + (pos - lo as f64) * (top - base)
}

/// `np.logaddexp`.
pub fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let d = x - y;
    if d > 0.0 {
        x + (-d).exp().ln_1p()
    } else if d <= 0.0 {
        y + d.exp().ln_1p()
    } else {
        d
    }
}

pub struct Evidence {
    pub step: Vec<f64>,
    pub scale: Vec<f64>,
    pub noise: Vec<f64>,
    pub keep: Vec<bool>,
    pub region: Vec<i8>,
}

/// The measured steps for every boundary, as `dmrs.steps.boundary_steps` computes them.
pub fn measure(planes: &Planes, cover: &Planes, a: &[f64; 6], n: usize, contrast: f64) -> Evidence {
    let (pairs, mid) = edges(n);
    let e3 = steps(planes, a, n);
    let region = regions(cover, a, n);
    let m = pairs.len();
    let mut keep: Vec<bool> = pairs
        .iter()
        .map(|&(p, q)| region[p] >= 0 && region[p] == region[q])
        .collect();
    let side: Vec<i8> = pairs.iter().map(|&(p, _)| region[p]).collect();
    // Only a kept boundary needs its neighbors: the others say nothing whatever their neighborhood.
    let near: Vec<Vec<usize>> = (0..m)
        .map(|i| {
            if !keep[i] {
                return Vec::new();
            }
            (0..m)
                .filter(|&j| {
                    let (dr, dc) = (mid[i].0 - mid[j].0, mid[i].1 - mid[j].1);
                    keep[j]
                        && side[i] == side[j]
                        && dr.abs() <= RADIUS
                        && dc.abs() <= RADIUS
                        && dr.hypot(dc) <= RADIUS
                })
                .collect()
        })
        .collect();
    let step: Vec<f64> = (0..m)
        .map(|i| {
            if !keep[i] {
                return 0.0;
            }
            let mut cov = [[0.0f64; 3]; 3];
            for &j in &near[i] {
                let e = e3[j].map(f64::from);
                for k in 0..3 {
                    for l in 0..3 {
                        cov[k][l] += e[k] * e[l];
                    }
                }
            }
            let mut u = principal(cov);
            if u[0] + u[1] + u[2] < 0.0 {
                u = u.map(|x| -x);
            }
            let e = e3[i].map(f64::from);
            e[0] * u[0] + e[1] * u[1] + e[2] * u[2]
        })
        .collect();
    let mut scale = vec![1.0; m];
    let mut noise = vec![1.0; m];
    let mut row = Vec::new();
    for i in 0..m {
        row.clear();
        row.extend(near[i].iter().map(|&j| step[j].abs()));
        row.sort_by(f64::total_cmp);
        let c = percentile(&row, 90.0);
        let flat = percentile(&row, 30.0) / 0.385;
        keep[i] &= !row.is_empty() && c >= MIN_STEP && c >= contrast * flat;
        if !keep[i] {
            continue;
        }
        let small = row.iter().take_while(|&&x| x < 0.4 * c).count();
        let med = 1.4826 * percentile(&row[..small], 50.0);
        scale[i] = c;
        noise[i] = (if small >= 4 { med } else { NOISE * c }).max(NOISE * c);
    }
    Evidence { step, scale, noise, keep, region }
}

/// Log-likelihood of each step for (white before, white after); zero for a boundary set aside.
fn loglik(ev: &Evidence) -> Vec<[[f64; 2]; 2]> {
    (0..ev.step.len())
        .map(|i| {
            let mut ll = [[0.0; 2]; 2];
            if ev.keep[i] {
                let (s, scale, noise) = (ev.step[i], ev.scale[i], ev.noise[i]);
                for a in 0..2 {
                    for b in 0..2 {
                        let z = (s - scale * (b as f64 - a as f64)) / noise;
                        let g = (-0.5 * (z * z)).exp() / noise;
                        ll[a][b] = ((1.0 - OUTLIER) * g + OUTLIER / (4.0 * scale)).ln();
                    }
                }
            }
            ll
        })
        .collect()
}

/// Loopy sum-product over the module grid; returns black-minus-white log-odds per module.
fn propagate(pairs: &[(usize, usize)], ll: &[[[f64; 2]; 2]], unary: &[[f64; 2]]) -> Vec<f64> {
    let m = pairs.len();
    let mut fwd = vec![[0.0f64; 2]; m];
    let mut back = vec![[0.0f64; 2]; m];
    let incoming = |fwd: &[[f64; 2]], back: &[[f64; 2]]| {
        let mut inc = unary.to_vec();
        for (e, &(_, b)) in pairs.iter().enumerate() {
            inc[b][0] += fwd[e][0];
            inc[b][1] += fwd[e][1];
        }
        for (e, &(a, _)) in pairs.iter().enumerate() {
            inc[a][0] += back[e][0];
            inc[a][1] += back[e][1];
        }
        inc
    };
    let mut nf = vec![[0.0f64; 2]; m];
    let mut nb = vec![[0.0f64; 2]; m];
    for _ in 0..ITERS {
        let inc = incoming(&fwd, &back);
        for (e, &(a, b)) in pairs.iter().enumerate() {
            let l = &ll[e];
            let xa = [inc[a][0] - back[e][0], inc[a][1] - back[e][1]];
            let yb = [inc[b][0] - fwd[e][0], inc[b][1] - fwd[e][1]];
            for j in 0..2 {
                nf[e][j] = logaddexp(xa[0] + l[0][j], xa[1] + l[1][j]);
            }
            for i in 0..2 {
                nb[e][i] = logaddexp(yb[0] + l[i][0], yb[1] + l[i][1]);
            }
            let top = nf[e][0].max(nf[e][1]);
            nf[e] = [nf[e][0] - top, nf[e][1] - top];
            let top = nb[e][0].max(nb[e][1]);
            nb[e] = [nb[e][0] - top, nb[e][1] - top];
        }
        for e in 0..m {
            for j in 0..2 {
                fwd[e][j] = DAMP * fwd[e][j] + (1.0 - DAMP) * nf[e][j];
                back[e][j] = DAMP * back[e][j] + (1.0 - DAMP) * nb[e][j];
            }
        }
    }
    incoming(&fwd, &back).iter().map(|x| x[0] - x[1]).collect()
}

/// (n*n) row-major log-odds, positive black, as `dmrs.steps.step_weights` returns them.
pub fn weights(ev: &Evidence, n: usize, border: &[bool]) -> Vec<f64> {
    let (pairs, _) = edges(n);
    let ll = loglik(ev);
    let fixed = |i: usize| {
        let (r, c) = (i / n, i % n);
        r == 0 || c == 0 || r == n - 1 || c == n - 1
    };
    let unary: Vec<[f64; 2]> = (0..n * n)
        .map(|i| {
            let w = if fixed(i) { if border[i] { -BORDER } else { BORDER } } else { 0.0 };
            [0.0 - w / 2.0, 0.0 + w / 2.0]
        })
        .collect();
    let mut out = propagate(&pairs, &ll, &unary);
    let mut touched = vec![false; n * n];
    for (e, &(a, b)) in pairs.iter().enumerate() {
        if ev.keep[e] {
            touched[a] = true;
            touched[b] = true;
        }
    }
    for (i, o) in out.iter_mut().enumerate() {
        if ev.region[i] == -1 || !touched[i] || fixed(i) {
            *o = 0.0;
        }
    }
    out
}

type Outputs<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray2<f64>>,
);

/// Boundary steps and module log-odds from prepared planes.
///
/// `planes` (3, H, W) float32 blurred log brightness, `cover` (H, W) float32 0/1 cover mask, `affine` the
/// (2, 3) grid-to-pixel map, `border` the (size, size) fixed pattern (True = black). Returns
/// (step, scale, noise, kept, region, weights).
#[pyfunction]
#[pyo3(signature = (planes, cover, affine, size, border, contrast=2.0))]
pub fn step_evidence<'py>(
    py: Python<'py>,
    planes: PyReadonlyArray3<'py, f32>,
    cover: PyReadonlyArray2<'py, f32>,
    affine: PyReadonlyArray2<'py, f64>,
    size: usize,
    border: PyReadonlyArray2<'py, bool>,
    contrast: f64,
) -> PyResult<Outputs<'py>> {
    let shape = planes.shape();
    if shape[0] != 3 || shape[1] == 0 || shape[2] == 0 || cover.shape() != &shape[1..] {
        return Err(PyValueError::new_err(
            "planes must be (3, H, W) and cover (H, W), both nonempty",
        ));
    }
    if affine.shape() != [2, 3] || size < 3 || border.shape() != [size, size] {
        return Err(PyValueError::new_err(
            "affine must be (2, 3), size at least 3, and border (size, size)",
        ));
    }
    if !contrast.is_finite() || contrast <= 0.0 {
        return Err(PyValueError::new_err("contrast must be positive and finite"));
    }
    let a: Vec<f64> = affine.as_array().iter().copied().collect();
    if a.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("affine map must be finite"));
    }
    let a: [f64; 6] = a.try_into().unwrap();
    // Copy the borrowed arrays before detaching: another thread may write them meanwhile.
    let planes = Planes {
        data: planes.as_array().iter().copied().collect(),
        count: 3,
        height: shape[1],
        width: shape[2],
    };
    let cover = Planes {
        data: cover.as_array().iter().copied().collect(),
        count: 1,
        height: shape[1],
        width: shape[2],
    };
    let border: Vec<bool> = border.as_array().iter().copied().collect();
    let (ev, w) = py.detach(move || {
        let ev = measure(&planes, &cover, &a, size, contrast);
        let w = weights(&ev, size, &border);
        (ev, w)
    });
    Ok((
        PyArray1::from_vec(py, ev.step),
        PyArray1::from_vec(py, ev.scale),
        PyArray1::from_vec(py, ev.noise),
        PyArray1::from_vec(py, ev.keep),
        PyArray1::from_vec(py, ev.region),
        PyArray1::from_vec(py, w).reshape([size, size])?,
    ))
}

/// Module colors on and around the border of an n-grid, in the (n + 2)-grid: 1 white, 0 black, -1 unknown.
fn ring_expectation(n: usize, turn: usize, left_bar: bool) -> Vec<i8> {
    let big = n + 2;
    let mut e = vec![-1i8; big * big];
    for r in 0..big {
        for c in 0..big {
            if r == 0 || c == 0 || r == big - 1 || c == big - 1 {
                e[r * big + c] = 1;
                continue;
            }
            let (row, col) = (r - 1, c - 1);
            let on_ring = row == 0 || col == 0 || row == n - 1 || col == n - 1;
            if !on_ring || (!left_bar && col == 0) {
                continue;
            }
            // np.rot90(spec.border(), turn): step back to the unturned pattern
            let (mut pr, mut pc) = (row, col);
            for _ in 0..turn {
                let (nr, nc) = (pc, n - 1 - pr);
                pr = nr;
                pc = nc;
            }
            let black = pc == 0 || pr == n - 1 || (pr == 0 && pc % 2 == 0) || (pc == n - 1 && pr % 2 == 1);
            e[r * big + c] = if black { 0 } else { 1 };
        }
    }
    e
}

/// Clipped step-likelihood border score of one grid at each turn in `expect`.
pub fn border_votes(planes: &Planes, a: &[f64; 6], n: usize, expect: &[Vec<i8>], clip: f64) -> Vec<f64> {
    let big = n + 2;
    let (pairs, _) = edges(big);
    let s: Vec<f64> = steps(planes, a, big)
        .iter()
        .map(|e| (e[0] as f64 + e[1] as f64 + e[2] as f64) / 3.0)
        .collect();
    let mut mag: Vec<f64> = s.iter().map(|x| x.abs()).collect();
    mag.sort_by(f64::total_cmp);
    let sc = percentile(&mag, 90.0).max(0.02);
    let noise = 0.25 * sc;
    let ll: Vec<[[f64; 2]; 2]> = s
        .iter()
        .map(|&x| {
            let mut out = [[0.0; 2]; 2];
            for (p, row) in out.iter_mut().enumerate() {
                for (q, v) in row.iter_mut().enumerate() {
                    let g = (-0.5 * ((x - sc * (q as f64 - p as f64)) / noise).powi(2)).exp() / noise;
                    *v = ((1.0 - OUTLIER) * g + OUTLIER / (4.0 * sc)).ln();
                }
            }
            out
        })
        .collect();
    expect
        .iter()
        .map(|e| {
            let mut total = 0.0;
            for (i, &(p, q)) in pairs.iter().enumerate() {
                let (x, y) = (e[p], e[q]);
                if x < 0 || y < 0 {
                    continue;
                }
                let l = &ll[i];
                let norm = logaddexp(logaddexp(logaddexp(l[0][0], l[0][1]), l[1][0]), l[1][1]) - 4f64.ln();
                total += (l[x as usize][y as usize] - norm).clamp(-clip, clip);
            }
            total
        })
        .collect()
}

/// Border evidence from boundary steps for K grids: (4, K) nats, turn-major; without the left bar only
/// turn 0 is scored and the rest are -inf. See `dmrs.reference.steps.step_border`.
#[pyfunction]
#[pyo3(signature = (planes, affine, size, left_bar=true, clip=2.0))]
pub fn step_border<'py>(
    py: Python<'py>,
    planes: PyReadonlyArray3<'py, f32>,
    affine: PyReadonlyArray3<'py, f64>,
    size: usize,
    left_bar: bool,
    clip: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = planes.shape();
    if shape[0] != 3 || shape[1] == 0 || shape[2] == 0 {
        return Err(PyValueError::new_err("planes must be (3, H, W), nonempty"));
    }
    if affine.shape()[1..] != [2, 3] || !(10..=26).contains(&size) || size % 2 != 0 {
        return Err(PyValueError::new_err(
            "expected (K, 2, 3) affine maps and a supported square size",
        ));
    }
    if !clip.is_finite() || clip <= 0.0 {
        return Err(PyValueError::new_err("clip must be positive and finite"));
    }
    let a: Vec<f64> = affine.as_array().iter().copied().collect();
    if a.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("affine maps must be finite"));
    }
    let planes = Planes {
        data: planes.as_array().iter().copied().collect(),
        count: 3,
        height: shape[1],
        width: shape[2],
    };
    let turns = if left_bar { 4 } else { 1 };
    let expect: Vec<Vec<i8>> = (0..turns).map(|t| ring_expectation(size, t, left_bar)).collect();
    let k = a.len() / 6;
    let votes: Vec<Vec<f64>> = py.detach(move || {
        a.chunks(6)
            .map(|m| border_votes(&planes, &m.try_into().unwrap(), size, &expect, clip))
            .collect()
    });
    let mut out = vec![f64::NEG_INFINITY; 4 * k];
    for (j, v) in votes.iter().enumerate() {
        for (t, x) in v.iter().enumerate() {
            out[t * k + j] = *x;
        }
    }
    Ok(PyArray1::from_vec(py, out).reshape([4, k])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_matches_numpy_linear() {
        let v = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(percentile(&v, 50.0), 3.0);
        assert!((percentile(&v, 90.0) - 6.8).abs() < 1e-12);
        assert_eq!(percentile(&[5.0], 30.0), 5.0);
        assert_eq!(percentile(&[], 90.0), 0.0);
    }

    #[test]
    fn logaddexp_is_stable() {
        assert!((logaddexp(0.0, 0.0) - 2f64.ln()).abs() < 1e-15);
        assert!((logaddexp(1000.0, 0.0) - 1000.0).abs() < 1e-12);
        assert!((logaddexp(-3.0, 2.0) - (2.0 + (-5f64).exp().ln_1p())).abs() < 1e-15);
    }

    #[test]
    fn principal_finds_the_largest_axis() {
        let d = [0.6, -0.8, 0.0];
        let mut m = [[0.0; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                m[k][l] = 5.0 * d[k] * d[l] + if k == l { 0.1 } else { 0.0 };
            }
        }
        let u = principal(m);
        let dot: f64 = (0..3).map(|k| u[k] * d[k]).sum();
        assert!((dot.abs() - 1.0).abs() < 1e-12);
        let u = principal([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]]);
        assert_eq!(u.map(f64::abs), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn sampling_replicates_the_border() {
        let p = Planes { data: vec![0.0, 1.0, 2.0, 3.0], count: 1, height: 2, width: 2 };
        let mut s = [0f32];
        p.sample(0.5, 0.5, &mut s);
        assert_eq!(s[0], 1.5);
        p.sample(-4.0, 7.0, &mut s);
        assert_eq!(s[0], 2.0);
    }

    #[test]
    fn a_flat_image_gives_no_evidence() {
        let (h, w, n) = (60, 60, 10);
        let planes = Planes { data: vec![5.0; 3 * h * w], count: 3, height: h, width: w };
        let cover = Planes { data: vec![0.0; h * w], count: 1, height: h, width: w };
        let a = [5.0, 0.0, 30.0, 0.0, 5.0, 30.0];
        let ev = measure(&planes, &cover, &a, n, 2.0);
        assert!(ev.keep.iter().all(|k| !k));
        let border = vec![false; n * n];
        assert!(weights(&ev, n, &border).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn a_clean_pattern_reads_its_modules() {
        let (n, px) = (10usize, 6usize);
        let (h, w) = (n * px + 20, n * px + 20);
        // A fixed pseudo-random pattern: about half the boundaries are transitions, as in a real symbol.
        let white = |r: usize, c: usize| (r * 7919 + c * 104729 + r * c * 31).wrapping_mul(2654435761) >> 7 & 1 == 0;
        let mut data = vec![0f32; 3 * h * w];
        for y in 0..h {
            for x in 0..w {
                let inside = (10..10 + n * px).contains(&y) && (10..10 + n * px).contains(&x);
                let v = if inside && !white((y - 10) / px, (x - 10) / px) { 3.0 } else { 5.0 };
                for k in 0..3 {
                    data[k * h * w + y * w + x] = v;
                }
            }
        }
        let planes = Planes { data, count: 3, height: h, width: w };
        let cover = Planes { data: vec![0.0; h * w], count: 1, height: h, width: w };
        let mid = (10 + n * px / 2) as f64 - 0.5;
        let a = [px as f64, 0.0, mid, 0.0, px as f64, mid];
        let ev = measure(&planes, &cover, &a, n, 2.0);
        let border: Vec<bool> = (0..n * n).map(|i| !white(i / n, i % n)).collect();
        let out = weights(&ev, n, &border);
        for r in 1..n - 1 {
            for c in 1..n - 1 {
                let x = out[r * n + c];
                assert!(x != 0.0 && (x < 0.0) == white(r, c), "module ({r}, {c}) = {x}");
            }
        }
    }
}
