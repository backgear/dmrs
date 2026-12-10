//! Prototype affine border scoring against owned integral maps.
//! Image preparation remains the shared OpenCV pipeline in Python.

use numpy::{PyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyclass(frozen, module = "dmrs._native")]
pub struct NativeMaps {
    norm: Vec<f64>,
    bad: Vec<f64>,
    step: Vec<f64>,
    width: usize,
    height: usize,
    pitch: f64,
}

fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}


/// Is border module (row, col) black when the symbol is turned `turn` counter-clockwise quarter turns,
/// as `np.rot90(spec.border(), turn)` gives it?
fn border_black(size: usize, turn: usize, row: usize, col: usize) -> bool {
    let (mut r, mut c) = (row, col);
    for _ in 0..turn % 4 {
        // np.rot90(M)[i, j] = M[j, n - 1 - i]
        let (nr, nc) = (c, size - 1 - r);
        r = nr;
        c = nc;
    }
    c == 0 || r == size - 1 || (r == 0 && c % 2 == 0) || (c == size - 1 && r % 2 == 1)
}

/// The border cells, centered (in `np.nonzero(placing)` order), and their colors (true = black) at each turn.
struct Ring {
    cells: Vec<(f64, f64)>,
    black: Vec<Vec<bool>>,
}

fn ring(size: usize, left_bar: bool, turns: usize) -> Ring {
    let mut cells = Vec::new();
    let mut index = Vec::new();
    for row in 0..size {
        for col in 0..size {
            if (!left_bar && col == 0) || (row != 0 && row != size - 1 && col != 0 && col != size - 1) {
                continue;
            }
            cells.push((col as f64 - size as f64 / 2.0 + 0.5, row as f64 - size as f64 / 2.0 + 0.5));
            index.push((row, col));
        }
    }
    let black = (0..turns)
        .map(|t| index.iter().map(|&(r, c)| border_black(size, t, r, c)).collect())
        .collect();
    Ring { cells, black }
}

const HALVINGS: usize = 6;
const ITERATIONS: usize = 60;
const LINEAR_STEP: f64 = 0.03;
const SHIFT_STEP: f64 = 0.25;

/// Indices from `order` whose centers are at least `apart` px from every earlier pick.
fn spread(a: &[[f64; 6]], order: &[usize], count: usize, apart: f64) -> Vec<usize> {
    let mut picked: Vec<usize> = Vec::new();
    for &i in order {
        if picked
            .iter()
            .all(|&j| (a[i][2] - a[j][2]).hypot(a[i][5] - a[j][5]) >= apart)
        {
            picked.push(i);
            if picked.len() == count {
                break;
            }
        }
    }
    picked
}

/// Start affines in the reference order: dv, du, degree, scale, aspect, shear.
#[allow(clippy::too_many_arguments)]
fn start_grids(
    center: (f64, f64),
    module_px: f64,
    reach: f64,
    step: f64,
    degrees: &[f64],
    scales: &[f64],
    aspects: &[f64],
    shears: &[f64],
) -> Vec<[f64; 6]> {
    // np.arange(-reach, reach + 1e-9, step): start + i * step
    let count = ((reach + 1e-9 - -reach) / step).ceil().max(0.0) as usize;
    let offs: Vec<f64> = (0..count).map(|i| -reach + i as f64 * step).collect();
    let mut out = Vec::new();
    for &dv in &offs {
        for &du in &offs {
            for &deg in degrees {
                let t = deg.to_radians();
                let (c, s) = (t.cos(), t.sin());
                for &sc in scales {
                    let m = module_px * sc;
                    for &a in aspects {
                        let r = a.sqrt();
                        for &h in shears {
                            let (k00, k01, k11) = (1.0 / r, h * r, r);
                            out.push([
                                m * c * k00,
                                m * (c * k01 - s * k11),
                                center.0 + du * module_px,
                                m * s * k00,
                                m * (s * k01 + c * k11),
                                center.1 + dv * module_px,
                            ]);
                        }
                    }
                }
            }
        }
    }
    out
}

impl NativeMaps {
    fn mean(&self, ii: &[f64], x0: usize, y0: usize, x1: usize, y1: usize, area: f64) -> f64 {
        let stride = self.width + 1;
        (ii[y1 * stride + x1] - ii[y0 * stride + x1] - ii[y1 * stride + x0] + ii[y0 * stride + x0])
            / area
    }

    fn sample(&self, x: f64, y: f64, pitch: f64) -> f64 {
        let x = x.round_ties_even();
        let y = y.round_ties_even();
        let radius = (pitch * 0.25).trunc().max(1.0);
        let x0 = (x - radius).clamp(0.0, self.width as f64) as usize;
        let x1 = (x + radius + 1.0).clamp(0.0, self.width as f64) as usize;
        let y0 = (y - radius).clamp(0.0, self.height as f64) as usize;
        let y1 = (y + radius + 1.0).clamp(0.0, self.height as f64) as usize;
        let area = ((x1 - x0) * (y1 - y0)).max(1) as f64;
        if self.mean(&self.bad, x0, y0, x1, y1, area) > 0.1
            || self.mean(&self.step, x0, y0, x1, y1, area) > 0.2
        {
            return 0.0;
        }
        let normalized = self.mean(&self.norm, x0, y0, x1, y1, area);
        let q = 1.0 / (1.0 + ((normalized - 0.5) / 0.09).exp());
        let one = q * 0.97 + (1.0 - q) * 0.03;
        let zero = q * 0.08 + (1.0 - q) * 0.92;
        (one.ln() - zero.ln()).clamp(-20.0, 20.0)
    }

    /// Best border score over the ring's turns (the first on ties), and that turn. Samples are read once.
    fn best_turn(&self, a: &[f64], ring: &Ring, pitch: f64) -> (f64, usize) {
        let llr: Vec<f64> = ring
            .cells
            .iter()
            .map(|&(col, row)| self.sample(a[0] * col + a[1] * row + a[2], a[3] * col + a[4] * row + a[5], pitch))
            .collect();
        let mut best = (f64::NEG_INFINITY, 0);
        for (k, black) in ring.black.iter().enumerate() {
            let s: f64 = llr
                .iter()
                .zip(black)
                .map(|(&l, &b)| std::f64::consts::LN_2 - softplus(if b { -l } else { l }))
                .sum();
            if s > best.0 {
                best = (s, k);
            }
        }
        best
    }

    /// Coordinate ascent on the six entries, as `dmrs.reference.affine.climb`.
    fn climb(
        &self,
        start: [f64; 6],
        cells: &Ring,
        module_px: f64,
    ) -> (f64, usize, [f64; 6]) {
        let mut a = start;
        let mut steps = [
            LINEAR_STEP * module_px,
            LINEAR_STEP * module_px,
            SHIFT_STEP * module_px,
            LINEAR_STEP * module_px,
            LINEAR_STEP * module_px,
            SHIFT_STEP * module_px,
        ];
        let (mut best, mut turn) = self.best_turn(&a, cells, self.pitch);
        let mut halvings = 0;
        for _ in 0..ITERATIONS {
            let mut top = (best, turn, a, false);
            for i in 0..6 {
                for sign in [-1.0, 1.0] {
                    let mut c = a;
                    c[i] += sign * steps[i];
                    let (s, k) = self.best_turn(&c, cells, self.pitch);
                    if s > top.0 {
                        top = (s, k, c, true);
                    }
                }
            }
            if top.3 {
                (best, turn, a) = (top.0, top.1, top.2);
            } else {
                for x in steps.iter_mut() {
                    *x *= 0.5;
                }
                halvings += 1;
                if halvings == HALVINGS {
                    break;
                }
            }
        }
        (best, turn, a)
    }

    fn score(&self, a: &[f64], cells: &[(f64, f64, bool)], pitch: f64) -> f64 {
        cells
            .iter()
            .map(|&(col, row, black)| {
                let x = a[0] * col + a[1] * row + a[2];
                let y = a[3] * col + a[4] * row + a[5];
                let llr = self.sample(x, y, pitch);
                std::f64::consts::LN_2 - softplus(if black { -llr } else { llr })
            })
            .sum()
    }
}

#[pymethods]
impl NativeMaps {
    #[new]
    fn new(
        norm: PyReadonlyArray2<'_, f64>,
        bad: PyReadonlyArray2<'_, f64>,
        step: PyReadonlyArray2<'_, f64>,
        module_px: f64,
    ) -> PyResult<Self> {
        let shape = norm.shape();
        if shape[0] < 2
            || shape[1] < 2
            || bad.shape() != shape
            || step.shape() != shape
            || !module_px.is_finite()
            || module_px <= 0.0
        {
            return Err(PyValueError::new_err(
                "maps must have matching integral-image shapes and positive finite pitch",
            ));
        }
        let norm: Vec<f64> = norm.as_array().iter().copied().collect();
        let bad: Vec<f64> = bad.as_array().iter().copied().collect();
        let step: Vec<f64> = step.as_array().iter().copied().collect();
        if norm.iter().chain(&bad).chain(&step).any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("integral maps must be finite"));
        }
        Ok(Self {
            norm,
            bad,
            step,
            width: shape[1] - 1,
            height: shape[0] - 1,
            pitch: module_px,
        })
    }

    /// Score phase-aligned whole-module offsets, then refine position, scale and turn.
    /// Sampling uses the nominal pitch, as in BorderScan.scores_affine.
    #[pyo3(signature = (center, grid, size=10, left_bar=true, budget=None))]
    fn phase_places(
        &self,
        py: Python<'_>,
        center: (f64, f64),
        grid: (f64, f64, f64),
        size: usize,
        left_bar: bool,
        budget: Option<f64>,
    ) -> PyResult<(Vec<(f64, f64, f64, f64, f64, usize)>, bool)> {
        let (cx, cy) = center;
        let (m, bx, by) = grid;
        if ![cx, cy, m, bx, by].iter().all(|v| v.is_finite())
            || m <= 0.0
            || !(10..=26).contains(&size)
            || size % 2 != 0
            || budget.is_some_and(|b| !b.is_finite())
        {
            return Err(PyValueError::new_err(
                "finite center/grid/budget, positive pitch and even size 10..26 required",
            ));
        }
        Ok(py.detach(|| {
            let started = std::time::Instant::now();
            let expired = || budget.is_some_and(|b| started.elapsed().as_secs_f64() > b);
            let half = size as f64 / 2.0;
            let x = bx + ((cx - half * m - bx) / m).round_ties_even() * m + half * m;
            let y = by + ((cy - half * m - by) / m).round_ties_even() * m + half * m;
            let mut centers: Vec<(f64, f64)> = (-2..=2)
                .flat_map(|i| (-2..=2).map(move |j| (x + i as f64 * m, y + j as f64 * m)))
                .collect();
            centers.sort_by(|a, b| {
                (a.0 - cx)
                    .hypot(a.1 - cy)
                    .total_cmp(&(b.0 - cx).hypot(b.1 - cy))
            });
            let mut cells = Vec::new();
            for row in 0..size {
                for col in 0..size {
                    if (!left_bar && col == 0)
                        || (row != 0 && row != size - 1 && col != 0 && col != size - 1)
                    {
                        continue;
                    }
                    let mut expect = [false; 4];
                    for (turn, black) in expect.iter_mut().enumerate() {
                        let (mut r, mut c) = (row, col);
                        // np.rot90(border, turn)[row, col].
                        for _ in 0..turn {
                            (r, c) = (c, size - 1 - r);
                        }
                        *black = c == 0
                            || r == size - 1
                            || (r == 0 && c % 2 == 0)
                            || (c == size - 1 && r % 2 == 1);
                    }
                    cells.push((col as f64 - half + 0.5, row as f64 - half + 0.5, expect));
                }
            }
            let evaluate = |x: f64, y: f64, pitch: f64, degrees: f64| {
                let (s, c) = degrees.to_radians().sin_cos();
                let mut scores = [0.0; 4];
                for &(u, v, expect) in &cells {
                    let llr = self.sample(
                        x + pitch * (c * u - s * v),
                        y + pitch * (s * u + c * v),
                        self.pitch,
                    );
                    for k in 0..if left_bar { 4 } else { 1 } {
                        scores[k] +=
                            std::f64::consts::LN_2 - softplus(if expect[k] { -llr } else { llr });
                    }
                }
                let mut k = 0;
                for i in 1..if left_bar { 4 } else { 1 } {
                    if scores[i] > scores[k] {
                        k = i;
                    }
                }
                (scores[k], x, y, pitch, degrees, k)
            };
            let mut rows = Vec::new();
            let mut best = None;
            for (x, y) in centers {
                if !rows.is_empty() && expired() {
                    return (rows, true);
                }
                let row = evaluate(x, y, m, 0.0);
                if best.is_none_or(|b: (f64, f64, f64, f64, f64, usize)| row.0 > b.0) {
                    best = Some(row);
                }
                rows.push(row);
            }
            let (_, x, y, _, _, _) = best.unwrap();
            let mut offsets: Vec<(f64, f64)> = (-2..=2)
                .flat_map(|i| (-2..=2).map(move |j| (i as f64 * 0.125 * m, j as f64 * 0.125 * m)))
                .collect();
            offsets.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)));
            for degrees in [0.0, -1.0, 1.0] {
                for scale in [1.0, 0.98, 1.02] {
                    for &(dx, dy) in &offsets {
                        if expired() {
                            return (rows, true);
                        }
                        rows.push(evaluate(x + dx, y + dy, m * scale, degrees));
                    }
                }
            }
            (rows, false)
        }))
    }

    /// Border scores of K grids at each quarter turn, (4, K) flattened row-major: turn-major.
    /// Sampling uses the nominal pitch, as in BorderScan.scores_affine_turns.
    #[pyo3(signature = (affine, size=10))]
    fn scores_affine_turns<'py>(
        &self,
        py: Python<'py>,
        affine: PyReadonlyArray3<'py, f64>,
        size: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if affine.shape()[1..] != [2, 3] || !(10..=26).contains(&size) || size % 2 != 0 {
            return Err(PyValueError::new_err(
                "expected (K,2,3) affine maps and supported even size 10..26",
            ));
        }
        let a: Vec<f64> = affine.as_array().iter().copied().collect();
        if a.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("affine maps must be finite"));
        }
        let r = ring(size, true, 4);
        let out = py.detach(|| {
            let mut out = vec![0.0; a.len() / 6 * 4];
            let k = a.len() / 6;
            for (j, m) in a.chunks(6).enumerate() {
                for (t, black) in r.black.iter().enumerate() {
                    let cells: Vec<(f64, f64, bool)> =
                        r.cells.iter().zip(black).map(|(&(u, v), &b)| (u, v, b)).collect();
                    out[t * k + j] = self.score(m, &cells, self.pitch);
                }
            }
            out
        });
        Ok(PyArray1::from_vec(py, out))
    }

    /// Affine border search around `center`: rank start grids, climb the best `starts` (at least half a
    /// module apart), and return up to `keep` distinct results as (score, turn, 2x3 entries), best first.
    /// The native counterpart of `dmrs.reference.affine.affine_places`.
    #[pyo3(signature = (center, size=10, left_bar=true, reach=2.5, step=0.25, degrees=vec![0.0],
                        scales=vec![1.0], aspects=vec![1.0], shears=vec![0.0], starts=25, keep=10,
                        threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn affine_places(
        &self,
        py: Python<'_>,
        center: (f64, f64),
        size: usize,
        left_bar: bool,
        reach: f64,
        step: f64,
        degrees: Vec<f64>,
        scales: Vec<f64>,
        aspects: Vec<f64>,
        shears: Vec<f64>,
        starts: usize,
        keep: usize,
        threads: usize,
    ) -> PyResult<Vec<(f64, usize, [f64; 6])>> {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !(10..=26).contains(&size)
            || size % 2 != 0
            || !center.0.is_finite()
            || !center.1.is_finite()
            || !reach.is_finite()
            || reach < 0.0
            || !step.is_finite()
            || step <= 0.0
            || degrees.is_empty()
            || scales.is_empty()
            || aspects.is_empty()
            || shears.is_empty()
            || !finite(&degrees)
            || !finite(&shears)
            || scales.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || aspects.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || starts == 0
            || keep == 0
            || threads == 0
        {
            return Err(PyValueError::new_err(
                "affine_places: supported even size, finite center, reach >= 0, step > 0, nonempty \
                 finite degrees and shears, positive scales and aspects, and positive counts",
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let module_px = self.pitch;
        let cells = ring(size, left_bar, if left_bar { 4 } else { 1 });
        Ok(py.detach(|| {
            pool.install(|| {
                let grid =
                    start_grids(center, module_px, reach, step, &degrees, &scales, &aspects, &shears);
                let score: Vec<f64> = grid
                    .par_iter()
                    .map(|a| self.best_turn(a, &cells, module_px).0)
                    .collect();
                let mut order: Vec<usize> = (0..grid.len()).collect();
                order.sort_by(|&i, &j| score[j].total_cmp(&score[i])); // stable: ties keep start order
                let picked = spread(&grid, &order, starts, 0.5 * module_px);
                let mut out: Vec<(f64, usize, [f64; 6])> = picked
                    .par_iter()
                    .map(|&i| self.climb(grid[i], &cells, module_px))
                    .collect();
                out.sort_by(|x, y| y.0.total_cmp(&x.0));
                let found: Vec<[f64; 6]> = out.iter().map(|r| r.2).collect();
                let all: Vec<usize> = (0..out.len()).collect();
                spread(&found, &all, keep, 0.5 * module_px)
                    .into_iter()
                    .map(|i| out[i])
                    .collect()
            })
        }))
    }

    /// Return border scores, keeping the input hypothesis order. No Python callbacks.
    #[pyo3(signature = (affine, size=10, left_bar=true, threads=1, module_px=None))]
    fn scores_affine<'py>(
        &self,
        py: Python<'py>,
        affine: PyReadonlyArray3<'py, f64>,
        size: usize,
        left_bar: bool,
        threads: usize,
        module_px: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if affine.shape()[1..] != [2, 3]
            || !(10..=26).contains(&size)
            || size % 2 != 0
            || threads == 0
        {
            return Err(PyValueError::new_err(
                "expected (K,2,3) affine maps, supported even size 10..26, and positive threads",
            ));
        }
        let pitch = module_px.unwrap_or(self.pitch);
        if !pitch.is_finite() || pitch <= 0.0 {
            return Err(PyValueError::new_err(
                "sampling pitch must be positive and finite",
            ));
        }
        let a: Vec<f64> = affine.as_array().iter().copied().collect();
        if a.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("affine maps must be finite"));
        }
        let mut cells = Vec::new();
        for row in 0..size {
            for col in 0..size {
                if (!left_bar && col == 0)
                    || (row != 0 && row != size - 1 && col != 0 && col != size - 1)
                {
                    continue;
                }
                let black = col == 0
                    || row == size - 1
                    || (row == 0 && col % 2 == 0)
                    || (col == size - 1 && row % 2 == 1);
                cells.push((
                    col as f64 - size as f64 / 2.0 + 0.5,
                    row as f64 - size as f64 / 2.0 + 0.5,
                    black,
                ));
            }
        }
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        } else {
            None
        };
        let scores = py.detach(|| match pool {
            Some(p) => p.install(|| {
                a.par_chunks(6)
                    .map(|m| self.score(m, &cells, pitch))
                    .collect::<Vec<_>>()
            }),
            None => a
                .chunks(6)
                .map(|m| self.score(m, &cells, pitch))
                .collect::<Vec<_>>(),
        });
        Ok(PyArray1::from_vec(py, scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn border_turns_follow_rot90() {
        let n = 10;
        for r in 0..n {
            for c in 0..n {
                // np.rot90(M)[i, j] = M[j, n - 1 - i]; four turns come back to the start
                assert_eq!(border_black(n, 1, r, c), border_black(n, 0, c, n - 1 - r));
                assert_eq!(border_black(n, 4, r, c), border_black(n, 0, r, c));
            }
        }
        // turn 0: solid left bar and bottom row, alternating top row and right column
        assert!(border_black(n, 0, 5, 0) && border_black(n, 0, n - 1, 5));
        assert!(border_black(n, 0, 0, 2) && !border_black(n, 0, 0, 3));
        assert!(border_black(n, 0, 3, n - 1) && !border_black(n, 0, 4, n - 1));
    }

    #[test]
    fn the_ring_has_every_border_module_once() {
        let r = ring(10, true, 4);
        assert_eq!(r.cells.len(), 36);
        assert_eq!(r.black.len(), 4);
        assert_eq!(ring(10, false, 1).cells.len(), 26);
    }

    #[test]
    fn start_grids_enumerate_like_numpy_arange() {
        let g = start_grids((0.0, 0.0), 5.0, 1.0, 0.5, &[0.0], &[1.0], &[1.0], &[0.0]);
        assert_eq!(g.len(), 25); // np.arange(-1, 1 + 1e-9, 0.5) has 5 entries
        assert_eq!(g[0], [5.0, 0.0, -5.0, 0.0, 5.0, -5.0]);
        assert_eq!(g[24][2], 5.0);
    }
}
