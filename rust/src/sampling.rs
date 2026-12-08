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
        (zero.ln() - one.ln()).clamp(-20.0, 20.0)
    }

    fn score(&self, a: &[f64], cells: &[(f64, f64, bool)], pitch: f64) -> f64 {
        cells
            .iter()
            .map(|&(col, row, black)| {
                let x = a[0] * col + a[1] * row + a[2];
                let y = a[3] * col + a[4] * row + a[5];
                let llr = self.sample(x, y, pitch);
                std::f64::consts::LN_2 - softplus(if black { llr } else { -llr })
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
                            std::f64::consts::LN_2 - softplus(if expect[k] { llr } else { -llr });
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
