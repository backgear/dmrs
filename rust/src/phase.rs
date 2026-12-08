//! Recover a periodic edge grid without allocating complex exponential matrices.
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn wave(weights: &[f64], origin: f64, pitch: f64) -> (f64, f64) {
    let omega = std::f64::consts::TAU / pitch;
    weights
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(re, im), (i, w)| {
            let (s, c) = ((origin + i as f64) * omega).sin_cos();
            (re + w * c, im + w * s)
        })
}

pub fn estimate(
    wx: &[f64],
    wy: &[f64],
    x0: f64,
    y0: f64,
    pitch: f64,
    spread: f64,
    steps: usize,
) -> (f64, f64, f64, f64) {
    let total: f64 = wx.iter().chain(wy).sum();
    if total == 0.0 {
        return (pitch, 0.0, 0.0, 0.0);
    }
    let delta = pitch * 2.0 * spread / (steps - 1) as f64;
    let first = pitch * (1.0 - spread);
    let power: Vec<f64> = (0..steps)
        .map(|i| {
            let m = first + i as f64 * delta;
            let (xr, xi) = wave(wx, x0, m);
            let (yr, yi) = wave(wy, y0, m);
            xr * xr + xi * xi + yr * yr + yi * yi
        })
        .collect();
    let mut k = 0;
    for i in 1..steps {
        if power[i] > power[k] {
            k = i;
        }
    }
    let mut m = first + k as f64 * delta;
    if k > 0 && k + 1 < steps {
        let d = power[k - 1] - 2.0 * power[k] + power[k + 1];
        if d < 0.0 {
            m += 0.5 * (power[k - 1] - power[k + 1]) / d * delta;
        }
    }
    let (xr, xi) = wave(wx, x0, m);
    let (yr, yi) = wave(wy, y0, m);
    (
        m,
        xi.atan2(xr) / std::f64::consts::TAU * m,
        yi.atan2(yr) / std::f64::consts::TAU * m,
        (xr.hypot(xi) + yr.hypot(yi)) / (total + 1e-9),
    )
}

#[pyfunction]
#[pyo3(signature = (wx, wy, x0, y0, pitch, spread=0.06, steps=31))]
pub fn edge_phases(
    py: Python<'_>,
    wx: PyReadonlyArray1<'_, f64>,
    wy: PyReadonlyArray1<'_, f64>,
    x0: f64,
    y0: f64,
    pitch: f64,
    spread: f64,
    steps: usize,
) -> PyResult<(f64, f64, f64, f64)> {
    let wx: Vec<f64> = wx.as_array().iter().copied().collect();
    let wy: Vec<f64> = wy.as_array().iter().copied().collect();
    if wx.is_empty()
        || wy.is_empty()
        || wx.iter().chain(&wy).any(|v| !v.is_finite() || *v < 0.0)
        || ![x0, y0, pitch, spread].iter().all(|v| v.is_finite())
        || pitch <= 0.0
        || spread <= 0.0
        || spread >= 1.0
        || steps < 3
    {
        return Err(PyValueError::new_err("finite nonnegative edge weights, positive pitch, 0 < spread < 1 and steps >= 3 required"));
    }
    Ok(py.detach(|| estimate(&wx, &wy, x0, y0, pitch, spread, steps)))
}
