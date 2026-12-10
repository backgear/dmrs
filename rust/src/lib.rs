//! Decode codewords without holding the GIL. Copy inputs before detaching:
//! another Python thread must not be able to change the arrays during a read.
mod regret;
mod sampling;
mod filters;
mod phase;
mod steps;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn inputs(
    llr: &PyReadonlyArray1<'_, f64>,
    gb: &PyReadonlyArray2<'_, u8>,
) -> PyResult<(Vec<f64>, Vec<u8>, usize, usize)> {
    let (k, m) = (gb.shape()[0], gb.shape()[1]);
    let y: Vec<f64> = llr.as_array().iter().copied().collect();
    let g: Vec<u8> = gb.as_array().iter().copied().collect();
    if k == 0 || k > m || k > u16::MAX as usize || m % 8 != 0 || y.len() != m {
        return Err(PyValueError::new_err(
            "incompatible LLR and generator dimensions",
        ));
    }
    if y.iter().any(|x| !x.is_finite()) || g.iter().any(|&x| x > 1) {
        return Err(PyValueError::new_err(
            "LLRs must be finite and generator must be binary",
        ));
    }
    // Reject deficient matrices before the decoder indexes its basis rows.
    let mut a = g.clone();
    let mut rank = 0;
    for c in 0..m {
        if let Some(p) = (rank..k).find(|&r| a[r * m + c] != 0) {
            for j in 0..m {
                a.swap(rank * m + j, p * m + j);
            }
            for r in rank + 1..k {
                if a[r * m + c] != 0 {
                    for j in c..m {
                        a[r * m + j] ^= a[rank * m + j];
                    }
                }
            }
            rank += 1;
            if rank == k {
                break;
            }
        }
    }
    if rank != k {
        return Err(PyValueError::new_err("generator must have full row rank"));
    }
    Ok((y, g, k, m))
}

/// Copy and validate an optional (K/8, 256) per-codeword boost table.
fn table(boost: &Option<PyReadonlyArray2<'_, f64>>, k: usize) -> PyResult<Option<Vec<f64>>> {
    let Some(t) = boost else { return Ok(None) };
    if k % 8 != 0 || t.shape() != [k / 8, 256] {
        return Err(PyValueError::new_err(
            "boost table must have one row of 256 values per data codeword",
        ));
    }
    let v: Vec<f64> = t.as_array().iter().copied().collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("boost values must be finite"));
    }
    Ok(Some(v))
}

type Ranked<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<u8>>,
    usize,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    bool,
);

/// Best-first search for flip patterns up to `order`. With `window` (adjusted-regret units, twice nats) it
/// returns every codeword within that of the best, at most `top_k`; the last result says whether `top_k`
/// cut the answer short. Without it, the best `top_k`.
#[pyfunction]
#[pyo3(signature = (llr, gb, order=6, top_k=5, threads=1, window=None, boost=None))]
fn regret_decode<'py>(
    py: Python<'py>,
    llr: PyReadonlyArray1<'py, f64>,
    gb: PyReadonlyArray2<'py, u8>,
    order: usize,
    top_k: usize,
    threads: usize,
    window: Option<f64>,
    boost: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Ranked<'py>> {
    if order > 6 || top_k == 0 || threads == 0 {
        return Err(PyValueError::new_err(
            "order must be 0..6; top_k and threads must be positive",
        ));
    }
    if window.map_or(false, |w| !(w >= 0.0) || !w.is_finite()) {
        return Err(PyValueError::new_err("window must be finite and nonnegative"));
    }
    let (y, g, k, m) = inputs(&llr, &gb)?;
    let tab = table(&boost, k)?;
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
    let out = py.detach(move || match pool {
        Some(p) => p.install(|| regret::decode(&y, &g, k, m, order, top_k, true, window, tab.as_deref())),
        None => regret::decode(&y, &g, k, m, order, top_k, false, window, tab.as_deref()),
    });
    let n = out.regrets.len();
    Ok((
        PyArray1::from_vec(py, out.regrets),
        PyArray1::from_vec(py, out.cws).reshape([n, m / 8])?,
        out.examined,
        PyArray1::from_vec(py, out.ranks),
        PyArray1::from_vec(py, out.ties).reshape([n, 8])?,
        out.capped,
    ))
}

#[pyfunction]
#[pyo3(signature = (llr, gb, target, cap=20_000_000))]
fn regret_locate(
    py: Python<'_>,
    llr: PyReadonlyArray1<'_, f64>,
    gb: PyReadonlyArray2<'_, u8>,
    target: PyReadonlyArray1<'_, u8>,
    cap: usize,
) -> PyResult<(i64, f64, i64)> {
    let (y, g, k, m) = inputs(&llr, &gb)?;
    let t: Vec<u8> = target.as_array().iter().copied().collect();
    if t.len() != m || t.iter().any(|&x| x > 1) || cap == 0 {
        return Err(PyValueError::new_err(
            "target must contain m bits and cap must be positive",
        ));
    }
    Ok(py.detach(move || regret::locate(&y, &g, k, m, &t, cap)))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<sampling::NativeMaps>()?;
    m.add_function(wrap_pyfunction!(phase::edge_phases, m)?)?;
    m.add_function(wrap_pyfunction!(steps::step_evidence, m)?)?;
    m.add_function(wrap_pyfunction!(steps::step_border, m)?)?;
    m.add_function(wrap_pyfunction!(filters::minmax_filter, m)?)?;
    m.add_function(wrap_pyfunction!(filters::separable_filter, m)?)?;
    m.add_function(wrap_pyfunction!(regret_decode, m)?)?;
    m.add_function(wrap_pyfunction!(regret_locate, m)?)?;
    Ok(())
}
