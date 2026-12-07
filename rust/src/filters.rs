//! Experimental separable image filters. Keep out of production Maps until validated.
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;

fn transpose(a: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut b = vec![0.0; a.len()];
    for y0 in (0..h).step_by(32) {
        for x0 in (0..w).step_by(32) {
            for y in y0..(y0 + 32).min(h) {
                for x in x0..(x0 + 32).min(w) {
                    b[x * h + y] = a[y * w + x];
                }
            }
        }
    }
    b
}

fn extrema_line(src: &[f32], lo: &mut [f32], hi: &mut [f32], k: usize) {
    let n = src.len();
    let mut pmin = vec![0.0f32; n];
    let mut pmax = vec![0.0f32; n];
    let mut smin = vec![0.0f32; n];
    let mut smax = vec![0.0f32; n];
    for start in (0..n).step_by(k) {
        let end = (start + k).min(n);
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in start..end {
            low = low.min(src[i]);
            high = high.max(src[i]);
            pmin[i] = low;
            pmax[i] = high;
        }
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in (start..end).rev() {
            low = low.min(src[i]);
            high = high.max(src[i]);
            smin[i] = low;
            smax[i] = high;
        }
    }
    let last_block = (n - 1) / k * k;
    for i in 0..n {
        let a = i.saturating_sub(k / 2);
        let b = (i + k / 2).min(n - 1);
        if a == 0 {
            lo[i] = pmin[b];
            hi[i] = pmax[b];
        } else if b == n - 1 && a >= last_block {
            lo[i] = smin[a];
            hi[i] = smax[a];
        } else {
            lo[i] = smin[a].min(pmin[b]);
            hi[i] = smax[a].max(pmax[b]);
        }
    }
}

fn extrema_rows(src: &[f32], w: usize, par: bool, k: usize) -> (Vec<f32>, Vec<f32>) {
    let mut lo = vec![0.0; src.len()];
    let mut hi = vec![0.0; src.len()];
    if par {
        lo.par_chunks_mut(w)
            .zip(hi.par_chunks_mut(w))
            .zip(src.par_chunks(w))
            .for_each(|((l, h), s)| extrema_line(s, l, h, k));
    } else {
        for ((l, h), s) in lo.chunks_mut(w).zip(hi.chunks_mut(w)).zip(src.chunks(w)) {
            extrema_line(s, l, h, k);
        }
    }
    (lo, hi)
}

fn extrema(src: &[f32], w: usize, h: usize, k: usize, par: bool) -> (Vec<f32>, Vec<f32>) {
    let (lo, hi) = extrema_rows(src, w, par, k);
    let lo = transpose(&lo, w, h);
    let hi = transpose(&hi, w, h);
    let (lo, _) = extrema_rows(&lo, h, par, k);
    let (_, hi) = extrema_rows(&hi, h, par, k);
    (transpose(&lo, h, w), transpose(&hi, h, w))
}

fn reflect(mut i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n as isize {
        i = if i < 0 { -i } else { 2 * n as isize - 2 - i };
    }
    i as usize
}

fn convolve(src: &[f32], w: usize, h: usize, kernel: &[f32], par: bool) -> Vec<f32> {
    let r = kernel.len() / 2;
    let mut horizontal = vec![0.0f32; src.len()];
    let row = |(y, dst): (usize, &mut [f32])| {
        let mut padded = vec![0.0; w + 2 * r];
        for (i, v) in padded.iter_mut().enumerate() {
            *v = src[y * w + reflect(i as isize - r as isize, w)];
        }
        for (j, &weight) in kernel.iter().enumerate() {
            for (out, &value) in dst.iter_mut().zip(&padded[j..j + w]) {
                *out += weight * value;
            }
        }
    };
    if par {
        horizontal.par_chunks_mut(w).enumerate().for_each(row);
    } else {
        horizontal.chunks_mut(w).enumerate().for_each(row);
    }
    let mut result = vec![0.0f32; src.len()];
    let row = |(y, dst): (usize, &mut [f32])| {
        for (j, &weight) in kernel.iter().enumerate() {
            let yy = reflect(y as isize + j as isize - r as isize, h);
            for (out, &value) in dst.iter_mut().zip(&horizontal[yy * w..(yy + 1) * w]) {
                *out += weight * value;
            }
        }
    };
    if par {
        result.par_chunks_mut(w).enumerate().for_each(row);
    } else {
        result.chunks_mut(w).enumerate().for_each(row);
    }
    result
}

fn run<T: Send>(py: Python<'_>, threads: usize, f: impl FnOnce(bool) -> T + Send) -> PyResult<T> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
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
    Ok(py.detach(|| match pool {
        Some(p) => p.install(|| f(true)),
        None => f(false),
    }))
}

#[pyfunction]
#[pyo3(signature=(image, width, threads=1))]
pub fn minmax_filter<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    width: usize,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let (h, w) = (image.shape()[0], image.shape()[1]);
    if h == 0 || w == 0 || width == 0 || width % 2 == 0 {
        return Err(PyValueError::new_err(
            "nonempty image and positive odd filter width required",
        ));
    }
    let src: Vec<f32> = image.as_array().iter().copied().collect();
    if src.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("finite pixels required"));
    }
    let (lo, hi) = run(py, threads, |par| extrema(&src, w, h, width, par))?;
    Ok((
        PyArray1::from_vec(py, lo).reshape([h, w])?,
        PyArray1::from_vec(py, hi).reshape([h, w])?,
    ))
}

#[pyfunction]
#[pyo3(signature=(image, kernel, threads=1))]
pub fn separable_filter<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    kernel: PyReadonlyArray1<'py, f32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (h, w) = (image.shape()[0], image.shape()[1]);
    let k: Vec<f32> = kernel.as_array().iter().copied().collect();
    if h == 0 || w == 0 || k.is_empty() || k.len() % 2 == 0 || k.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "nonempty image and finite odd kernel required",
        ));
    }
    let src: Vec<f32> = image.as_array().iter().copied().collect();
    if src.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("finite pixels required"));
    }
    let out = run(py, threads, |par| convolve(&src, w, h, &k, par))?;
    Ok(PyArray1::from_vec(py, out).reshape([h, w])?)
}
