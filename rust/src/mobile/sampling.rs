//! Sample a supplied quad; use its fixed border, never decoded text, to pick a grid.
//! This small mobile sampler is separate from the Python photo-placement API. It
//! does not claim parity with NativeMaps' calibrated integral/step evidence.
use super::{Grid, spec::SIZES};
use std::time::Instant;

pub enum Prepared { NoGrid, Deadline, Grid(Grid, Vec<f64>) }

struct Warp { h: [f64;8], min_side: f64 }
impl Warp {
    fn new(mut p: [f64;8]) -> Result<Self, &'static str> {
        if p.iter().any(|v| !v.is_finite() || v.abs() > 16384.0) { return Err("invalid quad coordinates"); }
        let mut sign = 0.0f64;
        let mut min_side = f64::INFINITY;
        for i in 0..4 {
            let j = (i+1)%4; let k = (i+2)%4;
            let (dx,dy) = (p[2*j]-p[2*i], p[2*j+1]-p[2*i+1]);
            let cross = dx*(p[2*k+1]-p[2*j+1])-dy*(p[2*k]-p[2*j]);
            if cross.abs() < 1e-3 || (sign != 0.0 && sign.signum() != cross.signum()) { return Err("quad must be convex and nondegenerate"); }
            sign = cross;
            min_side = min_side.min(dx.hypot(dy));
        }
        if sign < 0.0 { p = [p[0],p[1],p[6],p[7],p[4],p[5],p[2],p[3]]; }
        let (dx1,dx2,dx3) = (p[2]-p[4],p[6]-p[4],p[0]-p[2]+p[4]-p[6]);
        let (dy1,dy2,dy3) = (p[3]-p[5],p[7]-p[5],p[1]-p[3]+p[5]-p[7]);
        let det = dx1*dy2-dx2*dy1;
        if det.abs() < 1e-8 { return Err("degenerate perspective transform"); }
        let g = (dx3*dy2-dx2*dy3)/det;
        let h = (dx1*dy3-dx3*dy1)/det;
        Ok(Self { h: [p[2]-p[0]+g*p[2],p[6]-p[0]+h*p[6],p[0],
            p[3]-p[1]+g*p[3],p[7]-p[1]+h*p[7],p[1],g,h], min_side })
    }
    fn at(&self, u: f64, v: f64) -> (f64,f64) {
        let h = &self.h;
        let z = h[6]*u+h[7]*v+1.0;
        ((h[0]*u+h[1]*v+h[2])/z, (h[3]*u+h[4]*v+h[5])/z)
    }
}
fn pixel(gray: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x >= (w-1) as f64 || y >= (h-1) as f64 { return None; }
    let (ix,iy) = (x.floor() as usize,y.floor() as usize);
    let (fx,fy) = (x-ix as f64,y-iy as f64);
    let a = gray[iy*w+ix] as f64*(1.0-fx)+gray[iy*w+ix+1] as f64*fx;
    let b = gray[(iy+1)*w+ix] as f64*(1.0-fx)+gray[(iy+1)*w+ix+1] as f64*fx;
    Some(a*(1.0-fy)+b*fy)
}
fn index(n: usize, r: usize, c: usize, turn: usize) -> usize {
    match turn { 0 => r*n+c, 1 => (n-1-c)*n+r, 2 => (n-1-r)*n+n-1-c, _ => c*n+n-1-r }
}
fn black(n: usize, r: usize, c: usize) -> bool {
    c == 0 || r == n-1 || (r == 0 && c%2 == 0) || (c == n-1 && r%2 == 1)
}

pub fn prepare(gray: &[u8], w: usize, h: usize, corners: [f64;8], deadline: Instant) -> Result<Prepared, &'static str> {
    let warp = Warp::new(corners)?;
    let mut best: Option<(f64, Grid, Vec<f64>)> = None;
    for (n,_,_) in SIZES {
        if warp.min_side / (n as f64) < 1.8 { continue; }
        let mut values = vec![None; n*n];
        for r in 0..n { for c in 0..n {
            let mut sum = 0.0;
            let mut count = 0;
            for dr in [-0.18,0.0,0.18] { for dc in [-0.18,0.0,0.18] {
                let (x,y) = warp.at((c as f64+0.5+dc)/n as f64,(r as f64+0.5+dr)/n as f64);
                if let Some(v) = pixel(gray,w,h,x,y) { sum += v; count += 1; }
            }}
            if count == 9 { values[r*n+c] = Some(sum/9.0); }
        }}
        for turn in 0..4 {
            let (mut sums,mut counts) = ([0.0;2],[0usize;2]);
            for r in 0..n { for c in 0..n {
                if r != 0 && c != 0 && r != n-1 && c != n-1 { continue; }
                if let Some(v) = values[index(n,r,c,turn)] {
                    let b = black(n,r,c) as usize; sums[b] += v; counts[b] += 1;
                }
            }}
            if counts[0] < n/2 || counts[1] < n || counts[0]+counts[1] < (4*n-4)*85/100 { continue; }
            let white = sums[0]/counts[0] as f64;
            let dark = sums[1]/counts[1] as f64;
            let contrast = white-dark;
            if contrast < 30.0 { continue; }
            let threshold = (white+dark)/2.0;
            let (mut correct,mut residual) = (0usize,0.0);
            for r in 0..n { for c in 0..n {
                if r != 0 && c != 0 && r != n-1 && c != n-1 { continue; }
                if let Some(v) = values[index(n,r,c,turn)] {
                    let b = black(n,r,c);
                    correct += ((v < threshold) == b) as usize;
                    residual += (v-if b {dark} else {white}).powi(2);
                }
            }}
            let agreement = correct as f64/(counts[0]+counts[1]) as f64;
            if agreement < 0.78 { continue; }
            let quality = agreement - 0.05*residual/((counts[0]+counts[1]) as f64*contrast*contrast) + 0.02*contrast/255.0;
            if best.as_ref().map_or(true, |(q,_,_)| quality > *q) {
                let mut evidence = vec![0.0; n*n];
                for r in 0..n { for c in 0..n {
                    if let Some(v) = values[index(n,r,c,turn)] {
                        // Neutral patches contribute no evidence; clamp the strength
                        // because border-derived contrast is not an LLR calibration.
                        let signed = (threshold-v)/(contrast/2.0);
                        evidence[r*n+c] = if signed.abs() < 0.12 { 0.0 } else { (signed*4.0).clamp(-6.0,6.0) };
                    }
                }}
                best = Some((quality,Grid { size:n,quarter_turn:turn,border_agreement:agreement,contrast },evidence));
            }
        }
        if Instant::now() >= deadline { return Ok(Prepared::Deadline); }
    }
    Ok(match best { Some((_,grid,evidence)) => Prepared::Grid(grid,evidence), None => Prepared::NoGrid })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mobile::{decode_image, Budget};
    use serde_json::Value;
    use std::time::Duration;

    #[test]
    fn reads_python_symbols_at_every_size_rotation_and_winding() {
        let fixtures: Vec<Value> = serde_json::from_str(include_str!("../../tests/fixtures/mobile.json")).unwrap();
        for f in fixtures {
            let n = f["size"].as_u64().unwrap() as usize;
            let evidence: Vec<f64> = serde_json::from_value(f["evidence"].clone()).unwrap();
            let w = n*5+20;
            for turn in 0..4 {
                let mut image = vec![255u8; w*w];
                for r in 0..n { for c in 0..n {
                    let value = if evidence[index(n,r,c,turn)] > 0.0 { 20 } else { 235 };
                    for dy in 0..5 { for dx in 0..5 { image[(10+r*5+dy)*w+10+c*5+dx] = value; }}
                }}
                let end = (10+n*5) as f64;
                for corners in [[10.0,10.0,end,10.0,end,end,10.0,end], [10.0,10.0,10.0,end,end,end,end,10.0]] {
                    let out = decode_image(&image,w,w,corners,Budget { millis:250, ..Budget::default() }).unwrap();
                    assert_eq!(out.grid.as_ref().map(|g| g.size), Some(n), "size {n} turn {turn}");
                    assert_eq!(out.candidates[0].payload.as_deref(), Some(b"hi!".as_slice()), "size {n} turn {turn}");
                }
            }
        }
    }
    #[test]
    fn blanks_have_no_grid_and_expired_preparation_stops() {
        let corners = [10.0,10.0,110.0,10.0,110.0,110.0,10.0,110.0];
        assert!(matches!(prepare(&[255;14400],120,120,corners,Instant::now()+Duration::from_secs(1)).unwrap(),Prepared::NoGrid));
        assert!(matches!(prepare(&[255;14400],120,120,corners,Instant::now()-Duration::from_secs(1)).unwrap(),Prepared::Deadline));
    }
    #[test]
    fn perspective_maps_all_corners() {
        let p = [20.0,30.0,150.0,40.0,130.0,180.0,10.0,140.0];
        let warp = Warp::new(p).unwrap();
        for (i,(u,v)) in [(0.0,0.0),(1.0,0.0),(1.0,1.0),(0.0,1.0)].into_iter().enumerate() {
            let (x,y) = warp.at(u,v);
            assert!((x-p[2*i]).abs() < 1e-8 && (y-p[2*i+1]).abs() < 1e-8);
        }
    }
}
