//! Return ranked ECC200 alternatives within a caller's work and time budget.
//! This is a cooperative deadline, not a real-time scheduling guarantee: bounded
//! preparation and the initial candidate run before the first search deadline check.
mod spec;
mod sampling;

use crate::regret::{self, Limits, StopReason};
use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub millis: u64,
    pub max_patterns: usize,
    pub top_k: usize,
    pub order: usize,
    pub margin_nats: f64,
}
impl Default for Budget {
    fn default() -> Self { Self { millis: 20, max_patterns: 10_000, top_k: 32, order: 6, margin_nats: 6.0 } }
}
impl Budget {
    fn validate(self) -> Result<(), &'static str> {
        if !(1..=250).contains(&self.millis) || !(1..=100_000).contains(&self.max_patterns) ||
            !(1..=64).contains(&self.top_k) || self.order > 6 ||
            !self.margin_nats.is_finite() || !(0.0..=50.0).contains(&self.margin_nats) {
            return Err("invalid budget: ms 1..250, patterns 1..100000, candidates 1..64, order 0..6, margin 0..50");
        }
        Ok(())
    }
}

#[derive(Serialize, Debug)]
pub struct Candidate {
    pub codewords: Vec<u8>,
    pub payload: Option<Vec<u8>>,
    pub regret: f64,
    pub rank: f64,
    pub weighted_disagreement: f64,
    // A conservative image-evidence filter, not a probability or uniqueness claim.
    pub within_evidence_gate: bool,
}
#[derive(Serialize, Debug)]
pub struct Grid {
    pub size: usize,
    pub quarter_turn: usize,
    pub border_agreement: f64,
    pub contrast: f64,
}
#[derive(Serialize, Debug)]
pub struct Decode {
    pub api_version: u8,
    pub symbology: &'static str,
    pub status: &'static str,
    pub grid: Option<Grid>,
    pub candidates: Vec<Candidate>,
    pub examined: usize,
    pub stop_reason: &'static str,
    pub candidate_cap: bool,
    pub order: usize,
    pub evidence_bits: usize,
    pub elapsed_us: u64,
}
impl Decode {
    fn empty(status: &'static str, stop: &'static str, order: usize, started: Instant) -> Self {
        Self { api_version: 1, symbology: "data_matrix", status, grid: None,
            candidates: Vec::new(), examined: 0, stop_reason: stop,
            candidate_cap: false, order, evidence_bits: 0, elapsed_us: started.elapsed().as_micros() as u64 }
    }
}

fn run(size: usize, evidence: &[f64], budget: Budget, started: Instant) -> Result<Decode, &'static str> {
    let sp = spec::get(size)?;
    if evidence.len() != size*size || evidence.iter().any(|x| !x.is_finite() || x.abs() > 1000.0) {
        return Err("evidence must be a finite size-by-size grid with absolute values <= 1000");
    }
    let y: Vec<f64> = sp.cells.iter().map(|&(r,c)| evidence[r*size+c]).collect();
    let evidence_bits = y.iter().filter(|x| x.abs() >= 1.0).count();
    let total: f64 = y.iter().map(|x| x.abs()).sum();
    let out = regret::decode_bounded(&y, &sp.generator, sp.nd*8, sp.nc*8,
        budget.order, budget.top_k, budget.margin_nats*2.0,
        Limits { deadline: started + Duration::from_millis(budget.millis), max_patterns: budget.max_patterns });
    // Gate the observation, not individual ranks: once it has enough evidence,
    // every returned payload alternative can participate in target matching.
    let best_disagreement = if total == 0.0 { 1.0 } else { out.regrets[0] / (2.0*total) };
    let eligible = evidence_bits >= sp.nd*8+8 && best_disagreement <= 0.18;
    let candidates = out.cws.chunks_exact(sp.nc).enumerate().map(|(i,cw)| {
        let disagreement = if total == 0.0 { 1.0 } else { out.regrets[i] / (2.0*total) };
        Candidate { codewords: cw.to_vec(), payload: spec::payload(&cw[..sp.nd]),
            regret: out.regrets[i], rank: out.ranks[i], weighted_disagreement: disagreement,
            within_evidence_gate: eligible }
    }).collect();
    Ok(Decode { api_version: 1, symbology: "data_matrix", status: "searched", grid: None,
        candidates, examined: out.examined,
        stop_reason: match out.stopped { None => "complete", Some(StopReason::Deadline) => "deadline", Some(StopReason::WorkLimit) => "work_limit" },
        candidate_cap: out.capped, order: budget.order, evidence_bits,
        elapsed_us: started.elapsed().as_micros() as u64 })
}

/// Decode an already oriented signed-evidence grid. Positive is black; zero is unknown.
/// Completion is relative to the specified order/window, not all possible codewords.
pub fn decode_evidence(size: usize, evidence: &[f64], budget: Budget) -> Result<Decode, &'static str> {
    budget.validate()?;
    run(size, evidence, budget, Instant::now())
}

/// Choose size and quarter turn by fixed borders, then decode only that grid.
/// Corners follow the perimeter of the *outer code boundary*, without quiet zone.
/// Either winding is accepted. No text search chooses the winning placement.
pub fn decode_image(gray: &[u8], width: usize, height: usize, corners: [f64;8], budget: Budget) -> Result<Decode, &'static str> {
    let started = Instant::now();
    budget.validate()?;
    if width == 0 || height == 0 || width > 4096 || height > 4096 ||
        width.checked_mul(height) != Some(gray.len()) {
        return Err("invalid packed grayscale image dimensions (maximum 4096x4096)");
    }
    let deadline = started + Duration::from_millis(budget.millis);
    match sampling::prepare(gray, width, height, corners, deadline)? {
        sampling::Prepared::NoGrid => Ok(Decode::empty("no_grid", "not_started", budget.order, started)),
        sampling::Prepared::Deadline => Ok(Decode::empty("budget_exhausted", "deadline", budget.order, started)),
        sampling::Prepared::Grid(grid, evidence) => {
            let mut out = run(grid.size, &evidence, budget, started)?;
            out.grid = Some(grid);
            out.elapsed_us = started.elapsed().as_micros() as u64;
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixtures() -> Vec<Value> { serde_json::from_str(include_str!("../../tests/fixtures/mobile.json")).unwrap() }
    #[test]
    fn python_placement_generators_and_payloads() {
        for f in fixtures() {
            let size = f["size"].as_u64().unwrap() as usize;
            let sp = spec::get(size).unwrap();
            let cells: Vec<[usize;2]> = serde_json::from_value(f["cells"].clone()).unwrap();
            assert_eq!(sp.cells, cells.iter().map(|p| (p[0],p[1])).collect::<Vec<_>>());
            let rows: Vec<Vec<u8>> = serde_json::from_value(f["generator_codewords"].clone()).unwrap();
            let expected: Vec<u8> = rows.iter().flatten().flat_map(|c| (0..8).map(move |b| (c>>(7-b))&1)).collect();
            assert_eq!(sp.generator, expected, "generator {size}");
            let evidence: Vec<f64> = serde_json::from_value(f["evidence"].clone()).unwrap();
            let out = decode_evidence(size, &evidence, Budget { millis: 250, ..Budget::default() }).unwrap();
            let expected: Vec<u8> = serde_json::from_value(f["codewords"].clone()).unwrap();
            assert_eq!(out.candidates[0].codewords, expected);
            assert_eq!(out.candidates[0].payload.as_deref(), Some(b"hi!".as_slice()));
            assert_eq!(out.candidates[0].regret, 0.0);
            assert!(out.candidates[0].within_evidence_gate);
            assert_eq!(out.stop_reason, "complete");
        }
    }
    #[test]
    fn unknown_bits_stop_at_work_cap_without_claiming_completeness() {
        let out = decode_evidence(26, &[0.0;26*26], Budget { millis: 250, max_patterns: 5, ..Budget::default() }).unwrap();
        assert_eq!(out.examined, 5);
        assert_eq!(out.stop_reason, "work_limit");
        assert!(out.candidates.iter().all(|c| !c.within_evidence_gate));
    }
    #[test]
    fn list_cap_is_independent_of_search_budget() {
        let out = decode_evidence(10, &[0.0;100], Budget { millis: 250, max_patterns: 100, top_k: 1, ..Budget::default() }).unwrap();
        assert!(out.candidate_cap);
        assert_eq!(out.stop_reason, "work_limit");
        assert_eq!(out.candidates.len(), 1);
    }
    #[test]
    fn top_k_bound_does_not_claim_the_entire_window_was_searched() {
        let f = &fixtures()[0];
        let evidence: Vec<f64> = serde_json::from_value(f["evidence"].clone()).unwrap();
        let out = decode_evidence(10,&evidence,Budget { top_k:1, millis:250, ..Budget::default() }).unwrap();
        assert_eq!(out.stop_reason,"complete");
        assert!(out.candidate_cap); // unvisited lower bounds still intersect the window
        assert_eq!(out.candidates.len(),1);
    }
    #[test]
    fn deadlines_stop_search_and_keep_initial_alternative() {
        let started = Instant::now() - Duration::from_secs(1);
        let out = run(26, &[0.0;26*26], Budget::default(), started).unwrap();
        assert_eq!(out.examined, 1);
        assert_eq!(out.stop_reason, "deadline");
        assert_eq!(out.candidates.len(), 1);
    }
    #[test]
    fn damaged_evidence_recovers_python_payload() {
        let f = &fixtures()[0];
        let mut evidence: Vec<f64> = serde_json::from_value(f["evidence"].clone()).unwrap();
        let sp = spec::get(10).unwrap();
        for &(r,c) in &sp.cells[..16] { evidence[r*10+c] = 0.0; }
        let (r,c) = sp.cells[19];
        evidence[r*10+c] *= -0.2;
        let out = decode_evidence(10, &evidence, Budget { millis: 250, ..Budget::default() }).unwrap();
        assert_eq!(out.candidates[0].payload.as_deref(), Some(b"hi!".as_slice()));
    }
    #[test]
    fn preserves_lower_ranked_payload_alternatives() {
        // Python Spec(10) vectors; the second text gets weak preference only.
        let wanted = [142u8,164,129,121,133,81,60,148]; // 1234
        let preferred = [142u8,214,129,173,229,58,207,206]; // 1284
        let sp = spec::get(10).unwrap();
        let mut evidence = vec![0.0;100];
        for (i,&(r,c)) in sp.cells.iter().enumerate() {
            let bit = (preferred[i/8] >> (7-i%8)) & 1;
            let same = bit == (wanted[i/8] >> (7-i%8)) & 1;
            evidence[r*10+c] = if bit == 1 { 1.0 } else { -1.0 } * if same { 4.0 } else { 0.05 };
        }
        let out = decode_evidence(10,&evidence,Budget { millis:250, ..Budget::default() }).unwrap();
        let i = out.candidates.iter().position(|c| c.payload.as_deref() == Some(b"1234".as_slice())).unwrap();
        assert!(i > 0);
        assert!(out.candidates[i].within_evidence_gate);
        assert_eq!(out.candidates[0].payload.as_deref(),Some(b"1284".as_slice()));
    }
    #[test]
    fn raw_payload_and_strict_padding() {
        assert_eq!(spec::payload(&[49,49,66]), Some(b"00A".to_vec()));
        assert_eq!(spec::payload(&[1,128,129]), Some(vec![0,127]));
        assert_eq!(spec::payload(&[142,164,129]), Some(b"1234".to_vec()));
        assert_eq!(spec::payload(&[66,129,70]), Some(b"A".to_vec()));
        assert_eq!(spec::payload(&[66,129,71]), None);
        assert_eq!(spec::payload(&[230,12,99]), None);
    }
    #[test]
    fn rejects_invalid_requests() {
        assert!(decode_evidence(32, &[0.0;1024], Budget::default()).is_err());
        assert!(decode_evidence(10, &[f64::NAN;100], Budget::default()).is_err());
        assert!(decode_evidence(10, &[0.0;99], Budget::default()).is_err());
        assert!(decode_evidence(10, &[0.0;100], Budget { max_patterns: 0, ..Budget::default() }).is_err());
        assert!(decode_image(&[0;100],10,10,[0.0;8], Budget::default()).is_err());
        assert!(decode_image(&[0;100],usize::MAX,10,[0.0;8], Budget::default()).is_err());
    }
}
