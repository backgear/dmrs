//! Regret-sorted ordered statistics decoding (user-supplied method; see t2_original.py), best-first.
//!
//! A flip pattern on the K most reliable basis bits costs the sum of |y| of the bits it flips, and the pattern's
//! regret (2 * sum |y| over every bit where the codeword disagrees with the hard decision) is at least twice that
//! cost, because the flipped basis bits all disagree. So patterns taken in increasing cost give an exact stopping
//! rule: once twice the next cost reaches the k-th best regret, nothing later can enter the top k. The patterns
//! are generated lazily with a heap (subsets of the cost-sorted basis bits: shift the last index, or append the
//! next one), never all C(K, t) at once.

use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason { Deadline, WorkLimit }

#[derive(Clone, Copy)]
pub struct Limits {
    pub deadline: Instant,
    pub max_patterns: usize,
}

pub struct Out {
    pub regrets: Vec<f64>, // raw regret of each kept codeword
    pub ranks: Vec<f64>,   // adjusted regret (raw minus twice the table boost): the sort key
    pub cws: Vec<u8>,
    pub ties: Vec<f64>, // 2 + MAXF per codeword: cost, flips, then up to MAXF basis positions (padded with 0)
    pub examined: usize,
    pub capped: bool, // a window search filled `top_k` with entries inside the window, so it is cut short
    pub stopped: Option<StopReason>, // separate from truncating the retained candidate list
}

/// Most flips a pattern can store. Orders up to MAXF decode.
const MAXF: usize = 6;

/// A flip pattern: indices in the cost-sorted basis (`idx`), and the same bits as basis positions ascending (`pos`).
#[derive(Clone)]
struct Pat {
    cost: f64,
    len: u8,
    pos: [u16; MAXF],
    idx: [u16; MAXF],
}

impl PartialEq for Pat {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Pat {}
impl PartialOrd for Pat {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pat {
    // BinaryHeap is a max-heap: reverse, so the cheapest pattern (then fewest bits, then lexicographic) pops first.
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost
            .total_cmp(&self.cost)
            .then(o.len.cmp(&self.len))
            .then_with(|| o.pos[..o.len as usize].cmp(&self.pos[..self.len as usize]))
    }
}

struct Basis {
    words: usize,
    rows: Vec<u64>,  // K rows, systematic on `piv`
    piv: Vec<usize>, // original bit index of each basis column
    hard: Vec<u64>,
    c0: Vec<u64>,
    rel: Vec<f64>, // |y| of each basis bit, in basis order
    srt: Vec<u16>, // basis positions by increasing (rel, position)
    tab: Vec<[f64; 256]>,
    bt: Vec<[f64; 256]>, // per-codeword boost, indexed by the raw chunk bits (the byte, bit-reversed)
    bmax: f64,           // the largest boost any codeword can get from `bt`
    k: usize,
    m: usize,
}

fn basis(y: &[f64], gb: &[u8], k: usize, m: usize) -> Basis {
    let words = (m + 63) / 64;
    let absy: Vec<f64> = y.iter().map(|x| x.abs()).collect();
    let mut hard = vec![0u64; words];
    for i in 0..m {
        if y[i] > 0.0 {
            hard[i / 64] |= 1 << (i % 64);
        }
    }
    let mut rows = vec![0u64; k * words];
    for r in 0..k {
        for i in 0..m {
            if gb[r * m + i] != 0 {
                rows[r * words + i / 64] |= 1 << (i % 64);
            }
        }
    }
    let mut perm: Vec<usize> = (0..m).collect();
    perm.sort_by(|&a, &b| absy[b].partial_cmp(&absy[a]).unwrap()); // stable: descending |y|
    let mut piv = Vec::with_capacity(k);
    let mut r = 0;
    for &c in &perm {
        if r == k {
            break;
        }
        let (cw, bit) = (c / 64, 1u64 << (c % 64));
        let Some(p) = (r..k).find(|&i| rows[i * words + cw] & bit != 0) else {
            continue;
        };
        if p != r {
            for x in 0..words {
                rows.swap(p * words + x, r * words + x);
            }
        }
        let pr: Vec<u64> = rows[r * words..(r + 1) * words].to_vec();
        for i in 0..k {
            if i != r && rows[i * words + cw] & bit != 0 {
                for x in 0..words {
                    rows[i * words + x] ^= pr[x];
                }
            }
        }
        piv.push(c);
        r += 1;
    }
    let mut c0 = vec![0u64; words];
    for (i, &c) in piv.iter().enumerate() {
        if hard[c / 64] >> (c % 64) & 1 != 0 {
            for x in 0..words {
                c0[x] ^= rows[i * words + x];
            }
        }
    }
    let rel: Vec<f64> = piv.iter().map(|&c| absy[c]).collect();
    let mut srt: Vec<u16> = (0..k as u16).collect();
    srt.sort_by(|&a, &b| rel[a as usize].total_cmp(&rel[b as usize]).then(a.cmp(&b)));
    let nchunks = (m + 7) / 8;
    let mut tab = vec![[0.0f64; 256]; nchunks];
    for c in 0..nchunks {
        for v in 0..256usize {
            let mut s = 0.0;
            for j in 0..8 {
                let i = 8 * c + j;
                if v >> j & 1 != 0 && i < m {
                    s += absy[i];
                }
            }
            tab[c][v] = s;
        }
    }
    Basis {
        words,
        rows,
        piv,
        hard,
        c0,
        rel,
        srt,
        tab,
        bt: Vec::new(),
        bmax: 0.0,
        k,
        m,
    }
}

impl Basis {
    /// Install a per-codeword boost table, `rows` rows of 256 (nats; positive lowers the adjusted regret).
    fn set_boost(&mut self, table: &[f64], rows: usize) {
        self.bt = (0..rows)
            .map(|c| {
                let mut t = [0.0f64; 256];
                for d in 0..256usize {
                    t[d] = table[c * 256 + (d as u8).reverse_bits() as usize];
                }
                t
            })
            .collect();
        self.bmax = (0..rows)
            .map(|c| table[c * 256..(c + 1) * 256].iter().cloned().fold(f64::NEG_INFINITY, f64::max))
            .sum();
    }
    /// Raw and adjusted regret of a codeword word.
    fn score(&self, w: &[u64]) -> (f64, f64) {
        let raw = self.regret(w);
        if self.bt.is_empty() {
            return (raw, raw);
        }
        let mut s = 0.0;
        for (c, t) in self.bt.iter().enumerate() {
            s += t[((w[c / 8] >> (8 * (c % 8))) & 0xff) as usize];
        }
        (raw, raw - 2.0 * s)
    }
    /// Twice the cost of a pattern, less twice the largest boost, bounds the adjusted regret of it and
    /// of every costlier pattern from below.
    fn floor(&self, cost: f64) -> f64 {
        2.0 * cost - 2.0 * self.bmax
    }
    fn cost(&self, pos: &[u16]) -> f64 {
        let mut s = 0.0;
        for &p in pos {
            s += self.rel[p as usize];
        }
        s
    }
    fn mk(&self, idx: &[u16]) -> Pat {
        let mut pos = [0u16; MAXF];
        for (i, &x) in idx.iter().enumerate() {
            pos[i] = self.srt[x as usize];
        }
        pos[..idx.len()].sort();
        let mut id = [0u16; MAXF];
        id[..idx.len()].copy_from_slice(idx);
        Pat {
            cost: self.cost(&pos[..idx.len()]),
            len: idx.len() as u8,
            pos,
            idx: id,
        }
    }
    fn children(&self, p: &Pat, order: usize, heap: &mut BinaryHeap<Pat>) {
        let l = p.len as usize;
        if l == 0 {
            if self.k > 0 && order > 0 {
                heap.push(self.mk(&[0]));
            }
            return;
        }
        let last = p.idx[l - 1] as usize;
        if last + 1 < self.k {
            let mut a = p.idx;
            a[l - 1] += 1;
            heap.push(self.mk(&a[..l]));
            if l < order {
                let mut b = p.idx;
                b[l] = (last + 1) as u16;
                heap.push(self.mk(&b[..l + 1]));
            }
        }
    }
    fn word(&self, pos: &[u16]) -> Vec<u64> {
        let mut w = self.c0.clone();
        for &q in pos {
            let r = &self.rows[q as usize * self.words..(q as usize + 1) * self.words];
            for x in 0..self.words {
                w[x] ^= r[x];
            }
        }
        w
    }
    fn regret(&self, w: &[u64]) -> f64 {
        let mut s = 0.0;
        for (c, t) in self.tab.iter().enumerate() {
            let d = (w[c / 8] ^ self.hard[c / 8]) >> (8 * (c % 8)) & 0xff;
            s += t[d as usize];
        }
        2.0 * s
    }
    fn bytes(&self, w: &[u64], out: &mut Vec<u8>) {
        for c in 0..self.m / 8 {
            out.push(((w[c / 8] >> (8 * (c % 8)) & 0xff) as u8).reverse_bits());
        }
    }
}

// Match the reference's nanonat ranking resolution, not summation roundoff.
fn rank_key(regret: f64) -> f64 {
    (regret * 1e9).round()
}

/// A ranked candidate. Ranking is the total order (rounded adjusted regret, cost, flips, positions),
/// the pattern key every decoder here shares, so it does not depend on the order in which patterns
/// arrive, on the escalation stage, or on thread timing.
struct Ent {
    regret: f64, // raw
    rank: f64,   // adjusted
    rk: f64,
    cost: f64,
    len: u8,
    pos: [u16; MAXF],
    w: Vec<u64>,
}

impl Ent {
    fn key_cmp(&self, o: &Ent) -> Ordering {
        self.rk
            .total_cmp(&o.rk)
            .then(self.cost.total_cmp(&o.cost))
            .then(self.len.cmp(&o.len))
            .then_with(|| self.pos[..self.len as usize].cmp(&o.pos[..o.len as usize]))
    }
}

/// Insert `e` if it ranks in the best `top_k`. Returns the adjusted regret of the entry this pushed out of the
/// list (or `e` itself if it did not make it), if any: the caller learns which codewords the limit dropped.
fn offer(top: &mut Vec<Ent>, top_k: usize, e: Ent) -> Option<f64> {
    if top.len() < top_k || e.key_cmp(&top[top_k - 1]) == Ordering::Less {
        let at = top.partition_point(|x| x.key_cmp(&e) == Ordering::Less);
        top.insert(at, e);
        if top.len() > top_k {
            return top.pop().map(|x| x.rank);
        }
        None
    } else {
        Some(e.rank)
    }
}

/// No later pattern can enter a full list: every one has adjusted regret at least `floor(cost)`.
fn full_above(b: &Basis, top: &[Ent], top_k: usize, cost: f64) -> bool {
    top.len() == top_k && b.floor(cost) > top[top_k - 1].rank + 1e-9
}

/// Nothing from a pattern of this cost on can enter the answer: the list is full and cannot improve, or
/// (with a window) every later pattern is further than `window` from the best found so far.
fn outside(b: &Basis, top: &[Ent], top_k: usize, window: Option<f64>, cost: f64) -> bool {
    full_above(b, top, top_k, cost)
        || matches!((window, top.first()), (Some(w), Some(best)) if b.floor(cost) > best.rank + w + 1e-9)
}

fn finish(b: &Basis, top: Vec<Ent>, examined: usize, m: usize, capped: bool) -> Out {
    let mut cws = Vec::with_capacity(top.len() * m / 8);
    let mut ties = Vec::with_capacity(top.len() * (2 + MAXF));
    for e in &top {
        b.bytes(&e.w, &mut cws);
        ties.push(e.cost);
        ties.push(e.len as f64);
        ties.extend(e.pos.iter().map(|&p| p as f64));
    }
    Out {
        regrets: top.iter().map(|e| e.regret).collect(),
        ranks: top.iter().map(|e| e.rank).collect(),
        cws,
        ties,
        examined,
        capped,
        stopped: None,
    }
}

fn make_ent(p: &Pat, raw: f64, adj: f64, w: Vec<u64>) -> Ent {
    Ent {
        regret: raw,
        rank: adj,
        rk: rank_key(adj),
        cost: p.cost,
        len: p.len,
        pos: p.pos,
        w,
    }
}

pub fn decode(
    y: &[f64],
    gb: &[u8],
    k: usize,
    m: usize,
    order: usize,
    top_k: usize,
    par: bool,
    window: Option<f64>,
    boost: Option<&[f64]>,
) -> Out {
    decode_impl(y, gb, k, m, order, top_k, par, window, boost, None)
}

/// The mobile caller validates dimensions and uses a trusted full-rank generator.
/// Serial evaluation bounds both heap growth and deadline polling latency.
#[cfg(feature = "mobile")]
pub fn decode_bounded(
    y: &[f64], gb: &[u8], k: usize, m: usize, order: usize,
    top_k: usize, window: f64, limits: Limits,
) -> Out {
    decode_impl(y, gb, k, m, order, top_k, false, Some(window), None, Some(limits))
}

fn decode_impl(
    y: &[f64],
    gb: &[u8],
    k: usize,
    m: usize,
    order: usize,
    top_k: usize,
    par: bool,
    window: Option<f64>,
    boost: Option<&[f64]>,
    limits: Option<Limits>,
) -> Out {
    let mut b = basis(y, gb, k, m);
    if let Some(t) = boost {
        b.set_boost(t, k / 8);
    }
    let order = order.min(MAXF);
    let mut top: Vec<Ent> = Vec::with_capacity(top_k.min(1 << 16) + 1);
    let mut heap = BinaryHeap::new();
    heap.push(b.mk(&[]));
    let mut examined = 0usize;
    let mut dropped = f64::INFINITY; // least adjusted regret among entries the limit pushed out
    let batch = if par { 4096 } else { 1 };
    let mut pending: Vec<Pat> = Vec::with_capacity(batch);
    let mut stopped = None;
    'outer: loop {
        if let Some(lim) = limits {
            // Prefer a proved stopping bound to a budget flag when both apply.
            if heap.peek().map_or(true, |p| outside(&b, &top, top_k, window, p.cost)) {
                // The top-k bound can stop before the wider ambiguity window is
                // proved empty. Mobile must conservatively flag that list cap,
                // even if the unvisited words would all turn out to score badly.
                if let (Some(p), Some(win), Some(best)) = (heap.peek(), window, top.first()) {
                    if full_above(&b, &top, top_k, p.cost) && b.floor(p.cost) <= best.rank + win + 1e-9 {
                        dropped = dropped.min(b.floor(p.cost));
                    }
                }
                break;
            }
            if examined >= lim.max_patterns {
                stopped = Some(StopReason::WorkLimit);
                break;
            }
            // Always score the initial word. Preparation and one evaluation are
            // bounded by the supported symbol sizes, not interruptible mid-step.
            if examined > 0 && (examined == 1 || examined % 32 == 0) && Instant::now() >= lim.deadline {
                stopped = Some(StopReason::Deadline);
                break;
            }
        }
        pending.clear();
        while pending.len() < batch {
            let Some(p) = heap.pop() else { break };
            if outside(&b, &top, top_k, window, p.cost) {
                heap.clear();
                break;
            }
            b.children(&p, order, &mut heap);
            pending.push(p);
        }
        if pending.is_empty() {
            break;
        }
        let eval = |p: &Pat| {
            let w = b.word(&p.pos[..p.len as usize]);
            let (raw, adj) = b.score(&w);
            (raw, adj, w)
        };
        let evald: Vec<(f64, f64, Vec<u64>)> = if par && pending.len() > 64 {
            pending.par_iter().map(eval).collect()
        } else {
            pending.iter().map(eval).collect()
        };
        for (p, (raw, adj, w)) in pending.iter().zip(evald) {
            if outside(&b, &top, top_k, window, p.cost) {
                break 'outer;
            }
            examined += 1;
            if let Some(r) = offer(&mut top, top_k, make_ent(p, raw, adj, w)) {
                dropped = dropped.min(r);
            }
            if let Some(win) = window {
                let lim = top[0].rank + win + 1e-9;
                while top.len() > 1 && top[top.len() - 1].rank > lim {
                    top.pop();
                }
            }
        }
    }
    // Capped: a codeword the limit dropped lies inside the window of the final best.
    let capped = match (window, top.first()) {
        (Some(w), Some(best)) => dropped <= best.rank + w + 1e-9,
        _ => false,
    };
    let mut out = finish(&b, top, examined, m, capped);
    out.stopped = stopped;
    out
}

/// Where the target codeword (bits, original order) appears: (flips t, patterns before it in t2's order-by-order
/// enumeration, patterns before it in the cost order or -1 beyond `cap`). -1, -1, -1 if it is not a codeword.
pub fn locate(
    y: &[f64],
    gb: &[u8],
    k: usize,
    m: usize,
    target: &[u8],
    cap: usize,
) -> (i64, f64, i64) {
    let b = basis(y, gb, k, m);
    let mut tw = vec![0u64; b.words];
    for i in 0..m {
        if target[i] != 0 {
            tw[i / 64] |= 1 << (i % 64);
        }
    }
    let mut f: Vec<u16> = Vec::new();
    for (r, &c) in b.piv.iter().enumerate() {
        if (tw[c / 64] ^ b.hard[c / 64]) >> (c % 64) & 1 != 0 {
            f.push(r as u16);
        }
    }
    if b.word(&f) != tw || f.len() > MAXF {
        return (-1, -1.0, -1);
    }
    let t = f.len();
    // order-by-order index: patterns of fewer flips, then lexicographic rank among t-subsets
    let comb = |n: usize, r: usize| -> f64 {
        let mut v = 1.0f64;
        for i in 0..r {
            v = v * (n - i) as f64 / (i + 1) as f64;
        }
        v
    };
    let mut by_order: f64 = (0..t).map(|j| comb(k, j)).sum();
    let mut prev = 0usize;
    for (i, &x) in f.iter().enumerate() {
        for v in prev..x as usize {
            by_order += comb(k - v - 1, t - i - 1);
        }
        prev = x as usize + 1;
    }
    let mut heap = BinaryHeap::new();
    heap.push(b.mk(&[]));
    let mut n = 0usize;
    while let Some(p) = heap.pop() {
        if p.pos[..p.len as usize] == f[..] {
            return (t as i64, by_order, n as i64);
        }
        n += 1;
        if n >= cap {
            break;
        }
        b.children(&p, MAXF, &mut heap);
    }
    (t as i64, by_order, -1)
}
