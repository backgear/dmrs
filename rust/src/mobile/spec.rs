//! Keep ECC200 placement independent of evidence and payload interpretation.
use std::sync::{OnceLock, Arc};

pub const SIZES: [(usize, usize, usize); 9] = [
    (10, 3, 5), (12, 5, 7), (14, 8, 10), (16, 12, 12), (18, 18, 14),
    (20, 22, 18), (22, 30, 20), (24, 36, 24), (26, 44, 28),
];

pub struct Spec {
    pub nd: usize,
    pub nc: usize,
    pub cells: Vec<(usize, usize)>, // codeword-major, MSB first; includes the border offset
    pub generator: Vec<u8>,
}

fn mul(mut a: u8, mut b: u8) -> u8 {
    let mut out = 0;
    while b != 0 {
        if b & 1 != 0 { out ^= a; }
        a = ((a as u16) << 1 ^ if a & 128 != 0 { 0x12d } else { 0 }) as u8;
        b >>= 1;
    }
    out
}

fn parity(data: &[u8], ne: usize) -> Vec<u8> {
    let mut generator = vec![1u8];
    let mut alpha = 1;
    for _ in 0..ne {
        alpha = mul(alpha, 2);
        let mut next = vec![0; generator.len() + 1];
        for (i, &v) in generator.iter().enumerate() {
            next[i] ^= v;
            next[i + 1] ^= mul(v, alpha);
        }
        generator = next;
    }
    let mut rem = data.to_vec();
    rem.resize(data.len() + ne, 0);
    for i in 0..data.len() {
        let c = rem[i];
        for j in 1..=ne { rem[i + j] ^= mul(generator[j], c); }
    }
    rem[data.len()..].to_vec()
}

struct Placement { n: i32, map: Vec<Option<(usize, usize)>> }
impl Placement {
    fn module(&mut self, mut r: i32, mut c: i32, k: usize, bit: usize) {
        if r < 0 { r += self.n; c += 4 - ((self.n + 4) % 8); }
        if c < 0 { c += self.n; r += 4 - ((self.n + 4) % 8); }
        self.map[(r * self.n + c) as usize] = Some((k, bit));
    }
    fn utah(&mut self, r: i32, c: i32, k: usize) {
        for (bit, (dr, dc)) in [(-2,-2),(-2,-1),(-1,-2),(-1,-1),(-1,0),(0,-2),(0,-1),(0,0)].iter().enumerate() {
            self.module(r + dr, c + dc, k, bit);
        }
    }
    fn corner(&mut self, k: usize, cells: &[(i32, i32)]) {
        for (bit, &(r,c)) in cells.iter().enumerate() { self.module(r,c,k,bit); }
    }
    fn new(n: usize) -> Self {
        let n = n as i32;
        let mut a = Self { n, map: vec![None; (n*n) as usize] };
        let (mut k, mut r, mut c) = (0,4,0);
        loop {
            if r == n && c == 0 {
                a.corner(k, &[(n-1,0),(n-1,1),(n-1,2),(0,n-2),(0,n-1),(1,n-1),(2,n-1),(3,n-1)]); k += 1;
            }
            if r == n-2 && c == 0 && n % 4 != 0 {
                a.corner(k, &[(n-3,0),(n-2,0),(n-1,0),(0,n-4),(0,n-3),(0,n-2),(0,n-1),(1,n-1)]); k += 1;
            }
            if r == n-2 && c == 0 && n % 8 == 4 {
                a.corner(k, &[(n-3,0),(n-2,0),(n-1,0),(0,n-2),(0,n-1),(1,n-1),(2,n-1),(3,n-1)]); k += 1;
            }
            if r == n+4 && c == 2 && n % 8 == 0 {
                a.corner(k, &[(n-1,0),(n-1,n-1),(0,n-3),(0,n-2),(0,n-1),(1,n-3),(1,n-2),(1,n-1)]); k += 1;
            }
            loop {
                if r < n && c >= 0 && a.map[(r*n+c) as usize].is_none() { a.utah(r,c,k); k += 1; }
                r -= 2; c += 2;
                if !(r >= 0 && c < n) { break; }
            }
            r += 1; c += 3;
            loop {
                if r >= 0 && c < n && a.map[(r*n+c) as usize].is_none() { a.utah(r,c,k); k += 1; }
                r += 2; c -= 2;
                if !(r < n && c >= 0) { break; }
            }
            r += 3; c += 1;
            if !(r < n || c < n) { break; }
        }
        a
    }
}

impl Spec {
    fn new(size: usize, nd: usize, ne: usize) -> Self {
        let nc = nd + ne;
        let placement = Placement::new(size - 2);
        let mut cells = vec![(0,0); nc*8];
        for (i, cell) in placement.map.iter().enumerate() {
            if let Some((k, b)) = cell { cells[k*8+b] = (i/(size-2)+1, i%(size-2)+1); }
        }
        let parity_rows: Vec<Vec<u8>> = (0..nd).map(|i| {
            let mut data = vec![0; nd]; data[i] = 1; parity(&data, ne)
        }).collect();
        let mut generator = Vec::with_capacity(nd*8*nc*8);
        for i in 0..nd*8 {
            let mut data = vec![0; nd];
            data[i/8] = 1 << (7-i%8);
            let check: Vec<u8> = parity_rows[i/8].iter().map(|&c| mul(c,data[i/8])).collect();
            for cw in data.iter().chain(check.iter()) {
                for b in 0..8 { generator.push((cw >> (7-b)) & 1); }
            }
        }
        Self { nd, nc, cells, generator }
    }
}

pub fn get(size: usize) -> Result<Arc<Spec>, &'static str> {
    let i = SIZES.iter().position(|&(n,_,_)| n == size).ok_or("unsupported Data Matrix size")?;
    let (_, nd, ne) = SIZES[i];
    static CACHE: [OnceLock<Arc<Spec>>;9] = [const { OnceLock::new() };9];
    Ok(CACHE[i].get_or_init(|| Arc::new(Spec::new(size, nd, ne))).clone())
}

/// Match the Python ASCII-mode reader, including canonical padding checks.
/// Unsupported modes remain raw codeword candidates; never invent a payload.
pub fn payload(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for (i, &c) in data.iter().enumerate() {
        match c {
            1..=128 => out.push(c - 1),
            130..=229 => { out.push(b'0' + (c-130)/10); out.push(b'0' + (c-130)%10); }
            129 => {
                if out.is_empty() { return None; }
                let canonical = ascii_codewords(&out, data.len())?;
                return if canonical[i..] == data[i..] { Some(out) } else { None };
            }
            _ => return None,
        }
    }
    Some(out)
}

fn ascii_codewords(text: &[u8], nd: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if i+1 < text.len() && text[i].is_ascii_digit() && text[i+1].is_ascii_digit() {
            out.push(130 + (text[i]-b'0')*10 + (text[i+1]-b'0')); i += 2;
        } else { out.push(text[i]+1); i += 1; }
    }
    if out.len() > nd { return None; }
    if out.len() < nd { out.push(129); }
    while out.len() < nd {
        let v = 129 + (149*(out.len()+1)) % 253 + 1;
        out.push(if v <= 254 { v as u8 } else { (v-254) as u8 });
    }
    Some(out)
}
