//! KEEL: an all-token KV-cache codec, simulated in place for measurement (the recall test in Desktop\AI\Compression).
//!
//! When a token leaves the hot window (the last `window` positions) its K and V rows are coded once and written back
//! dequantized, exactly as keel.py does in PyTorch: keys are un-RoPEd, the frozen per-channel mean is removed, each head
//! vector goes through an orthonormal Walsh-Hadamard transform, is divided by its RMS (kept as fp16) and snapped to the
//! nearest Lloyd-Max level for N(0,1) (or a uniform step with Gaussian-centroid reconstruction), then everything is
//! undone. The first `sinks` positions are never coded. Attention then reads the dequantized rows: the arithmetic is the
//! codec's, the storage is not (rows stay f32/f16), so this measures quality, not memory or speed.
//!
//! Off unless configured: `CUBE_KEEL=LK,LV[,S,W]` at start, or the serve command `KEEL SET LK,LV[,S,W]`.
//! LK / LV: levels (2,3,4,6,8,12,16,32), `u<step>` for uniform steps, 0 = leave that tensor exact. Defaults S=4, W=64.
//! Serve: `KEEL SET spec | KEEL OFF | KEEL MARK | KEEL REWIND | KEEL AGE | KEEL STATS` (see serve.rs). SET at a position > 0
//! is allowed while nothing is coded: the rows already there are coded by the next forward or by AGE (code every row
//! that is out of the hot window now).

/// Lloyd-Max levels for N(0,1), identical to keel.py's `lloyd_max(L)` (Lloyd iteration on a 280,001-point grid).
pub fn levels(l: usize) -> Option<&'static [f32]> {
    Some(match l {
        2 => &[-0.797868669, 0.797900498],
        3 => &[-1.22402275, -2.59302742e-17, 1.22402275],
        4 => &[-1.51043856, -0.45277676, 0.452822924, 1.5104785],
        6 => &[-1.89365792, -1.00017047, -0.317731947, 0.317757815, 1.00017047, 1.89365792],
        8 => &[-2.15207386, -1.34403229, -0.756096482, -0.24511674, 0.245165706, 0.756145239, 1.344064, 2.15207386],
        12 => &[-2.49878597, -1.78341901, -1.28609431, -0.877117217, -0.512087464, -0.168513939, 0.168539181, 0.512087464, 0.877117217, 1.28609431, 1.78341901, 2.49878597],
        16 => &[-2.73306251, -2.06957459, -1.61862743, -1.25678527, -0.942840874, -0.657176495, -0.388331085, -0.128482446, 0.128532156, 0.388380796, 0.657226205, 0.942890525, 1.25683486, 1.61867678, 2.06962323, 2.73310781],
        32 => &[
            -3.26727939, -2.69853163, -2.32569337, -2.03699136, -1.79562032, -1.58455968, -1.39445245, -1.21953666, -1.05599296, -0.901123822, -0.752891958, -0.609761, -0.470529765, -0.334164023, -0.199751511, -0.0664517358,
            0.0665016621, 0.19980143, 0.334213942, 0.470579684, 0.609810948, 0.752941847, 0.90117377, 1.05604279, 1.21958661, 1.39450228, 1.58460951, 1.79567015, 2.03704119, 2.32574296, 2.69858098, 3.26732588,
        ],
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Q {
    Exact,
    Levels(usize),
    Uniform(f32),
}

#[derive(Clone, Debug)]
pub struct KeelCfg {
    pub k: Q,
    pub v: Q,
    pub sinks: usize,
    pub window: usize,
    /// keys coded after RoPE: y = H (k_post - R_p mu), mu the frozen pre-RoPE mean rotated to the key's position
    /// (spec suffix `post`). Scores are then (H q).y + q.(R_p mu): no inverse transform or RoPE per key at decode.
    pub post: bool,
    /// post-RoPE only: keep the key mean in the top-k RoPE pairs only (by |mu_i|^2 + |mu_{i+half}|^2; unrotated dims
    /// keep theirs), the rest stays in the coded signal (spec suffix `postK`, e.g. `post8`). 0 = the whole mean.
    pub post_topk: usize,
    /// V rows are already in the Hadamard domain (H folded into W_v / W_o): code V without the transforms
    pub vfold: bool,
}

impl KeelCfg {
    pub fn parse(s: &str) -> Result<KeelCfg, String> {
        let mut f: Vec<&str> = s.split(',').map(|x| x.trim()).collect();
        let mut post_topk = 0usize;
        let post = match f.last() {
            Some(x) if x.starts_with("post") => {
                post_topk = if x.len() > 4 { x[4..].parse().map_err(|_| format!("keel spec '{s}': postK wants a number"))? } else { 0 };
                true
            }
            _ => false,
        };
        if post {
            f.pop();
        }
        if f.len() < 2 || f.len() > 4 {
            return Err(format!("keel spec '{s}': want LK,LV[,S,W][,post]"));
        }
        let q = |x: &str| -> Result<Q, String> {
            if let Some(st) = x.strip_prefix('u') {
                let d: f32 = st.parse().map_err(|_| format!("bad uniform step '{x}'"))?;
                if d > 0.0 {
                    Ok(Q::Uniform(d))
                } else {
                    Err(format!("uniform step must be > 0: '{x}'"))
                }
            } else {
                let l: usize = x.parse().map_err(|_| format!("bad level count '{x}'"))?;
                if l == 0 {
                    Ok(Q::Exact)
                } else if levels(l).is_some() {
                    Ok(Q::Levels(l))
                } else {
                    Err(format!("no Lloyd-Max table for {l} levels (2,3,4,6,8,12,16,32)"))
                }
            }
        };
        let num = |i: usize, d: usize| -> Result<usize, String> { f.get(i).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad number '{x}'"))) };
        Ok(KeelCfg { k: q(f[0])?, v: q(f[1])?, sinks: num(2, 4)?, window: num(3, 64)?, post, post_topk, vfold: false })
    }
    pub fn from_env() -> Option<KeelCfg> {
        let s = std::env::var("CUBE_KEEL").ok()?;
        match KeelCfg::parse(&s) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("CUBE_KEEL ignored: {e}");
                None
            }
        }
    }
}

/// Row access to one layer's KV cache (positions are absolute; the engine maps them to its storage).
pub trait Rows {
    fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]);
    fn set(&mut self, p: usize, k: &[f32], v: &[f32]);
}

/// Offset census of one layer's keys over positions [lo, hi): per KV head, the share of key energy in the mean of the
/// pre-RoPE keys, rho = |mu|^2 / E|k|^2, and how |mu|^2 is spread: the share in the rotated dims (the first 2*half; all
/// of them for full RoPE) and, within those, the share in the top-4 and top-8 RoPE pairs (i, i+half) by |mu_i|^2 +
/// |mu_{i+half}|^2. Rows are read exact (KEEL off) and un-RoPEd with the engine's own `Rope`.
/// Returns per head [rho, top4, top8, rotated share, rows] and the mean itself.
pub fn census(lo: usize, hi: usize, nkv: usize, hd: usize, half: usize, rows: &dyn Rows, rope: &dyn Rope) -> Vec<([f64; 5], Vec<f64>)> {
    let kvd = nkv * hd;
    let (mut k, mut v) = (vec![0f32; kvd], vec![0f32; kvd]);
    let mut sum = vec![0f64; kvd];
    let mut sq = vec![0f64; nkv];
    for p in lo..hi {
        rows.get(p, &mut k, &mut v);
        for h in 0..nkv {
            let x = &mut k[h * hd..(h + 1) * hd];
            rope.apply(p, x, true);
            for (s, &a) in sum[h * hd..(h + 1) * hd].iter_mut().zip(x.iter()) {
                *s += a as f64;
            }
            sq[h] += x.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>();
        }
    }
    let n = hi.saturating_sub(lo).max(1) as f64;
    (0..nkv)
        .map(|h| {
            let mu: Vec<f64> = sum[h * hd..(h + 1) * hd].iter().map(|s| s / n).collect();
            let mu2: f64 = mu.iter().map(|m| m * m).sum();
            let rho = mu2 / (sq[h] / n).max(1e-30);
            let mut pairs: Vec<f64> = (0..half).map(|i| mu[i] * mu[i] + mu[i + half] * mu[i + half]).collect();
            let rot: f64 = pairs.iter().sum();
            pairs.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let top = |k: usize| pairs.iter().take(k).sum::<f64>() / rot.max(1e-30);
            ([rho, top(4), top(8), rot / mu2.max(1e-30), n], mu)
        })
        .collect()
}

/// Write a census of `layers` (layer, rows, rope) to `path` as CSV.
pub fn census_csv(path: &str, model: &str, lo: usize, hi: usize, nkv: usize, hd: usize, half: usize, layers: Vec<(usize, &dyn Rows)>, rope: &dyn Rope) -> String {
    use std::io::Write;
    let mut out = String::from("model,layer,kv_head,rho,top4_pairs,top8_pairs,rotated_share,rows,mu\n");
    for (l, rows) in layers {
        for (h, (c, mu)) in census(lo, hi, nkv, hd, half, rows, rope).iter().enumerate() {
            let m: Vec<String> = mu.iter().map(|x| format!("{x:.6e}")).collect();
            out += &format!("{model},{l},{h},{:.5},{:.5},{:.5},{:.5},{},{}\n", c[0], c[1], c[2], c[3], c[4] as usize, m.join(" "));
        }
    }
    match std::fs::File::create(path).and_then(|mut f| f.write_all(out.as_bytes())) {
        Ok(()) => format!("OK census rows [{lo}, {hi}) -> {path}"),
        Err(e) => format!("ERR census: {path}: {e}"),
    }
}

/// RoPE of one head vector at position p: `inverse` undoes it. Implemented by each engine with its own tables.
pub trait Rope {
    fn apply(&self, p: usize, x: &mut [f32], inverse: bool);
    /// rotated pairs (i, i + half), i < half
    fn half(&self) -> usize;
}

pub struct Keel {
    pub cfg: KeelCfg,
    done: Vec<usize>,
    mu: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    mark: Option<(Vec<usize>, Vec<bool>)>,
    backup: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
    pub rows_coded: u64,
    /// keep every coded row's codes (packed, see `CodeRow`) so the conversation ledger can store the cache compressed
    /// and rebuild these exact rows; per layer, rows [sinks, done) in order. Off unless the ledger asks.
    pub keep_codes: bool,
    codes: Vec<Vec<u8>>,
    row_bytes: Option<usize>,
}

/// Bits per level index for `l` levels.
pub fn level_bits(l: usize) -> usize {
    (usize::BITS - (l.max(2) - 1).leading_zeros()) as usize
}

/// One coded row of `nkv` heads x `hd` values: K codes, V codes (each packed at `level_bits`), then the per-head fp16
/// scales of K and V.
#[derive(Clone, Copy, Debug)]
pub struct CodeRow {
    pub nkv: usize,
    pub hd: usize,
    pub lk: usize,
    pub lv: usize,
}

impl CodeRow {
    fn kbytes(&self) -> usize {
        (self.nkv * self.hd * level_bits(self.lk)).div_ceil(8)
    }
    fn vbytes(&self) -> usize {
        (self.nkv * self.hd * level_bits(self.lv)).div_ceil(8)
    }
    pub fn bytes(&self) -> usize {
        self.kbytes() + self.vbytes() + 4 * self.nkv
    }
    pub fn pack(&self, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32], out: &mut Vec<u8>) {
        pack_bits(kc, level_bits(self.lk), out);
        pack_bits(vc, level_bits(self.lv), out);
        for s in ks.iter().chain(vs) {
            out.extend_from_slice(&crate::kernels::f32_to_f16(*s).to_le_bytes());
        }
    }
    /// (K codes, K scales, V codes, V scales)
    pub fn unpack(&self, b: &[u8]) -> (Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>) {
        let n = self.nkv * self.hd;
        let (kb, vb) = (self.kbytes(), self.vbytes());
        let kc = unpack_bits(&b[..kb], level_bits(self.lk), n);
        let vc = unpack_bits(&b[kb..kb + vb], level_bits(self.lv), n);
        let sc: Vec<f32> = b[kb + vb..kb + vb + 4 * self.nkv].chunks(2).map(|c| crate::kernels::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        (kc, sc[..self.nkv].to_vec(), vc, sc[self.nkv..].to_vec())
    }
}

fn pack_bits(c: &[u8], bits: usize, out: &mut Vec<u8>) {
    let (mut acc, mut nb) = (0u32, 0usize);
    for &x in c {
        acc |= (x as u32) << nb;
        nb += bits;
        while nb >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            nb -= 8;
        }
    }
    if nb > 0 {
        out.push(acc as u8);
    }
}

fn unpack_bits(b: &[u8], bits: usize, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let (mut acc, mut nb, mut i) = (0u32, 0usize, 0usize);
    let mask = (1u32 << bits) - 1;
    while out.len() < n {
        while nb < bits {
            acc |= (b[i] as u32) << nb;
            i += 1;
            nb += 8;
        }
        out.push((acc & mask) as u8);
        acc >>= bits;
        nb -= bits;
    }
    out
}

/// The rows `Keel::age` wrote for position `p` from their codes: the same arithmetic, so the same bits.
#[allow(clippy::too_many_arguments)]
pub fn decode_row(cfg: &KeelCfg, nkv: usize, hd: usize, p: usize, mu: (&[f32], &[f32]), rope: &dyn Rope, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32], k: &mut [f32], v: &mut [f32]) {
    let (Q::Levels(lk), Q::Levels(lv)) = (cfg.k, cfg.v) else { panic!("decode_row: Lloyd-Max levels only") };
    let (ck, cv) = (levels(lk).unwrap(), levels(lv).unwrap());
    let (mk, mv) = mu;
    for h in 0..nkv {
        let s = h * hd..(h + 1) * hd;
        let x = &mut k[s.clone()];
        for (a, &c) in x.iter_mut().zip(&kc[s.clone()]) {
            *a = ck[c as usize] * ks[h];
        }
        fwht(x);
        if cfg.post {
            let mut rmu = mk[s.clone()].to_vec();
            rope.apply(p, &mut rmu, false);
            x.iter_mut().zip(&rmu).for_each(|(a, m)| *a += m);
        } else {
            x.iter_mut().zip(&mk[s.clone()]).for_each(|(a, m)| *a += m);
            rope.apply(p, x, false);
        }
        let y = &mut v[s.clone()];
        for (a, &c) in y.iter_mut().zip(&vc[s.clone()]) {
            *a = cv[c as usize] * vs[h];
        }
        if !cfg.vfold {
            fwht(y);
        }
        y.iter_mut().zip(&mv[s.clone()]).for_each(|(a, m)| *a += m);
    }
}

impl Keel {
    pub fn new(cfg: KeelCfg, layers: usize) -> Keel {
        Keel { cfg, done: vec![0; layers], mu: vec![None; layers], mark: None, backup: Vec::new(), rows_coded: 0, keep_codes: false, codes: vec![Vec::new(); layers], row_bytes: None }
    }
    /// The packed-row layout, when both tensors use Lloyd-Max levels (else codes are not kept).
    pub fn code_row(&self, nkv: usize, hd: usize) -> Option<CodeRow> {
        match (self.cfg.k, self.cfg.v) {
            (Q::Levels(lk), Q::Levels(lv)) => Some(CodeRow { nkv, hd, lk, lv }),
            _ => None,
        }
    }
    /// Bytes per kept code row once known.
    pub fn row_bytes(&self) -> Option<usize> {
        self.row_bytes
    }
    pub fn set_row_bytes(&mut self, b: usize) {
        self.row_bytes = Some(b);
    }
    /// Layer `l`'s kept codes: rows [sinks, sinks + len / row bytes).
    pub fn codes(&self, l: usize) -> &[u8] {
        &self.codes[l]
    }
    /// Restore a saved state (the ledger): coded ranges, frozen means and kept codes per layer.
    pub fn import(&mut self, done: Vec<usize>, mu: Vec<Option<(Vec<f32>, Vec<f32>)>>, codes: Vec<Vec<u8>>) {
        self.done = done;
        self.mu = mu;
        self.codes = codes;
        self.mark = None;
        self.backup.clear();
        self.rows_coded = self.done.iter().map(|&d| d.saturating_sub(self.cfg.sinks) as u64).sum();
    }
    pub fn reset(&mut self) {
        self.done.iter_mut().for_each(|d| *d = 0);
        self.mu.iter_mut().for_each(|m| *m = None);
        self.mark = None;
        self.backup.clear();
        self.rows_coded = 0;
        self.codes.iter_mut().for_each(|c| c.clear());
    }
    /// Score error of layer `l`'s coded rows against their originals in the MARK backup, for the query `q`
    /// (heads x hd, rotated): (sum of squared errors of scale * q.(k_now - k_orig), sum of squared exact scores, count)
    /// over every head and every backed-up position of the layer.
    pub fn score_error(&self, l: usize, q: &[f32], nh: usize, nkv: usize, hd: usize, scale: f32, rows: &dyn Rows) -> (f64, f64, usize) {
        let kvd = nkv * hd;
        let g = nh / nkv;
        let (mut k, mut v) = (vec![0f32; kvd], vec![0f32; kvd]);
        let (mut se, mut ss, mut n) = (0f64, 0f64, 0usize);
        for (bl, p, ko, _) in &self.backup {
            if *bl != l {
                continue;
            }
            rows.get(*p, &mut k, &mut v);
            for hh in 0..nh {
                let kvh = hh / g;
                let qh = &q[hh * hd..(hh + 1) * hd];
                let (mut d, mut s) = (0f64, 0f64);
                for e in 0..hd {
                    let o = kvh * hd + e;
                    d += qh[e] as f64 * (k[o] - ko[o]) as f64;
                    s += qh[e] as f64 * ko[o] as f64;
                }
                se += (d * scale as f64).powi(2);
                ss += (s * scale as f64).powi(2);
                n += 1;
            }
        }
        (se, ss, n)
    }

    /// Layer `l` is coded on positions [sinks, done(l)).
    pub fn done(&self, l: usize) -> usize {
        self.done[l]
    }
    /// Layer `l`'s frozen means (pre-RoPE keys, values), once its first rows are coded.
    pub fn mu(&self, l: usize) -> Option<(&[f32], &[f32])> {
        self.mu[l].as_ref().map(|(k, v)| (k.as_slice(), v.as_slice()))
    }
    /// Positions from `p` on will be rewritten: let them be coded again when they age.
    pub fn truncate(&mut self, p: usize) {
        self.done.iter_mut().for_each(|d| *d = (*d).min(p));
        self.cut_codes();
    }
    /// Drop kept codes past each layer's coded range.
    fn cut_codes(&mut self) {
        let sinks = self.cfg.sinks;
        for l in 0..self.codes.len() {
            if self.codes[l].is_empty() {
                continue;
            }
            if let Some(rb) = self.row_bytes {
                let keep = self.done[l].saturating_sub(sinks) * rb;
                self.codes[l].truncate(keep);
            }
        }
    }
    /// Remember the coded state; later codings are backed up so `rewind` can restore it exactly.
    pub fn mark(&mut self) {
        self.mark = Some((self.done.clone(), self.mu.iter().map(|m| m.is_some()).collect()));
        self.backup.clear();
    }
    /// Undo every coding since `mark`: returns the original rows (layer, position, k, v), newest first, for the engine
    /// to write back, and restores the coded positions. The mark stays.
    pub fn rewind(&mut self) -> Vec<(usize, usize, Vec<f32>, Vec<f32>)> {
        let Some((done, had_mu)) = self.mark.clone() else { return Vec::new() };
        let mut b = std::mem::take(&mut self.backup);
        b.reverse();
        self.done = done;
        self.cut_codes();
        for (m, had) in self.mu.iter_mut().zip(had_mu) {
            if !had {
                *m = None;
            }
        }
        b
    }
    pub fn stats(&self) -> String {
        let layers = self.mu.iter().filter(|m| m.is_some()).count();
        format!("K {:?}{} V {:?} sinks {} window {} | rows coded {} | layers active {} | backup rows {}", self.cfg.k, if self.cfg.post { if self.cfg.post_topk > 0 { " post-RoPE (mean in top pairs)" } else { " post-RoPE" } } else { "" }, self.cfg.v, self.cfg.sinks, self.cfg.window, self.rows_coded, layers, self.backup.len())
    }

    /// Code layer `l`'s rows [max(done, sinks), upto) once. `nkv` heads of `hd` values per row.
    pub fn age(&mut self, l: usize, upto: usize, nkv: usize, hd: usize, rows: &mut dyn Rows, rope: &dyn Rope) {
        self.age_emit(l, upto, nkv, hd, rows, rope, None)
    }

    /// `age`, also handing each coded row to `emit(p, k codes, k scales, v codes, v scales)`: one level index per value
    /// (nkv x hd) and one fp16-rounded scale per head. Only for Lloyd-Max levels on both tensors (else nothing is emitted).
    #[allow(clippy::too_many_arguments)]
    pub fn age_emit(&mut self, l: usize, upto: usize, nkv: usize, hd: usize, rows: &mut dyn Rows, rope: &dyn Rope, mut emit: Option<&mut dyn FnMut(usize, &[u8], &[f32], &[u8], &[f32])>) {
        let emits = matches!((self.cfg.k, self.cfg.v), (Q::Levels(_), Q::Levels(_)));
        let lo = self.done[l].max(self.cfg.sinks);
        if upto <= lo {
            return;
        }
        let kvd = nkv * hd;
        let (mut k, mut v) = (vec![0f32; kvd], vec![0f32; kvd]);
        if self.mu[l].is_none() {
            // frozen means of pre-RoPE keys and of values over the positions coded first, sinks excluded
            let (mut mk, mut mv) = (vec![0f64; kvd], vec![0f64; kvd]);
            for p in self.cfg.sinks..upto {
                rows.get(p, &mut k, &mut v);
                for h in 0..nkv {
                    rope.apply(p, &mut k[h * hd..(h + 1) * hd], true);
                }
                for d in 0..kvd {
                    mk[d] += k[d] as f64;
                    mv[d] += v[d] as f64;
                }
            }
            let c = (upto - self.cfg.sinks) as f64;
            let mut mkf: Vec<f32> = mk.iter().map(|x| (x / c) as f32).collect();
            let half = rope.half();
            if self.cfg.post && self.cfg.post_topk > 0 && self.cfg.post_topk < half {
                // arm E: only the top-k rotated pairs of the key mean are removed (and folded into the scores)
                for h in 0..nkv {
                    let m = &mut mkf[h * hd..(h + 1) * hd];
                    let mut idx: Vec<usize> = (0..half).collect();
                    idx.sort_by(|&a, &b| (m[b] * m[b] + m[b + half] * m[b + half]).partial_cmp(&(m[a] * m[a] + m[a + half] * m[a + half])).unwrap());
                    for &i in &idx[self.cfg.post_topk..] {
                        m[i] = 0.0;
                        m[i + half] = 0.0;
                    }
                }
            }
            self.mu[l] = Some((mkf, mv.iter().map(|x| (x / c) as f32).collect()));
        }
        let (mk, mv) = self.mu[l].clone().unwrap();
        let (mut kc, mut vc) = (vec![0u8; kvd], vec![0u8; kvd]);
        let (mut ks, mut vs) = (vec![0f32; nkv], vec![0f32; nkv]);
        for p in lo..upto {
            rows.get(p, &mut k, &mut v);
            if self.mark.is_some() {
                self.backup.push((l, p, k.clone(), v.clone()));
            }
            for h in 0..nkv {
                let s = h * hd..(h + 1) * hd;
                if self.cfg.k != Q::Exact && self.cfg.post {
                    // post-RoPE: subtract the pre-RoPE mean rotated to p, code, add it back (PRO-KV, arXiv 2612.19709)
                    let mut rmu = mk[s.clone()].to_vec();
                    rope.apply(p, &mut rmu, false);
                    let x = &mut k[s.clone()];
                    x.iter_mut().zip(&rmu).for_each(|(a, m)| *a -= m);
                    ks[h] = code_into(x, self.cfg.k, &mut kc[s.clone()]);
                    x.iter_mut().zip(&rmu).for_each(|(a, m)| *a += m);
                } else if self.cfg.k != Q::Exact {
                    let x = &mut k[s.clone()];
                    rope.apply(p, x, true);
                    x.iter_mut().zip(&mk[s.clone()]).for_each(|(a, m)| *a -= m);
                    ks[h] = code_into(x, self.cfg.k, &mut kc[s.clone()]);
                    x.iter_mut().zip(&mk[s.clone()]).for_each(|(a, m)| *a += m);
                    rope.apply(p, x, false);
                }
                if self.cfg.v != Q::Exact {
                    let x = &mut v[s.clone()];
                    x.iter_mut().zip(&mv[s.clone()]).for_each(|(a, m)| *a -= m);
                    vs[h] = code_into_t(x, self.cfg.v, &mut vc[s.clone()], !self.cfg.vfold);
                    x.iter_mut().zip(&mv[s.clone()]).for_each(|(a, m)| *a += m);
                }
            }
            rows.set(p, &k, &v);
            if emits && self.keep_codes {
                if let (Q::Levels(lk), Q::Levels(lv)) = (self.cfg.k, self.cfg.v) {
                    let cr = CodeRow { nkv, hd, lk, lv };
                    self.row_bytes = Some(cr.bytes());
                    // rows must be contiguous from the sinks: a gap (codes not kept for earlier rows) stops keeping
                    if self.codes[l].len() == (p - self.cfg.sinks) * cr.bytes() {
                        cr.pack(&kc, &ks, &vc, &vs, &mut self.codes[l]);
                    }
                }
            }
            if emits {
                if let Some(f) = emit.as_mut() {
                    f(p, &kc, &ks, &vc, &vs);
                }
            }
        }
        self.rows_coded += (upto - lo) as u64;
        self.done[l] = upto;
    }
}

/// In-place orthonormal Walsh-Hadamard transform (Sylvester order, scaled by 1/sqrt(n)); its own inverse.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    assert!(n.is_power_of_two(), "Hadamard needs a power-of-two head dim, got {n}");
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|a| *a *= s);
}

fn f16_round(x: f32) -> f32 {
    crate::kernels::f16_to_f32(crate::kernels::f32_to_f16(x))
}

fn erf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 is too coarse for tail cells; use the complementary-error continued fraction via
    // the series below for |x| < 3 and the asymptotic tail beyond (relative error < 1e-9 over the range used).
    if x.abs() < 3.0 {
        let mut sum = x;
        let mut term = x;
        let x2 = x * x;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= -x2 / n;
            let add = term / (2.0 * n + 1.0);
            sum += add;
            if add.abs() < 1e-17 {
                break;
            }
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let s = x.signum();
        let a = x.abs();
        // erfc(a) ~ exp(-a^2)/(a sqrt(pi)) * (1 - 1/(2a^2) + 3/(4a^4) - 15/(8a^6))
        let a2 = a * a;
        let erfc = (-a2).exp() / (a * std::f64::consts::PI.sqrt()) * (1.0 - 1.0 / (2.0 * a2) + 3.0 / (4.0 * a2 * a2) - 15.0 / (8.0 * a2 * a2 * a2));
        s * (1.0 - erfc)
    }
}

fn phi(t: f64) -> f64 {
    (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn big_phi(t: f64) -> f64 {
    0.5 * (1.0 + erf(t / std::f64::consts::SQRT_2))
}

/// Code one head vector in place: Hadamard, RMS scale (fp16), nearest level, back.
pub fn code(x: &mut [f32], q: Q) {
    let mut c = vec![0u8; x.len()];
    code_into(x, q, &mut c);
}

/// `code`, writing each value's level index into `codes` (Lloyd-Max only; uniform steps leave it 0); returns the scale.
pub fn code_into(x: &mut [f32], q: Q, codes: &mut [u8]) -> f32 {
    code_into_t(x, q, codes, true)
}

/// `code_into` with the transforms optional: `transform` = false codes a vector that is already in the Hadamard domain
/// (V with H folded into W_v) and leaves the dequantized vector there. The codes are the same either way.
pub fn code_into_t(x: &mut [f32], q: Q, codes: &mut [u8], transform: bool) -> f32 {
    if transform {
        fwht(x);
    }
    let n = x.len() as f32;
    let s = f16_round(((x.iter().map(|a| a * a).sum::<f32>() / n).sqrt()).max(1e-8));
    match q {
        Q::Exact => {}
        Q::Levels(l) => {
            let c = levels(l).unwrap();
            for (a, cd) in x.iter_mut().zip(codes.iter_mut()) {
                let z = *a / s;
                // keel.py: torch.bucketize(z, midpoints) (right=False): first midpoint >= z
                let mut i = 0;
                while i + 1 < c.len() && z > (c[i] + c[i + 1]) / 2.0 {
                    i += 1;
                }
                *a = c[i] * s;
                *cd = i as u8;
            }
        }
        Q::Uniform(d) => {
            for a in x.iter_mut() {
                let z = (*a / s) as f64;
                let i = (z / d as f64).round_ties_even();
                let (lo, hi) = ((i - 0.5) * d as f64, (i + 0.5) * d as f64);
                let den = big_phi(hi) - big_phi(lo);
                let c = if den > 1e-9 { (phi(lo) - phi(hi)) / den } else { i * d as f64 };
                *a = c as f32 * s;
            }
        }
    }
    if transform {
        fwht(x);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_orthonormal_involution() {
        let mut x: Vec<f32> = (0..64).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3).collect();
        let x0 = x.clone();
        let n0: f32 = x.iter().map(|a| a * a).sum();
        fwht(&mut x);
        let n1: f32 = x.iter().map(|a| a * a).sum();
        assert!((n0 - n1).abs() < 1e-4 * n0);
        fwht(&mut x);
        for (a, b) in x.iter().zip(&x0) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn erf_matches_known_values() {
        for (x, e) in [(0.5, 0.520499877813047), (1.0, 0.842700792949715), (2.0, 0.995322265018953), (3.5, 0.999999256901628)] {
            assert!((erf(x) - e).abs() < 1e-9, "erf({x}) = {} want {e}", erf(x));
        }
    }

    struct VRows {
        k: Vec<f32>,
        v: Vec<f32>,
        kvd: usize,
    }
    impl Rows for VRows {
        fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]) {
            k.copy_from_slice(&self.k[p * self.kvd..(p + 1) * self.kvd]);
            v.copy_from_slice(&self.v[p * self.kvd..(p + 1) * self.kvd]);
        }
        fn set(&mut self, p: usize, k: &[f32], v: &[f32]) {
            self.k[p * self.kvd..(p + 1) * self.kvd].copy_from_slice(k);
            self.v[p * self.kvd..(p + 1) * self.kvd].copy_from_slice(v);
        }
    }
    struct TRope {
        cos: Vec<f32>,
        sin: Vec<f32>,
        half: usize,
    }
    impl Rope for TRope {
        fn half(&self) -> usize {
            self.half
        }
        fn apply(&self, p: usize, x: &mut [f32], inverse: bool) {
            for i in 0..self.half {
                let (c, s) = (self.cos[p * self.half + i], self.sin[p * self.half + i]);
                let (a, b) = (x[i], x[i + self.half]);
                if inverse {
                    x[i] = a * c + b * s;
                    x[i + self.half] = b * c - a * s;
                } else {
                    x[i] = a * c - b * s;
                    x[i + self.half] = b * c + a * s;
                }
            }
        }
    }

    /// census: rows = RoPE_p(mu + noise) with a known mean in two RoPE pairs -> rho = |mu|^2 / (|mu|^2 + hd sigma^2),
    /// top-4 share 1, rotated share 1 (full RoPE); a second head with no mean -> rho ~ 0
    #[test]
    fn census_recovers_a_planted_mean() {
        let (nkv, hd, half, t) = (2usize, 64usize, 32usize, 4000usize);
        let (mut cos, mut sin) = (vec![0f32; t * half], vec![0f32; t * half]);
        for p in 0..t {
            for i in 0..half {
                let a = p as f64 * 10000f64.powf(-((2 * i) as f64) / hd as f64);
                cos[p * half + i] = a.cos() as f32;
                sin[p * half + i] = a.sin() as f32;
            }
        }
        let rope = TRope { cos, sin, half };
        let mut mu = vec![0f32; hd];
        mu[3] = 2.0;
        mu[3 + half] = 1.0;
        mu[20] = 1.5;
        let mut seed = 99u64;
        let mut noise = || {
            // sum of 12 uniforms - 6: unit variance
            (0..12).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 11) as f64 / (1u64 << 53) as f64
            }).sum::<f64>() as f32 - 6.0
        };
        let kvd = nkv * hd;
        let mut k = vec![0f32; t * kvd];
        for p in 0..t {
            for h in 0..nkv {
                let x = &mut k[p * kvd + h * hd..p * kvd + (h + 1) * hd];
                for e in 0..hd {
                    x[e] = if h == 0 { mu[e] } else { 0.0 } + 0.5 * noise();
                }
                rope.apply(p, x, false);
            }
        }
        let rows = VRows { k, v: vec![0f32; t * kvd], kvd };
        let c: Vec<[f64; 5]> = census(4, t, nkv, hd, half, &rows, &rope).into_iter().map(|(c, _)| c).collect();
        // arm E: post-RoPE with the key mean kept in its top-2 pairs only -> exactly the two planted pairs survive
        let mut kl = Keel::new(KeelCfg::parse("8,3,4,64,post2").unwrap(), 1);
        let mut rows2 = VRows { k: rows.k.clone(), v: rows.v.clone(), kvd };
        kl.age(0, t - 64, nkv, hd, &mut rows2, &rope);
        let (mk, _) = kl.mu(0).unwrap();
        let live: Vec<usize> = (0..half).filter(|&i| mk[i] != 0.0 || mk[i + half] != 0.0).collect();
        assert_eq!(live, vec![3, 20], "top-2 pairs of the head-0 mean");
        let m2: f64 = mu.iter().map(|&m| (m * m) as f64).sum();
        let want = m2 / (m2 + hd as f64 * 0.25);
        assert!((c[0][0] - want).abs() < 0.02, "rho {} want {want}", c[0][0]);
        assert!(c[0][1] > 0.99 && c[0][3] > 0.99, "{:?}", c[0]);
        assert!(c[1][0] < 0.01, "head without a mean: rho {}", c[1][0]);
    }

    /// Parity with keel.py: KEEL_PARITY=<json from the Python generator>. Ignored when the file is not given.
    #[test]
    fn parity_with_keel_py() {
        let Ok(path) = std::env::var("KEEL_PARITY") else { return };
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let (t, nkv, hd) = (j["T"].as_u64().unwrap() as usize, j["nkv"].as_u64().unwrap() as usize, j["hd"].as_u64().unwrap() as usize);
        let theta = j["theta"].as_f64().unwrap();
        let flat = |v: &serde_json::Value| -> Vec<f32> { v.as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32)).collect() };
        let half = hd / 2;
        let (mut cos, mut sin) = (vec![0f32; t * half], vec![0f32; t * half]);
        for p in 0..t {
            for i in 0..half {
                // keel.py: inv_freq in f32, angle = pos * inv in f32
                let inv = (1.0 / theta.powf(2.0 * i as f64 / hd as f64)) as f32;
                let a = p as f32 * inv;
                cos[p * half + i] = a.cos();
                sin[p * half + i] = a.sin();
            }
        }
        let rope = TRope { cos, sin, half };
        for case in j["cases"].as_array().unwrap() {
            let spec = case["spec"].as_str().unwrap();
            let mut rows = VRows { k: flat(&j["k_in"]), v: flat(&j["v_in"]), kvd: nkv * hd };
            let mut kl = Keel::new(KeelCfg::parse(spec).unwrap(), 1);
            kl.age(0, t - kl.cfg.window, nkv, hd, &mut rows, &rope);
            for (name, got, want) in [("K", &rows.k, flat(&case["k"])), ("V", &rows.v, flat(&case["v"]))] {
                let (mut same, mut worst, mut ssq) = (0usize, 0f32, 0f64);
                let scale = want.iter().map(|x| (x * x) as f64).sum::<f64>() / want.len() as f64;
                for (a, b) in got.iter().zip(&want) {
                    let d = (a - b).abs();
                    if d <= 1e-4 * (1.0 + b.abs()) {
                        same += 1;
                    }
                    worst = worst.max(d);
                    ssq += (d as f64) * (d as f64);
                }
                let rel = (ssq / got.len() as f64 / scale).sqrt();
                eprintln!("parity {spec} {name}: {:.4}% of values within 1e-4, rms diff / rms = {rel:.2e}, worst {worst:.3e}", 100.0 * same as f64 / got.len() as f64);
                assert!(rel < 1e-3, "{spec} {name}: rms diff {rel}");
            }
        }
    }

    #[test]
    fn parse_specs() {
        let c = KeelCfg::parse("16,4").unwrap();
        assert_eq!((c.k, c.v, c.sinks, c.window), (Q::Levels(16), Q::Levels(4), 4, 64));
        let c = KeelCfg::parse("u0.251,0,0,32").unwrap();
        assert_eq!((c.k, c.v, c.sinks, c.window), (Q::Uniform(0.251), Q::Exact, 0, 32));
        assert!(KeelCfg::parse("5,4").is_err());
        let c = KeelCfg::parse("8,3,post").unwrap();
        assert!(c.post && c.k == Q::Levels(8) && c.sinks == 4);
        assert!(!KeelCfg::parse("8,3").unwrap().post);
        let c = KeelCfg::parse("8,3,post8").unwrap();
        assert!(c.post && c.post_topk == 8);
    }
}

/// The serve `KEEL` command for an engine with `layers` layers; `rewind` writes the returned rows back.
pub fn command(keel: &mut Option<Keel>, layers: usize, pos: usize, cmd: &[&str], rewind: &mut dyn FnMut(Vec<(usize, usize, Vec<f32>, Vec<f32>)>)) -> String {
    match cmd.first().copied().unwrap_or("") {
        "SET" => {
            if pos != 0 && keel.as_ref().map_or(false, |k| k.rows_coded > 0) {
                return format!("ERR keel: rows are already coded - RESET first (pos {pos})");
            }
            match KeelCfg::parse(cmd.get(1).copied().unwrap_or("")) {
                Ok(c) => {
                    *keel = Some(Keel::new(c, layers));
                    format!("OK {}", keel.as_ref().unwrap().stats())
                }
                Err(e) => format!("ERR keel: {e}"),
            }
        }
        "OFF" => {
            *keel = None;
            "OK off".into()
        }
        "MARK" => match keel.as_mut() {
            Some(k) => {
                k.mark();
                "OK mark".into()
            }
            None => "ERR keel off".into(),
        },
        "REWIND" => match keel.as_mut() {
            Some(k) => {
                let b = k.rewind();
                let n = b.len();
                rewind(b);
                format!("OK rewind {n}")
            }
            None => "ERR keel off".into(),
        },
        "STATS" => keel.as_ref().map_or("K off".into(), |k| format!("K {}", k.stats())),
        _ => "ERR keel: SET spec | OFF | MARK | REWIND | AGE | STATS".into(),
    }
}
