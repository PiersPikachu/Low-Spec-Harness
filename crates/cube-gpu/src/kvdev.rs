//! KV device: the CPU engine's full-attention KV mirrored in VRAM, and decode attention there (`serve --kv-dev`).
//!
//! Per full-attention layer: every row exact in IEEE fp16 (the CPU `--kv16` cache's bits), and the KEEL codes of the
//! rows that left the hot window (keel.rs: keys 4-bit, values 2-bit for <= 4 levels else 4-bit, one fp16 scale per row
//! and KV head) with the layer's frozen means. Decode is split-K flash decoding (kernels.cu `kv_part` / `kv_reduce`):
//! KVDEV F16 reads every row exact; KVDEV KEEL reads the coded range [sinks, done) from the codes - keys decoded once per
//! tile and shared by the query group, values accumulated in the Hadamard domain - and only the sinks and the hot window
//! [done, pos] exact. Prompts (n > 1, nothing coded) attend over the exact rows with `kv_prefill` (query tiles).
//!
//! The exact store is full-size so one process can time both modes on the same prompt; KEEL mode reads only its
//! sinks + hot window from it, and `describe` reports the VRAM a KEEL-only store needs (codes + scales + a ring).

use super::*;
use cube_engine::backend::{KeelView, KvDevice};
use cube_engine::kernels::f32_to_f16;

/// hot-window rows a KEEL-only store would keep exact (ring), for the VRAM report
const RING: usize = 256;

struct Layer {
    kx: u64,
    vx: u64,
    kc: u64,
    vc: u64,
    ks: u64,
    vs: u64,
    muk: u64,
    muv: u64,
    sk: u64,
    sk_set: bool,
    /// exact rows [0, ex_hi) are on the device
    ex_hi: usize,
    /// codes for [co_lo, co_hi) (empty when co_hi == 0)
    co_lo: usize,
    co_hi: usize,
    /// value bits of the codes on the device, their level counts, and whether the keys are coded post-RoPE
    vb: usize,
    lev: (usize, usize),
    post: bool,
    mu: bool,
    /// host copy of the pre-RoPE key mean (the post-RoPE path builds its mean coefficients from it)
    mk: Vec<f32>,
    /// staged (not yet uploaded) exact rows: first position, fp16 K, V
    ex_run: (usize, Vec<u16>, Vec<u16>),
    /// staged codes: first position, packed K, packed V, K scales, V scales
    co_run: (usize, Vec<u8>, Vec<u8>, Vec<u16>, Vec<u16>),
}

pub struct GpuKv {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    mem: Mem,
    nkv: usize,
    hd: usize,
    nh: usize,
    cap: usize,

    sms: usize,
    layers: Vec<Option<Layer>>,
    cos: u64,
    sin: u64,
    /// cos / sin of j angle steps, j < 16, without the table's scale (post-RoPE kernel's per-tile recurrence)
    step: u64,
    /// tensor-core kernels usable (sm_80+, kernels compiled for this device by NVRTC)
    mma: bool,
    /// growable: per query head Hq*scale and mean coefficients (fp16 pairs)
    hqb: (u64, usize),
    lam: u64,
    lam_cur: (usize, usize),
    /// growable: queries, outputs (bytes), partials (parts)
    qb: (u64, usize),
    ob: (u64, usize),
    parts: (u64, u64, u64, usize),
    /// launch the decode kernels this many times per call (timing: kernel time without the per-call transfers)
    pub kernel_repeat: usize,
    /// blocks per SM the exact-row (fp16) decode kernel's splits aim for
    pub f16_bpsm: usize,
    /// blocks (splits) of the KEEL-B decode kernel (0: 2 per SM)
    pub keelb_blocks: usize,
    /// post-RoPE codes through the older kv_keelp kernel instead of KEEL-B (comparison)
    pub keelp_old: bool,
    /// V rows in the Hadamard domain (H folded into W_v / W_o): kv_reduce skips the inverse transform
    pub fold: bool,
    pub calls: [usize; 3],
    pub ms: [f64; 3],
    pub keys: [u64; 3],
}

// device buffers owned here, used from the session's thread
unsafe impl Send for GpuKv {}

fn up<T>(dst: u64, v: &[T]) -> Result<()> {
    if !v.is_empty() {
        unsafe { cu::memcpy_htod_sync(dst, v) }.map_err(|e| anyhow!("{e:?}"))?;
    }
    Ok(())
}

fn grow(b: &mut (u64, usize), bytes: usize) -> Result<u64> {
    if bytes > b.1 || b.0 == 0 {
        if b.0 != 0 {
            unsafe { cu::free_sync(b.0) }.map_err(|e| anyhow!("{e:?}"))?;
        }
        let want = bytes.max(256).next_power_of_two();
        b.0 = unsafe { cu::malloc_sync(want) }.map_err(|e| anyhow!("VRAM for KV attention ({:.0} MB): {e:?}", want as f64 / 1e6))?;
        b.1 = want;
    }
    Ok(b.0)
}

impl GpuKv {
    /// Allocate the mirror for `layers` (full-attention layers of a model with `nkv` KV heads of `hd`, `nh` query heads),
    /// `cap` positions; `cos` / `sin`: the engine's RoPE tables (cap x half).
    #[allow(clippy::too_many_arguments)]
    pub fn open(total_layers: usize, layers: &[usize], nkv: usize, hd: usize, nh: usize, cap: usize, cos: &[f32], sin: &[f32], half: usize) -> Result<GpuKv> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        ensure!(hd == 64 && half == 32, "the KV device kernels are built for head dim 64 with full RoPE (this model: {hd}, half {half})");
        ensure!(nh % nkv == 0 && nh / nkv <= 8, "query group {} > 8", nh / nkv);
        ensure!(cos.len() >= cap * half && sin.len() >= cap * half, "RoPE tables shorter than the context");
        let kvd = nkv * hd;
        let per = 2 * cap * kvd * 2 + 2 * cap * nkv * hd / 2 + 2 * cap * nkv * 2 + 2 * kvd * 4 + nh * 4;
        let need = per * layers.len() + 2 * cap * half * 4;
        if let Some((free, _)) = vram() {
            ensure!(need + 300_000_000 < free, "KV device needs {:.0} MB of VRAM, {:.0} MB free", need as f64 / 1e6, free as f64 / 1e6);
        }
        let sms = g.ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).map(|x| x.max(1) as usize).unwrap_or(30);
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let mut ls: Vec<Option<Layer>> = (0..total_layers).map(|_| None).collect();
        for &l in layers {
            ls[l] = Some(Layer {
                kx: mem.alloc(cap * kvd * 2)?,
                vx: mem.alloc(cap * kvd * 2)?,
                kc: mem.alloc(cap * nkv * hd / 2)?,
                vc: mem.alloc(cap * nkv * hd / 2)?,
                ks: mem.alloc(cap * nkv * 2)?,
                vs: mem.alloc(cap * nkv * 2)?,
                muk: mem.alloc(kvd * 4)?,
                muv: mem.alloc(kvd * 4)?,
                sk: mem.alloc(nh * 4)?,
                sk_set: false,
                ex_hi: 0,
                co_lo: 0,
                co_hi: 0,
                vb: 4,
                lev: (0, 0),
                post: false,
                mu: false,
                mk: vec![0.0; kvd],
                ex_run: (0, Vec::new(), Vec::new()),
                co_run: (0, Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            });
        }
        let cosd = mem.upload(&cos[..cap * half])?;
        let sind = mem.upload(&sin[..cap * half])?;
        let lam = mem.alloc(32 * 4)?;
        let mut st = vec![0f32; 2 * 16 * half];
        for j in 0..16 {
            for i in 0..half {
                let m = cos[i];   // position 0: the table's scale (YaRN) times cos 0
                st[j * half + i] = cos[j * half + i] / m;
                st[16 * half + j * half + i] = sin[j * half + i] / m;
            }
        }
        let step = mem.upload(&st)?;
        let mma = g.cc.0 >= 8 && PTX_BUILT.trim().is_empty();
        Ok(GpuKv { gpu: g, k, mem, nkv, hd, nh, cap, sms, layers: ls, cos: cosd, sin: sind, step, mma, hqb: (0, 0), lam, lam_cur: (0, 0), qb: (0, 0), ob: (0, 0), parts: (0, 0, 0, 0), kernel_repeat: 1, f16_bpsm: 4, keelb_blocks: 0, keelp_old: false, fold: false, calls: [0; 3], ms: [0.0; 3], keys: [0; 3] })
    }

    fn flush(&mut self, l: usize) -> Result<()> {
        let (nkv, hd) = (self.nkv, self.hd);
        let kvd = nkv * hd;
        let Some(ly) = self.layers[l].as_mut() else { return Ok(()) };
        if !ly.ex_run.1.is_empty() {
            let (p0, kk, vv) = std::mem::replace(&mut ly.ex_run, (0, Vec::new(), Vec::new()));
            let n = kk.len() / kvd;
            up(ly.kx + (p0 * kvd * 2) as u64, &kk)?;
            up(ly.vx + (p0 * kvd * 2) as u64, &vv)?;
            if p0 <= ly.ex_hi {
                ly.ex_hi = ly.ex_hi.max(p0 + n);
            }
        }
        if !ly.co_run.3.is_empty() {
            let (p0, kc, vc, ks, vs) = std::mem::replace(&mut ly.co_run, (0, Vec::new(), Vec::new(), Vec::new(), Vec::new()));
            let n = ks.len() / nkv;
            let vrow = nkv * hd * ly.vb / 8;
            up(ly.kc + (p0 * nkv * hd / 2) as u64, &kc)?;
            up(ly.vc + (p0 * vrow) as u64, &vc)?;
            up(ly.ks + (p0 * nkv * 2) as u64, &ks)?;
            up(ly.vs + (p0 * nkv * 2) as u64, &vs)?;
            if ly.co_hi == 0 {
                ly.co_lo = p0;
                ly.co_hi = p0 + n;
            } else if p0 <= ly.co_hi && p0 >= ly.co_lo {
                ly.co_hi = ly.co_hi.max(p0 + n);
            } else {
                ly.co_lo = p0;
                ly.co_hi = p0 + n;
            }
        }
        Ok(())
    }

    fn set_levels(&mut self, lk: usize, lv: usize) -> Result<()> {
        if self.lam_cur == (lk, lv) {
            return Ok(());
        }
        let (a, b) = (cube_engine::keel::levels(lk).context("KEEL key levels")?, cube_engine::keel::levels(lv).context("KEEL value levels")?);
        let mut t = [0f32; 32];
        t[..a.len()].copy_from_slice(a);
        t[16..16 + b.len()].copy_from_slice(b);
        up(self.lam, &t)?;
        self.lam_cur = (lk, lv);
        Ok(())
    }

    /// splits for `nkeys` keys: about 4 blocks per SM over the KV heads, at least 128 keys each (a multiple of 32)
    fn split(&self, nkeys: usize) -> (usize, usize) {
        self.split_t(nkeys, 4)
    }
    /// the same for `bpsm` blocks per SM
    fn split_t(&self, nkeys: usize, bpsm: usize) -> (usize, usize) {
        let target = bpsm.max(1) * self.sms;
        let s = (nkeys * self.nkv).div_ceil(target).div_ceil(32).max(4) * 32;
        (s, nkeys.div_ceil(s))
    }

    /// streaming multiprocessors of the device
    pub fn sms(&self) -> usize {
        self.sms
    }

    /// Post-RoPE keys: per query head, H q * scale and the mean coefficients [A_i | B_i] * scale with
    /// q.(R_p mu) = sum_i A_i C_i(p) + B_i S_i(p) (C, S the engine's RoPE table), packed as fp16 pairs and uploaded.
    fn post_query(&mut self, l: usize, q: &[f32], scale: f32) -> Result<u64> {
        let (nkv, hd, nh) = (self.nkv, self.hd, self.nh);
        let (g, half) = (nh / nkv, hd / 2);
        let mk = &self.layers[l].as_ref().unwrap().mk;
        let ntok = q.len() / (nh * hd);
        let mut out = vec![0u32; ntok * nh * hd];
        let mut h = vec![0f32; 2 * hd];
        for th in 0..ntok * nh {
            let (hh, qh) = (th % nh, &q[th * hd..(th + 1) * hd]);
            let kvh = hh / g;
            let mu = &mk[kvh * hd..(kvh + 1) * hd];
            h[..hd].copy_from_slice(qh);
            cube_engine::keel::fwht(&mut h[..hd]);
            for x in h[..hd].iter_mut() {
                *x *= scale;
            }
            for i in 0..half {
                let (qi, qj, a, b) = (qh[i], qh[i + half], mu[i], mu[i + half]);
                h[hd + i] = (qi * a + qj * b) * scale;
                h[hd + half + i] = (qj * a - qi * b) * scale;
            }
            for e in 0..hd {
                out[th * hd + e] = f32_to_f16(h[2 * e]) as u32 | ((f32_to_f16(h[2 * e + 1]) as u32) << 16);
            }
        }
        let d = grow(&mut self.hqb, out.len() * 4)?;
        up(d, &out)?;
        Ok(d)
    }

    /// VRAM a KEEL-only store needs per token of context (codes + scales), and for sinks + ring of exact rows
    fn keel_bytes(&self, vb: usize) -> (f64, f64) {
        let kvd = (self.nkv * self.hd) as f64;
        let nl = self.layers.iter().filter(|l| l.is_some()).count() as f64;
        (nl * (kvd * (4 + vb) as f64 / 8.0 + 2.0 * self.nkv as f64 * 2.0), nl * (RING + 4) as f64 * kvd * 4.0)
    }
}

impl KvDevice for GpuKv {
    fn put(&mut self, l: usize, p: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let kvd = self.nkv * self.hd;
        if p >= self.cap || self.layers[l].is_none() {
            return Ok(());
        }
        let ly = self.layers[l].as_ref().unwrap();
        if !ly.ex_run.1.is_empty() && ly.ex_run.0 + ly.ex_run.1.len() / kvd != p {
            self.flush(l)?;
        }
        let ly = self.layers[l].as_mut().unwrap();
        if ly.ex_run.1.is_empty() {
            ly.ex_run.0 = p;
        }
        ly.ex_run.1.extend(k.iter().map(|&x| f32_to_f16(x)));
        ly.ex_run.2.extend(v.iter().map(|&x| f32_to_f16(x)));
        Ok(())
    }

    fn put_rows16(&mut self, l: usize, p0: usize, kvd: usize, k: &[u16], v: &[u16]) -> Result<()> {
        ensure!(kvd == self.nkv * self.hd && k.len() == v.len(), "put_rows16: row size");
        if self.layers[l].is_none() || p0 >= self.cap {
            return Ok(());
        }
        self.flush(l)?;
        let n = (k.len() / kvd).min(self.cap - p0);
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let ly = self.layers[l].as_mut().unwrap();
        up(ly.kx + (p0 * kvd * 2) as u64, &k[..n * kvd])?;
        up(ly.vx + (p0 * kvd * 2) as u64, &v[..n * kvd])?;
        if p0 <= ly.ex_hi {
            ly.ex_hi = ly.ex_hi.max(p0 + n);
        }
        Ok(())
    }

    fn put_coded(&mut self, l: usize, p: usize, lk: usize, lv: usize, post: bool, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32]) -> Result<()> {
        let (nkv, hd) = (self.nkv, self.hd);
        if p >= self.cap || self.layers[l].is_none() {
            return Ok(());
        }
        ensure!(lk <= 16 && lv <= 16, "KEEL levels above 16 have no packed layout");
        let vb = if lv <= 4 { 2 } else { 4 };
        {
            let ly = self.layers[l].as_ref().unwrap();
            let staged = ly.co_run.3.len() / nkv;
            if staged > 0 && (ly.co_run.0 + staged != p || ly.vb != vb || ly.lev != (lk, lv) || ly.post != post) {
                self.flush(l)?;
            }
        }
        let ly = self.layers[l].as_mut().unwrap();
        if ly.vb != vb || ly.lev != (lk, lv) || ly.post != post {
            // other packing or key coding: the codes on the device are stale
            ly.vb = vb;
            ly.lev = (lk, lv);
            ly.post = post;
            ly.co_hi = 0;
        }
        if ly.co_run.3.is_empty() {
            ly.co_run.0 = p;
        }
        for pair in kc[..nkv * hd].chunks(2) {
            ly.co_run.1.push((pair[0] & 15) | ((pair[1] & 15) << 4));
        }
        let pb = 8 / vb;
        for grp in vc[..nkv * hd].chunks(pb) {
            let mut b = 0u8;
            for (i, &c) in grp.iter().enumerate() {
                b |= (c & ((1 << vb) - 1) as u8) << (i * vb);
            }
            ly.co_run.2.push(b);
        }
        ly.co_run.3.extend(ks.iter().map(|&x| f32_to_f16(x)));
        ly.co_run.4.extend(vs.iter().map(|&x| f32_to_f16(x)));
        Ok(())
    }

    fn set_fold(&mut self, on: bool) {
        self.fold = on;
    }

    fn set_mu(&mut self, l: usize, mk: &[f32], mv: &[f32]) -> Result<()> {
        let Some(ly) = self.layers[l].as_mut() else { return Ok(()) };
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        up(ly.muk, mk)?;
        up(ly.muv, mv)?;
        let n = ly.mk.len();
        ly.mk.copy_from_slice(&mk[..n]);
        ly.mu = true;
        Ok(())
    }

    fn truncate(&mut self, p: usize) {
        let kvd = self.nkv * self.hd;
        let nkv = self.nkv;
        for ly in self.layers.iter_mut().flatten() {
            // staged rows at or past p are dropped (they will be written again)
            if !ly.ex_run.1.is_empty() {
                let keep = p.saturating_sub(ly.ex_run.0).min(ly.ex_run.1.len() / kvd);
                ly.ex_run.1.truncate(keep * kvd);
                ly.ex_run.2.truncate(keep * kvd);
            }
            if !ly.co_run.3.is_empty() {
                let keep = p.saturating_sub(ly.co_run.0).min(ly.co_run.3.len() / nkv);
                let vrow = nkv * self.hd * ly.vb / 8;
                ly.co_run.1.truncate(keep * nkv * self.hd / 2);
                ly.co_run.2.truncate(keep * vrow);
                ly.co_run.3.truncate(keep * nkv);
                ly.co_run.4.truncate(keep * nkv);
            }
            ly.ex_hi = ly.ex_hi.min(p);
            ly.co_hi = ly.co_hi.min(p);
            if ly.co_hi <= ly.co_lo {
                ly.co_hi = 0;
            }
        }
    }

    fn reset(&mut self) {
        for ly in self.layers.iter_mut().flatten() {
            ly.ex_hi = 0;
            ly.co_hi = 0;
            ly.mu = false;
            ly.ex_run = (0, Vec::new(), Vec::new());
            ly.co_run = (0, Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
    }

    fn attn(&mut self, l: usize, q: &[f32], p0: usize, n: usize, keel: Option<KeelView>, sinks: Option<&[f32]>, scale: f32, out: &mut [f32]) -> Result<bool> {
        if self.layers.get(l).map_or(true, |x| x.is_none()) || p0 + n > self.cap {
            return Ok(false);
        }
        let t0 = Instant::now();
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        self.flush(l)?;
        let (nkv, hd, nh) = (self.nkv, self.hd, self.nh);
        let g = nh / nkv;
        let coded = keel.filter(|k| k.done > k.sinks);
        {
            let ly = self.layers[l].as_mut().unwrap();
            if ly.ex_hi < p0 + n {
                return Ok(false);
            }
            if let Some(kv) = coded {
                let vb = if kv.lv <= 4 { 2 } else { 4 };
                if !ly.mu || ly.co_hi == 0 || ly.co_lo > kv.sinks || ly.co_hi < kv.done || ly.lev != (kv.lk, kv.lv) || ly.vb != vb || ly.post != kv.post {
                    return Ok(false);
                }
                if kv.post && (!self.mma || g != 8) {
                    // the post-RoPE kernel runs on tensor cores with the 8 query heads of a group as N
                    return Ok(false);
                }
            }
            if let Some(s) = sinks {
                if !ly.sk_set {
                    up(ly.sk, &s[..nh])?;
                    ly.sk_set = true;
                }
            }
        }
        if let Some(kv) = coded {
            self.set_levels(kv.lk, kv.lv)?;
        }
        let qd = nh * hd;
        let qb = grow(&mut self.qb, n * qd * 4)?;
        let ob = grow(&mut self.ob, n * qd * 4)?;
        up(qb, &q[..n * qd])?;
        // post-RoPE keys: the per-head query operands, before the layer borrow below
        let hqd = match coded {
            Some(kv) if kv.post => self.post_query(l, &q[..n * qd], scale)?,
            _ => 0,
        };
        let ly = self.layers[l].as_ref().unwrap();
        let hs = sinks.is_some() as i32;
        let mode;
        if n > 1 && coded.is_none() {
            let qt = 128 / g;
            launch_k(&self.k, "kv_prefill64", (n.div_ceil(qt) * nkv) as u32, 128, args![ly.kx, ly.vx, qb, ob, ly.sk, hs, nkv as i32, g as i32, p0 as i32, n as i32, scale])?;
            mode = 2;
            self.keys[2] += (n * (p0 + n)) as u64;
        } else {
            // decode kernels, one token at a time (a prompt over KEEL-coded rows too: a question after compression)
            let mut md = 0;
            for t in 0..n {
            let p = p0 + t;
            let (qbt, obt, hqt) = (qb + (t * qd * 4) as u64, ob + (t * qd * 4) as u64, if hqd != 0 { hqd + (t * qd * 4) as u64 } else { 0 });
            let (nc, ns, lo, ne) = match coded {
                Some(kv) => (kv.done - kv.sinks, kv.sinks, kv.done, kv.sinks + p + 1 - kv.done),
                None => (0, 0, 0, p + 1),
            };
            let post = coded.map_or(false, |k| k.post);
            let (sc, nsc) = if nc > 0 { self.split(nc) } else { (0, 0) };
            // post-RoPE: KEEL-B (a block = the 8 KV heads of one split, 16-key tiles), else kv_keelp (4 warps x 16-key tiles)
            let keelb = post && nkv == 8 && !self.keelp_old;
            let (sc, nsc) = if keelb && nc > 0 {
                let nb = if self.keelb_blocks > 0 { self.keelb_blocks } else { 2 * self.sms };
                let s2 = nc.div_ceil(nb).div_ceil(16).max(1) * 16;
                (s2, nc.div_ceil(s2))
            } else if post && nc > 0 {
                let s2 = sc.div_ceil(64) * 64;
                (s2, nc.div_ceil(s2))
            } else {
                (sc, nsc)
            };
            let (se, nse) = self.split_t(ne, self.f16_bpsm);
            let np = nsc + nse;
            if np * nh > self.parts.3 {
                for b in [self.parts.0, self.parts.1, self.parts.2] {
                    if b != 0 {
                        unsafe { cu::free_sync(b) }.map_err(|e| anyhow!("{e:?}"))?;
                    }
                }
                let want = (np * nh).next_power_of_two().max(1024);
                let a = |bytes: usize| unsafe { cu::malloc_sync(bytes) }.map_err(|e| anyhow!("VRAM for KV partials: {e:?}"));
                self.parts = (a(want * hd * 4)?, a(want * 4)?, a(want * 4)?, want);
            }
            let (pa, pm, pl) = (self.parts.0, self.parts.1, self.parts.2);
            for _ in 0..self.kernel_repeat.max(1) {
            if nc > 0 && ly.post && keelb {
                let name = if ly.vb == 2 { "kv_keelb64_v2" } else { "kv_keelb64_v4" };
                launch_k(&self.k, name, nsc as u32, 256, args![ly.kc, ly.vc, ly.ks, ly.vs, self.lam, self.cos, self.sin, self.step, hqt, pa, pm, pl, nkv as i32, nc as i32, kv_lo(coded), sc as i32, 0i32])?;
            } else if nc > 0 && ly.post {
                let name = if ly.vb == 2 { "kv_keelp64_v2" } else { "kv_keelp64_v4" };
                launch_k(&self.k, name, (nsc * nkv) as u32, 128, args![ly.kc, ly.vc, ly.ks, ly.vs, self.lam, self.cos, self.sin, self.step, hqt, pa, pm, pl, nkv as i32, nc as i32, kv_lo(coded), sc as i32, 0i32])?;
            } else if nc > 0 {
                let name = if ly.vb == 2 { "kv_keel64_v2" } else { "kv_keel64_v4" };
                launch_k(&self.k, name, (nsc * nkv) as u32, 128, args![ly.kc, ly.vc, ly.ks, ly.vs, ly.kx, ly.vx, self.lam, ly.muk, self.cos, self.sin, qbt, pa, pm, pl, nkv as i32, g as i32, nc as i32, 0i32, kv_lo(coded), sc as i32, 0i32, scale])?;
            }
            launch_k(&self.k, "kv_f16_64", (nse * nkv) as u32, 128, args![ly.kc, ly.vc, ly.ks, ly.vs, ly.kx, ly.vx, self.lam, ly.muk, self.cos, self.sin, qbt, pa, pm, pl, nkv as i32, g as i32, ne as i32, ns as i32, lo as i32, se as i32, nsc as i32, scale])?;
            launch_k(&self.k, "kv_reduce64", nh as u32, hd as u32, args![pa, pm, pl, nsc as i32, nse as i32, ly.muv, ly.sk, hs, obt, nkv as i32, g as i32, self.fold as i32])?;
            }
            md = if nc > 0 { 1 } else { 0 };
            self.keys[md] += (nc + ne) as u64;
            }
            mode = md;
        }
        unsafe { cu::memcpy_dtoh_sync(&mut out[..n * qd], ob) }.map_err(|e| anyhow!("{e:?}"))?;
        self.calls[mode] += 1;
        self.ms[mode] += t0.elapsed().as_secs_f64() * 1e3;
        Ok(true)
    }

    fn describe(&self) -> String {
        let nl = self.layers.iter().filter(|l| l.is_some()).count();
        let (per_tok, ring) = self.keel_bytes(2);
        let (per_tok4, _) = self.keel_bytes(4);
        let f16_tok = nl as f64 * (self.nkv * self.hd) as f64 * 4.0;
        let avg = |i: usize| if self.calls[i] > 0 { self.ms[i] / self.calls[i] as f64 } else { 0.0 };
        format!(
            "kv device {}: {nl} layers x {} positions, {:.0} MB VRAM | per token of context: f16 {:.1} KB, KEEL {:.1} KB (V 2-bit) / {:.1} KB (V 4-bit) + {:.1} MB exact sinks+ring | decode f16 {} calls {:.3} ms, KEEL {} calls {:.3} ms, prompts {} calls {:.1} ms (per layer call)",
            self.gpu.name,
            self.cap,
            self.mem.bytes as f64 / 1e6,
            f16_tok / 1e3,
            per_tok / 1e3,
            per_tok4 / 1e3,
            ring / 1e6,
            self.calls[0],
            avg(0),
            self.calls[1],
            avg(1),
            self.calls[2],
            avg(2)
        )
    }
}

fn kv_lo(k: Option<KeelView>) -> i32 {
    k.map_or(0, |k| k.sinks as i32)
}

impl Drop for GpuKv {
    fn drop(&mut self) {
        for b in [self.qb.0, self.ob.0, self.hqb.0, self.parts.0, self.parts.1, self.parts.2] {
            if b != 0 {
                unsafe {
                    let _ = cu::free_sync(b);
                }
            }
        }
    }
}

/// `serve --kv-dev`: mirror the engine's full-attention KV in VRAM (call before the expert tiers take the VRAM).
pub fn attach_kv_dev(e: &mut cube_engine::Engine) -> Result<String> {
    let m = e.meta().clone();
    let layers = e.full_layers();
    let (cos, sin, half) = e.rope_tables();
    let d = GpuKv::open(m.layers, &layers, m.kv_heads, m.head_dim, m.heads, e.opt.ctx, cos, sin, half)?;
    let s = d.describe();
    e.attach_kv_device(Box::new(d));
    Ok(s)
}
