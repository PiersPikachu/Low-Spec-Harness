//! Layer-major rebuild: the prefill of a whole gpt-oss prompt on the GPU, one layer at a time (`cube rebuild`).
//!
//! The token-major engine pushes each batch of tokens through all 24 layers, so every batch touches nearly every expert
//! and the experts are read again and again. Here the whole prompt stays in VRAM (residual stream fp32, the full-attention
//! layers' K/V fp16) and each layer runs once over all of it, so each expert crosses PCIe once per rebuild:
//!
//! * IO thread: layer l+1's dense stream and its 32 experts read from the vault into pinned RAM (parallel reads), then
//!   copied to VRAM on a copy stream while layer l computes (two slots each; events order every reuse).
//! * Compute stream: dense matrices decoded to fp16 (q|k|v stacked, o) and the router to fp32; RMSNorm -> fp16; QKV by
//!   tensor-core GEMM in token chunks; RoPE into fp16 Q and the layer's K/V; flash attention (causal, sliding window on
//!   the sliding layers, learned sinks); o-proj accumulated into the residual; router + top-4 per token; tokens grouped
//!   by expert (stable: increasing token); per expert (ascending id, the CPU engine's summation order): MXFP4 -> fp16,
//!   gate/up GEMM with the clamped SwiGLU in its epilogue, down GEMM scattered into the residual with the routing weight.
//!
//! Numerics: weights are exact in fp16 (bf16 values and MXFP4 values times their block scale; anything fp16 cannot hold
//! exactly is counted and reported), activations are rounded to fp16 at each product's input, accumulation is fp32.
//! The CPU engine keeps activations in fp32, so logits agree to ~1e-2, not 1e-5. KV rows are written back to the engine
//! (and its KV device) at the end, so decoding continues from the rebuilt cache.

use super::*;
use cube_engine::Engine;
use cudarc::driver::sys::{CUevent, CUevent_flags, CUevent_wait_flags, CUstream};
use std::sync::mpsc;

/// QKV rows per GEMM (bounds the fp32 QKV scratch)
const TC: usize = 4096;
/// decode table slot per dense matrix in the dense staging buffer
const TABS: usize = 16384;

#[derive(Clone, Copy)]
struct Ev(CUevent);
unsafe impl Send for Ev {}
unsafe impl Sync for Ev {}
#[derive(Clone, Copy)]
struct St(CUstream);
unsafe impl Send for St {}
#[derive(Clone, Copy)]
struct HostPtr(*mut u8, usize);
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}
impl HostPtr {
    fn ptr(&self) -> *mut u8 {
        self.0
    }
    fn len(&self) -> usize {
        self.1
    }
}

/// one layer's weights on the device, as the IO thread hands them over
struct Ready {
    l: usize,
    /// q, k, v, o, router
    dm: Vec<DMat>,
    /// per expert: gate_up blob, its f32 bias, down blob, its f32 bias
    ex: Vec<[u64; 4]>,
    read_ms: f64,
    bytes: u64,
}

/// How to run a rebuild.
#[derive(Clone, Copy, Debug)]
pub struct RebuildOpts {
    /// events around every launch (kernel time per kind, GPU idle)
    pub prof: bool,
    /// parallel vault readers
    pub io_threads: usize,
    /// activations, Q and the attention weights split into fp16 hi + lo for every tensor-core product: ~fp32 accuracy
    /// at about twice the tensor work
    pub precise: bool,
    /// keep every token's expert choices (RebuildReport::routes)
    pub routes: bool,
}
impl Default for RebuildOpts {
    fn default() -> Self {
        RebuildOpts { prof: true, io_threads: 4, precise: false, routes: false }
    }
}

/// Times and counters of one rebuild.
#[derive(Default, Clone, Debug)]
pub struct RebuildReport {
    pub tokens: usize,
    /// embedding on the CPU (threads) and its upload
    pub ms_embed: f64,
    /// buffers (VRAM + pinned) allocated and the tables uploaded
    pub ms_setup: f64,
    /// the layer-major GPU pass: first launch to last kernel done
    pub ms_pass: f64,
    /// K/V rows back to the engine's cache (and its KV device)
    pub ms_writeback: f64,
    /// final norm + lm_head of the last token (CPU engine path)
    pub ms_logits: f64,
    /// embed + pass + writeback + logits (setup excluded: buffers sized once per length)
    pub ms_total: f64,
    /// compute thread waiting for the IO thread to hand over a layer
    pub ms_io_wait: f64,
    /// IO thread read time (sum) and bytes
    pub ms_read: f64,
    pub bytes_read: u64,
    /// kernel time (events around every launch) and the span it lies in
    pub ms_busy: f64,
    pub ms_span: f64,
    pub by_kind: Vec<(&'static str, f64, usize)>,
    pub per_layer_ms: Vec<f64>,
    /// device memory: this rebuild's allocations, and the device's peak use during the pass (all processes)
    pub vram_alloc: u64,
    pub vram_peak_used: u64,
    pub vram_total: u64,
    pub pinned: u64,
    /// weights fp16 could not hold exactly (should be 0)
    pub fp16_inexact: i64,
    pub expert_rows: usize,
    pub precise: bool,
    /// per layer: top-k expert ids of every token, in selection order (when asked for)
    pub routes: Vec<Vec<i32>>,
    /// per layer: how many tokens chose each expert (what the expert caches are warmed from afterwards)
    pub counts: Vec<Vec<u32>>,
}

impl RebuildReport {
    pub fn text(&self) -> String {
        let mut s = String::new();
        let idle = if self.ms_span > 0.0 { 100.0 * (1.0 - self.ms_busy / self.ms_span) } else { 0.0 };
        s += &format!(
            "REBUILD{} T={} total {:.2} s = embed {:.2} + GPU pass {:.2} + writeback {:.2} + logits {:.2} (setup {:.2} s not counted)\n",
            if self.precise { " (precise: fp16 hi+lo)" } else { "" },
            self.tokens,
            self.ms_total / 1e3,
            self.ms_embed / 1e3,
            self.ms_pass / 1e3,
            self.ms_writeback / 1e3,
            self.ms_logits / 1e3,
            self.ms_setup / 1e3
        );
        s += &format!(
            "  GPU: kernels {:.2} s busy of a {:.2} s span -> idle {:.1}% | compute waited for IO {:.2} s | IO read {:.2} GB in {:.2} s ({:.2} GB/s per reader-time)\n",
            self.ms_busy / 1e3,
            self.ms_span / 1e3,
            idle,
            self.ms_io_wait / 1e3,
            self.bytes_read as f64 / 1e9,
            self.ms_read / 1e3,
            self.bytes_read as f64 / 1e6 / self.ms_read.max(1e-9)
        );
        s += &format!(
            "  outside the kernel span: {:.2} s (first layer's read before the first kernel, final sync)\n",
            (self.ms_pass - self.ms_span).max(0.0) / 1e3
        );
        s += &format!(
            "  VRAM: rebuild buffers {:.2} GB, device peak in use {:.2} of {:.2} GB (all processes) | pinned RAM {:.2} GB | fp16-inexact weights {}\n",
            self.vram_alloc as f64 / 1e9,
            self.vram_peak_used as f64 / 1e9,
            self.vram_total as f64 / 1e9,
            self.pinned as f64 / 1e9,
            self.fp16_inexact
        );
        if !self.by_kind.is_empty() {
            s += "  kernels:";
            for (k, ms, n) in &self.by_kind {
                s += &format!(" {k} {:.0} ms ({n})", ms);
            }
            s += "\n";
        }
        if !self.per_layer_ms.is_empty() {
            s += "  per layer (ms):";
            for x in &self.per_layer_ms {
                s += &format!(" {:.0}", x);
            }
            s += "\n";
        }
        s
    }
}

struct Pinned(Vec<(*mut c_void, usize)>);
impl Pinned {
    fn alloc(&mut self, n: usize) -> Result<HostPtr> {
        let p = unsafe { cu::malloc_host(n.max(16), 0) }.map_err(|e| anyhow!("pinned RAM ({:.0} MB): {e:?}", n as f64 / 1e6))?;
        self.0.push((p, n));
        Ok(HostPtr(p as *mut u8, n))
    }
    fn bytes(&self) -> u64 {
        self.0.iter().map(|x| x.1 as u64).sum()
    }
}
impl Drop for Pinned {
    fn drop(&mut self) {
        for (p, _) in self.0.drain(..) {
            unsafe {
                let _ = cu::free_host(p);
            }
        }
    }
}

struct Events(Vec<CUevent>);
impl Events {
    fn make(&mut self, timing: bool) -> Result<Ev> {
        let f = if timing { CUevent_flags::CU_EVENT_DEFAULT } else { CUevent_flags::CU_EVENT_DISABLE_TIMING };
        let e = cu::event::create(f).map_err(|e| anyhow!("{e:?}"))?;
        self.0.push(e);
        Ok(Ev(e))
    }
}
impl Drop for Events {
    fn drop(&mut self) {
        for e in self.0.drain(..) {
            unsafe {
                let _ = cu::event::destroy(e);
            }
        }
    }
}
struct Streams(Vec<CUstream>);
impl Drop for Streams {
    fn drop(&mut self) {
        for s in self.0.drain(..) {
            unsafe {
                let _ = cu::stream::synchronize(s);
                let _ = cu::stream::destroy(s);
            }
        }
    }
}

pub(crate) fn ce<T>(r: std::result::Result<T, cudarc::driver::DriverError>) -> Result<T> {
    r.map_err(|e| anyhow!("{e:?}"))
}

/// Launch on `stream` with a 2-D grid.
pub(crate) fn launch_s(k: &Kernels, stream: CUstream, name: &str, grid: (u32, u32), block: u32, a: Vec<Box<dyn std::any::Any>>) -> Result<()> {
    let f = *k.f.get(name).with_context(|| format!("kernel {name}"))?;
    let mut a = a;
    let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(a.len());
    for x in a.iter_mut() {
        let p: *mut c_void = if let Some(v) = x.downcast_mut::<u64>() {
            v as *mut u64 as *mut c_void
        } else if let Some(v) = x.downcast_mut::<i32>() {
            v as *mut i32 as *mut c_void
        } else if let Some(v) = x.downcast_mut::<f32>() {
            v as *mut f32 as *mut c_void
        } else {
            bail!("kernel {name}: unsupported argument type");
        };
        ptrs.push(p);
    }
    unsafe { cu::launch_kernel(f, (grid.0.max(1), grid.1.max(1), 1), (block, 1, 1), 0, stream, &mut ptrs) }.map_err(|e| anyhow!("kernel {name}: {e:?}"))
}

/// Read `buf.len()` bytes at `off` with `threads` readers (8 MB pieces).
fn read_par(v: &Vault, off: u64, buf: &mut [u8], threads: usize) -> Result<()> {
    const PIECE: usize = 8 << 20;
    let n = buf.len().div_ceil(PIECE);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let base = HostPtr(buf.as_mut_ptr(), buf.len());
    let errs: std::sync::Mutex<Vec<anyhow::Error>> = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, 16).min(n.max(1)) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let a = i * PIECE;
                let len = PIECE.min(base.len() - a);
                // pieces are disjoint
                let piece = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(a), len) };
                if let Err(e) = v.read_at(off + a as u64, piece) {
                    errs.lock().unwrap().push(e);
                    break;
                }
            });
        }
    });
    match errs.into_inner().unwrap().pop() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Layer l's expert streams: (first stream, their byte layout in the layer slot, whether contiguous in the file).
fn expert_layout(v: &Vault, l: usize) -> Result<(usize, Vec<(u64, u64)>, bool)> {
    let m = v.meta();
    let mo = m.moe.as_ref().context("not a MoE vault")?;
    let s0 = mo.expert_stream0 + mo.slot(l).context("dense layer in a gpt-oss vault")? * mo.experts;
    let mut pos = 0u64;
    let mut out = Vec::with_capacity(mo.experts);
    let mut contiguous = true;
    for e in 0..mo.experts {
        let st = v.stream(s0 + e);
        if e > 0 {
            let pv = v.stream(s0 + e - 1);
            contiguous &= pv.off + pv.padded == st.off;
        }
        out.push((pos, st.padded));
        pos += st.padded.div_ceil(256) * 256;
    }
    Ok((s0, out, contiguous))
}

/// Rebuild the KV cache of `toks` (the engine must be at position 0): see the module doc. `prof`: events around every
/// launch (kernel time per kind, GPU idle). `io_threads`: parallel readers.
pub fn rebuild(e: &mut Engine, toks: &[u32], o: &RebuildOpts) -> Result<RebuildReport> {
    let (prof, io_threads, precise) = (o.prof, o.io_threads, o.precise);
    let m = e.m.clone();
    ensure!(m.arch == Arch::Gptoss, "rebuild: gpt-oss vaults only (this one: {:?})", m.arch);
    let g = m.gptoss.clone().context("gpt-oss metadata")?;
    ensure!(!g.bf16_experts, "rebuild: MXFP4 / NVFP4 experts only (this vault stores bf16 experts)");
    let mo = m.moe.clone().context("gpt-oss without experts")?;
    // NVFP4 experts: the GEMMs read the NVF4 blobs in place (hgemm_nv: the per-tensor scale goes on the sums), MXFP4 is
    // expanded to fp16 first (mx_dequant + hgemm)
    let nvx = {
        let b = e.vault.read_stream(mo.expert_stream0)?;
        let sb = stream::sub_blobs(&b)?;
        ensure!(sb.len() == 4, "rebuild: not a gpt-oss expert stream");
        gptoss_expert_kind(sb[0], sb[2])?
    };
    let (hid, hd, nh, nkv, nl) = (m.hidden, m.head_dim, m.heads, m.kv_heads, m.layers);
    let (qd, kvd, inter, ne, kk) = (nh * hd, nkv * hd, mo.inter, mo.experts, mo.top_k);
    let qkvd = qd + 2 * kvd;
    let t = toks.len();
    ensure!(t > 0, "rebuild: no tokens");
    ensure!(e.pos == 0, "rebuild: the engine must be empty (position {})", e.pos);
    ensure!(t <= e.opt.ctx, "rebuild: {t} tokens > context {}", e.opt.ctx);
    ensure!(hd == 64 && nh == 8 * nkv, "rebuild kernels: head dim 64, 8 query heads per KV head (this model: {hd}, {})", nh / nkv);
    ensure!(hid % 32 == 0 && inter % 32 == 0 && qd % 32 == 0 && hid <= 4096 && ne <= 128 && kk <= 8, "rebuild kernels: unsupported shapes");
    ensure!(m.layer_resident.q_norm.is_none() && m.layer_resident.k_norm.is_none(), "rebuild: q/k norms not supported");
    ensure!(matches!(m.codec, Codec::Huff4 | Codec::Rans4), "rebuild: huffman4 / rans4 dense matrices only");
    let gpu_ = gpu().context("no CUDA device")?;
    ensure!(gpu_.cc.0 >= 8 && PTX_BUILT.trim().is_empty(), "rebuild needs an sm_80+ GPU with the kernels compiled by NVRTC for it ({} is sm_{}{})", gpu_.name, gpu_.cc.0, gpu_.cc.1);
    ce(gpu_.ctx.bind_to_thread())?;
    let k = kernels(&gpu_)?;
    let (cos, sin, half) = e.rope_tables();
    ensure!(half == 32 && cos.len() >= t * 32, "rebuild: RoPE tables");
    let mut rep = RebuildReport { tokens: t, precise, ..Default::default() };
    // expert rows per gate/up pass in precise mode (its fp32 gate/up scratch)
    let ch = 4096usize.min(t);
    let eps = m.rms_eps as f32;
    let (lim, al) = (g.swiglu_limit as f32, g.swiglu_alpha as f32);
    let sliding: Vec<bool> = (0..nl).map(|l| e.is_sliding_layer(l)).collect();
    let keep: Vec<usize> = (0..nl).map(|l| if sliding[l] { e.kv_capacity(l).min(t) } else { t }).collect();

    // ---------------------------------------------------------------- setup: buffers, streams, events
    let t_setup = Instant::now();
    let (vfree0, vtotal) = vram().unwrap_or((0, 0));
    rep.vram_total = vtotal as u64;
    let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
    let mut pin = Pinned(Vec::new());
    let mut evs = Events(Vec::new());
    let s = ce(cu::stream::create(cu::stream::StreamKind::NonBlocking))?;
    let c = ce(cu::stream::create(cu::stream::StreamKind::NonBlocking))?;
    let _streams = Streams(vec![s, c]);
    let h = mem.alloc(t * hid * 4)?;
    let xn = mem.alloc(t * hid * 2)?;
    let q16 = mem.alloc(t * qd * 2)?;
    let att = mem.alloc(t * qd * 2)?;
    // precise mode: the fp16 remainders, and fp32 gate/up for one chunk of expert rows
    let (xnl, q16l, attl, gu32, actl) = if precise {
        (mem.alloc(t * hid * 2)?, mem.alloc(t * qd * 2)?, mem.alloc(t * qd * 2)?, mem.alloc(ch * 2 * inter * 4)?, mem.alloc(ch * inter * 2)?)
    } else {
        (0, 0, 0, 0, 0)
    };
    let y32 = mem.alloc(TC.min(t) * qkvd * 4)?;
    let mut kvf = vec![(0u64, 0u64); nl];
    for l in 0..nl {
        if !sliding[l] {
            kvf[l] = (mem.alloc(t * kvd * 2)?, mem.alloc(t * kvd * 2)?);
        }
    }
    let kvs = if sliding.iter().any(|&x| x) { (mem.alloc(t * kvd * 2)?, mem.alloc(t * kvd * 2)?) } else { (0, 0) };
    let mut kept = vec![(0u64, 0u64); nl];
    for l in 0..nl {
        if sliding[l] {
            kept[l] = (mem.alloc(keep[l] * kvd * 2)?, mem.alloc(keep[l] * kvd * 2)?);
        }
    }
    let wqkv = mem.alloc(qkvd * hid * 2)?;
    let wo = mem.alloc(hid * qd * 2)?;
    let wr = mem.alloc(ne * hid * 4)?;
    let wgu = mem.alloc(2 * inter * hid * 2)?;
    let wdn = mem.alloc(hid * inter * 2)?;
    let act = mem.alloc(if precise { ch } else { t } * inter * 2)?;
    let ids = mem.alloc(t * kk * 4)?;
    let wts = mem.alloc(t * kk * 4)?;
    let rows = mem.alloc(t * kk * 4)?;
    let rw = mem.alloc(t * kk * 4)?;
    let cnt = mem.alloc(ne * 4)?;
    let bad = mem.alloc(4)?;
    let cosd = mem.upload(&cos[..t * 32])?;
    let sind = mem.upload(&sin[..t * 32])?;
    // per-layer small vectors: the whole resident block (norms, biases, sinks) and q|k|v biases stacked for the GEMM
    let res = mem.upload(e.vault.resident())?;
    let lr = m.layer_resident.clone();
    let rlen = lr.len;
    let rptr = |l: usize, o: Option<usize>| o.map_or(0u64, |o| res + ((l * rlen + o) * 4) as u64);
    let mut bqkv_h = vec![0f32; nl * qkvd];
    for l in 0..nl {
        let rl = e.vault.layer_resident(l);
        for (o, len, at) in [(lr.bq, qd, 0), (lr.bk, kvd, qd), (lr.bv, kvd, qd + kvd)] {
            if let Some(o) = o {
                bqkv_h[l * qkvd + at..l * qkvd + at + len].copy_from_slice(&rl[o..o + len]);
            }
        }
    }
    let bqkv = mem.upload(&bqkv_h)?;
    // weight slots: dense stream + its decode tables, a layer's experts; two of each
    let dense_cap = (0..nl).map(|l| e.vault.stream(l).padded as usize).max().unwrap_or(0).div_ceil(256) * 256 + 5 * TABS;
    let xl: Vec<(usize, Vec<(u64, u64)>, bool)> = (0..nl).map(|l| expert_layout(&e.vault, l)).collect::<Result<_>>()?;
    let ex_cap = xl.iter().map(|x| x.1.last().map_or(0, |&(p, n)| p + n) as usize).max().unwrap_or(0);
    let dd = [mem.alloc(dense_cap)?, mem.alloc(dense_cap)?];
    let xd = [mem.alloc(ex_cap)?, mem.alloc(ex_cap)?];
    let dh = [pin.alloc(dense_cap)?, pin.alloc(dense_cap)?];
    let xh = [pin.alloc(ex_cap)?, pin.alloc(ex_cap)?];
    let cnt_h = pin.alloc(ne * 4)?;
    let mut ed = Vec::with_capacity(nl);
    let mut ex = Vec::with_capacity(nl);
    let mut df = Vec::with_capacity(nl);
    let mut xf = Vec::with_capacity(nl);
    for _ in 0..nl {
        ed.push(evs.make(false)?);
        ex.push(evs.make(false)?);
        df.push(evs.make(false)?);
        xf.push(evs.make(false)?);
    }
    let cnt_ev = evs.make(false)?;
    // profiling: events around every launch
    let mut pev: Vec<Ev> = Vec::new();
    if prof {
        for _ in 0..(nl * 2 * ((4 + if precise { 4 * t.div_ceil(ch) } else { 0 }) * ne + 16 + 4 * t.div_ceil(TC)) + 16) {
            pev.push(evs.make(true)?);
        }
    }
    rep.vram_alloc = mem.bytes;
    rep.pinned = pin.bytes();
    rep.ms_setup = t_setup.elapsed().as_secs_f64() * 1e3;

    // ---------------------------------------------------------------- embedding (CPU threads) -> h
    let t0 = Instant::now();
    {
        let mut hh = vec![0f32; t * hid];
        e.embed_rows(toks, &mut hh, e.opt.threads.max(4))?;
        // on the pass's own (non-blocking) stream: a pageable copy may return before its DMA lands
        ce(unsafe { cu::memcpy_htod_async(h, &hh, s) })?;
        ce(unsafe { cu::stream::synchronize(s) })?;
    }
    rep.ms_embed = t0.elapsed().as_secs_f64() * 1e3;

    // ---------------------------------------------------------------- the pass
    let names: [&'static str; 12] = ["unpack", "norm", "qkv_gemm", "rope", "attention", "o_proj", "router", "group", "dequant", "gate_up", "down", "kv_copy"];
    let mut marks: Vec<(usize, Ev, Ev)> = Vec::new();
    let mut pi = 0usize;
    ensure!(lr.router_bias.is_some(), "gpt-oss vault without router bias");
    // the IO thread's own handle on the vault (opened now: not inside the timed pass)
    let v2 = Vault::open(&e.vault.dir)?;
    let codec = m.codec;
    let (tx, rx) = mpsc::channel::<Result<Ready>>();
    let (ftx, frx) = mpsc::channel::<usize>();
    let t_pass = Instant::now();
    let mut min_free = vfree0;
    let ctxa = gpu_.ctx.clone();
    let cs = St(c);
    let pass: Result<()> = std::thread::scope(|scope| -> Result<()> {
        // ---- IO thread
        let xl = &xl;
        let (ed, ex, df, xf) = (&ed, &ex, &df, &xf);
        let io = scope.spawn(move || {
            let r = (|| -> Result<()> {
                ce(ctxa.bind_to_thread())?;
                let v = v2;
                let cs = cs;
                for l in 0..nl {
                    let slot = l % 2;
                    if l >= 2 {
                        // pinned slot free: its copies (layer l-2) are done
                        ce(unsafe { cu::event::synchronize(ed[l - 2].0) })?;
                        ce(unsafe { cu::event::synchronize(ex[l - 2].0) })?;
                    }
                    let tr = Instant::now();
                    let ds = *v.stream(l);
                    let dbuf = unsafe { std::slice::from_raw_parts_mut(dh[slot].0, dh[slot].1) };
                    read_par(&v, ds.off, &mut dbuf[..ds.padded as usize], io_threads)?;
                    let (s0, lay, contiguous) = &xl[l];
                    let xbuf = unsafe { std::slice::from_raw_parts_mut(xh[slot].0, xh[slot].1) };
                    if *contiguous && lay.iter().all(|&(p, _)| p % 256 == 0) && lay.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0) {
                        let end = lay.last().map_or(0, |&(p, n)| p + n) as usize;
                        read_par(&v, v.stream(*s0).off, &mut xbuf[..end], io_threads)?;
                    } else {
                        for (i, &(p, n)) in lay.iter().enumerate() {
                            read_par(&v, v.stream(s0 + i).off, &mut xbuf[p as usize..(p + n) as usize], io_threads)?;
                        }
                    }
                    let read_ms = tr.elapsed().as_secs_f64() * 1e3;
                    let bytes = ds.padded + lay.iter().map(|x| x.1).sum::<u64>();
                    // dense matrices: device layout, decode tables after the stream
                    let subs = stream::sub_blobs(&dbuf[..ds.padded as usize])?;
                    ensure!(subs.len() >= 5, "layer {l}: {} matrices, gpt-oss has q, k, v, o, router", subs.len());
                    let tab0 = (ds.padded as usize).div_ceil(256) * 256;
                    let mut dm = Vec::with_capacity(5);
                    let mut tabs: Vec<(usize, Vec<u8>)> = Vec::new();
                    for i in 0..5 {
                        let o = stream::sub_offset(&dbuf[..ds.padded as usize], i);
                        let (mut d, tab) = mat_layout(subs[i], dd[slot] + o, codec)?;
                        d.tab = dd[slot] + (tab0 + i * TABS) as u64;
                        tabs.push((tab0 + i * TABS, tab));
                        dm.push(d);
                    }
                    for (o, tb) in tabs {
                        dbuf[o..o + tb.len()].copy_from_slice(&tb);
                    }
                    let mut exs = Vec::with_capacity(lay.len());
                    for &(p, n) in lay.iter() {
                        let blob = &xbuf[p as usize..(p + n) as usize];
                        let sb = stream::sub_blobs(blob)?;
                        ensure!(sb.len() == 4 && gptoss_expert_kind(sb[0], sb[2])? == nvx, "layer {l}: not a gpt-oss expert stream of this vault's kind");
                        ensure!(sb[1].starts_with(b"F32 ") && sb[3].starts_with(b"F32 "), "layer {l}: expert without F32 biases");
                        let so = |i: usize| xd[slot] + p + stream::sub_offset(blob, i);
                        exs.push([so(0), so(1) + 8, so(2), so(3) + 8]);
                    }
                    // copies: wait until layer l-2 is done with the device slot
                    if l >= 2 {
                        let fl = frx.recv().map_err(|_| anyhow!("compute stopped"))?;
                        ensure!(fl == l - 2, "slot order");
                        ce(unsafe { cu::stream::wait_event(cs.0, df[l - 2].0, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
                    }
                    ce(unsafe { cu::memcpy_htod_async(dd[slot], &dbuf[..tab0 + 5 * TABS], cs.0) })?;
                    ce(unsafe { cu::event::record(ed[l].0, cs.0) })?;
                    if l >= 2 {
                        ce(unsafe { cu::stream::wait_event(cs.0, xf[l - 2].0, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
                    }
                    let end = lay.last().map_or(0, |&(p, n)| p + n) as usize;
                    ce(unsafe { cu::memcpy_htod_async(xd[slot], &xbuf[..end], cs.0) })?;
                    ce(unsafe { cu::event::record(ex[l].0, cs.0) })?;
                    if tx.send(Ok(Ready { l, dm, ex: exs, read_ms, bytes })).is_err() {
                        break;
                    }
                }
                Ok(())
            })();
            if let Err(err) = r {
                let _ = tx.send(Err(err));
            }
        });

        // ---- compute
        let r = (|| -> Result<()> {
            let mut l_ms = Instant::now();
            let mut lmark = if prof { Some(pev[0]) } else { None };
            if let Some(ev) = lmark {
                ce(unsafe { cu::event::record(ev.0, s) })?;
                pi = 1;
            }
            let run = |kind: usize, name: &str, grid: (u32, u32), block: u32, a: Vec<Box<dyn std::any::Any>>, marks: &mut Vec<(usize, Ev, Ev)>, pi: &mut usize| -> Result<()> {
                if prof && *pi + 2 <= pev.len() {
                    let (a0, b0) = (pev[*pi], pev[*pi + 1]);
                    *pi += 2;
                    ce(unsafe { cu::event::record(a0.0, s) })?;
                    launch_s(&k, s, name, grid, block, a)?;
                    ce(unsafe { cu::event::record(b0.0, s) })?;
                    marks.push((kind, a0, b0));
                    Ok(())
                } else {
                    launch_s(&k, s, name, grid, block, a)
                }
            };
            let gemm = |m_: usize, n_: usize| ((m_ as u32).div_ceil(128), (n_ as u32).div_ceil(128));
            for l in 0..nl {
                let tw = Instant::now();
                let rd = rx.recv().map_err(|_| anyhow!("IO thread stopped"))??;
                rep.ms_io_wait += tw.elapsed().as_secs_f64() * 1e3;
                ensure!(rd.l == l, "layer order");
                rep.ms_read += rd.read_ms;
                rep.bytes_read += rd.bytes;
                ensure!(rd.dm[0].rows as usize == qd && rd.dm[1].rows as usize == kvd && rd.dm[2].rows as usize == kvd && rd.dm[3].rows as usize == hid && rd.dm[4].rows as usize == ne, "layer {l}: matrix shapes");
                ce(unsafe { cu::stream::wait_event(s, ed[l].0, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
                // dense matrices -> fp16 (q | k | v stacked, o), router -> fp32
                let outs: [(u64, i32); 5] = [(wqkv, 0), (wqkv + (qd * hid * 2) as u64, 0), (wqkv + ((qd + kvd) * hid * 2) as u64, 0), (wo, 0), (wr, 1)];
                for (i, d) in rd.dm.iter().enumerate() {
                    let (dst, f32o) = outs[i];
                    let (name, grid, block, a) = unpack_launch(d, dst, f32o, bad);
                    run(0, name, grid, block, a, &mut marks, &mut pi)?;
                }
                ce(unsafe { cu::event::record(df[l].0, s) })?;
                // attention block
                let (kb, vb) = if sliding[l] { kvs } else { kvf[l] };
                run(1, "rms_h", (t as u32, 1), 256, args![h, rptr(l, Some(lr.ln_in)), xn, xnl, hid as i32, eps], &mut marks, &mut pi)?;
                let mut c0 = 0;
                while c0 < t {
                    let n = TC.min(t - c0);
                    run(2, "hgemm", gemm(n, qkvd), 256, args![xn + (c0 * hid * 2) as u64, hid as i32, 0u64, wqkv, hid as i32, n as i32, qkvd as i32, hid as i32, y32, qkvd as i32, bqkv + (l * qkvd * 4) as u64, 0i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                    if precise {
                        run(2, "hgemm", gemm(n, qkvd), 256, args![xnl + (c0 * hid * 2) as u64, hid as i32, 0u64, wqkv, hid as i32, n as i32, qkvd as i32, hid as i32, y32, qkvd as i32, 0u64, 1i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                    }
                    run(3, "qkv_rope", (((n * (nh + 2 * nkv) * 32) as u32).div_ceil(256), 1), 256, args![y32, cosd, sind, q16, q16l, kb, vb, n as i32, c0 as i32, 0i32, nh as i32, nkv as i32], &mut marks, &mut pi)?;
                    c0 += n;
                }
                let window = if sliding[l] { g.sliding_window as i32 } else { 0 };
                let sl2 = (1.0 / (hd as f64).sqrt() * std::f64::consts::LOG2_E) as f32;
                let fa = if precise { "fa_prefill_x" } else { "fa_prefill" };
                run(4, fa, ((t.div_ceil(16) * nkv) as u32, 1), 256, args![q16, q16l, kb, vb, att, attl, rptr(l, lr.sinks), 0i32, t as i32, nh as i32, nkv as i32, window, sl2], &mut marks, &mut pi)?;
                run(5, "hgemm", gemm(t, hid), 256, args![att, qd as i32, 0u64, wo, qd as i32, t as i32, hid as i32, qd as i32, h, hid as i32, rptr(l, lr.bo), 1i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                if precise {
                    run(5, "hgemm", gemm(t, hid), 256, args![attl, qd as i32, 0u64, wo, qd as i32, t as i32, hid as i32, qd as i32, h, hid as i32, 0u64, 1i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                }
                if sliding[l] {
                    let kp = keep[l];
                    ce(unsafe { cu::memcpy_dtod_async(kept[l].0, kb + ((t - kp) * kvd * 2) as u64, kp * kvd * 2, s) })?;
                    ce(unsafe { cu::memcpy_dtod_async(kept[l].1, vb + ((t - kp) * kvd * 2) as u64, kp * kvd * 2, s) })?;
                }
                // routing
                run(1, "rms_h", (t as u32, 1), 256, args![h, rptr(l, Some(lr.ln_post)), xn, xnl, hid as i32, eps], &mut marks, &mut pi)?;
                run(6, "router_topk", (t as u32, 1), 256, args![h, rptr(l, Some(lr.ln_post)), wr, rptr(l, lr.router_bias), ids, wts, hid as i32, ne as i32, kk as i32, eps], &mut marks, &mut pi)?;
                ce(unsafe { cu::memset_d8_async(cnt, 0, ne * 4, s) })?;
                run(7, "moe_count", (((t * kk) as u32).div_ceil(256), 1), 256, args![ids, (t * kk) as i32, cnt], &mut marks, &mut pi)?;
                run(7, "moe_place", (ne as u32, 1), 1024, args![ids, wts, (t * kk) as i32, kk as i32, cnt, rows, rw], &mut marks, &mut pi)?;
                let cnt_host = unsafe { std::slice::from_raw_parts_mut(cnt_h.0 as *mut i32, ne) };
                ce(unsafe { cu::memcpy_dtoh_async(cnt_host, cnt, s) })?;
                ce(unsafe { cu::event::record(cnt_ev.0, s) })?;
                ce(unsafe { cu::event::synchronize(cnt_ev.0) })?;
                if let Ok((f, _)) = cu::mem_get_info() {
                    min_free = min_free.min(f);
                }
                let counts: Vec<usize> = cnt_host.iter().map(|&x| x.max(0) as usize).collect();
                ensure!(counts.iter().sum::<usize>() == t * kk, "layer {l}: routing counts");
                rep.expert_rows += t * kk;
                rep.counts.push(counts.iter().map(|&c| c as u32).collect());
                if o.routes {
                    let mut v = vec![0i32; t * kk];
                    ce(unsafe { cu::memcpy_dtoh_sync(&mut v[..], ids) })?;
                    rep.routes.push(v);
                }
                // experts, ascending id
                ce(unsafe { cu::stream::wait_event(s, ex[l].0, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
                let mut off = 0usize;
                for (ei, &n) in counts.iter().enumerate() {
                    if n == 0 {
                        continue;
                    }
                    let [gu, bgu, dn, bd] = rd.ex[ei];
                    let rows_e = rows + (off * 4) as u64;
                    let rw_e = rw + (off * 4) as u64;
                    // the B operand: the fp16 expansion (MXFP4) or the NVF4 blob itself (hgemm_nv)
                    let (gk, wg, wd) = if nvx { ("hgemm_nv", gu, dn) } else { ("hgemm", wgu, wdn) };
                    if !nvx {
                        run(8, "mx_dequant", (((2 * inter * hid / 8) as u32).div_ceil(256), 1), 256, args![gu, (2 * inter) as i32, hid as i32, wgu, bad], &mut marks, &mut pi)?;
                        run(8, "mx_dequant", (((hid * inter / 8) as u32).div_ceil(256), 1), 256, args![dn, hid as i32, inter as i32, wdn, bad], &mut marks, &mut pi)?;
                    }
                    if !precise {
                        run(9, gk, gemm(n, 2 * inter), 256, args![xn, hid as i32, rows_e, wg, hid as i32, n as i32, (2 * inter) as i32, hid as i32, 0u64, 0i32, bgu, 2i32, 0u64, 0u64, act, inter as i32, lim, al], &mut marks, &mut pi)?;
                        run(10, gk, gemm(n, hid), 256, args![act, inter as i32, 0u64, wd, inter as i32, n as i32, hid as i32, inter as i32, h, hid as i32, bd, 3i32, rows_e, rw_e, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                    } else {
                        // hi + lo passes into fp32 gate/up, SwiGLU split again, down hi + lo into the residual; `ch` rows at a time
                        let mut r0 = 0usize;
                        while r0 < n {
                            let nc = ch.min(n - r0);
                            let (rc, wc) = (rows_e + (r0 * 4) as u64, rw_e + (r0 * 4) as u64);
                            run(9, gk, gemm(nc, 2 * inter), 256, args![xn, hid as i32, rc, wg, hid as i32, nc as i32, (2 * inter) as i32, hid as i32, gu32, (2 * inter) as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                            run(9, gk, gemm(nc, 2 * inter), 256, args![xnl, hid as i32, rc, wg, hid as i32, nc as i32, (2 * inter) as i32, hid as i32, gu32, (2 * inter) as i32, 0u64, 1i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                            run(9, "act_split", (((nc * inter) as u32).div_ceil(256), 1), 256, args![gu32, bgu, act, actl, nc as i32, inter as i32, lim, al], &mut marks, &mut pi)?;
                            run(10, gk, gemm(nc, hid), 256, args![act, inter as i32, 0u64, wd, inter as i32, nc as i32, hid as i32, inter as i32, h, hid as i32, bd, 3i32, rc, wc, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                            run(10, gk, gemm(nc, hid), 256, args![actl, inter as i32, 0u64, wd, inter as i32, nc as i32, hid as i32, inter as i32, h, hid as i32, 0u64, 3i32, rc, wc, 0u64, 0i32, 0f32, 0f32], &mut marks, &mut pi)?;
                            r0 += nc;
                        }
                    }
                    off += n;
                }
                ce(unsafe { cu::event::record(xf[l].0, s) })?;
                let _ = ftx.send(l);
                if prof && pi < pev.len() {
                    let ev = pev[pi];
                    pi += 1;
                    ce(unsafe { cu::event::record(ev.0, s) })?;
                    if let Some(prev) = lmark {
                        marks.push((usize::MAX, prev, ev));
                    }
                    lmark = Some(ev);
                } else {
                    rep.per_layer_ms.push(l_ms.elapsed().as_secs_f64() * 1e3);
                    l_ms = Instant::now();
                }
            }
            ce(unsafe { cu::stream::synchronize(s) })?;
            Ok(())
        })();
        drop(ftx);
        drop(rx);
        let _ = io.join();
        r
    });
    pass?;
    rep.ms_pass = t_pass.elapsed().as_secs_f64() * 1e3;
    rep.vram_peak_used = (vtotal - min_free) as u64;
    {
        let mut b = [0i32; 1];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut b, bad) })?;
        rep.fp16_inexact = b[0] as i64;
    }
    if prof {
        let mut busy = 0f64;
        let mut by: Vec<(f64, usize)> = vec![(0.0, 0); names.len()];
        let mut first: Option<Ev> = None;
        let mut last: Option<Ev> = None;
        for &(kind, a, b) in &marks {
            let ms = ce(unsafe { cu::event::elapsed(a.0, b.0) })? as f64;
            if kind == usize::MAX {
                rep.per_layer_ms.push(ms);
                continue;
            }
            busy += ms;
            by[kind].0 += ms;
            by[kind].1 += 1;
            if first.is_none() {
                first = Some(a);
            }
            last = Some(b);
        }
        rep.ms_busy = busy;
        if let (Some(a), Some(b)) = (first, last) {
            rep.ms_span = ce(unsafe { cu::event::elapsed(a.0, b.0) })? as f64;
        }
        rep.by_kind = names.iter().zip(by).filter(|(_, x)| x.1 > 0).map(|(n, x)| (*n, x.0, x.1)).collect();
    }

    // ---------------------------------------------------------------- K/V back to the engine, logits
    let t_wb = Instant::now();
    {
        let mut kh: Vec<u16> = Vec::new();
        let mut vh: Vec<u16> = Vec::new();
        for l in 0..nl {
            let (kd, vd, n) = if sliding[l] { (kept[l].0, kept[l].1, keep[l]) } else { (kvf[l].0, kvf[l].1, t) };
            kh.resize(n * kvd, 0);
            vh.resize(n * kvd, 0);
            ce(unsafe { cu::memcpy_dtoh_sync(&mut kh[..], kd) })?;
            ce(unsafe { cu::memcpy_dtoh_sync(&mut vh[..], vd) })?;
            e.put_kv_rows(l, t - n, &kh, &vh)?;
        }
    }
    rep.ms_writeback = t_wb.elapsed().as_secs_f64() * 1e3;
    let t_lg = Instant::now();
    let mut last = vec![0f32; hid];
    ce(unsafe { cu::memcpy_dtoh_sync(&mut last[..], h + ((t - 1) * hid * 4) as u64) })?;
    drop(mem);
    drop(pin);
    e.finish_rebuild(t, &last)?;
    rep.ms_logits = t_lg.elapsed().as_secs_f64() * 1e3;
    rep.ms_total = rep.ms_embed + rep.ms_pass + rep.ms_writeback + rep.ms_logits;
    Ok(rep)
}

/// Kernel checks on the vault's own weights (layer `l`, `n` random token vectors): the fp16 decode + tensor-core GEMM
/// against the fp32 engine kernels already verified against the CPU (`mvb_huff16` / `mvb_rans16` for a dense matrix,
/// `mxf4` for expert 0's gate_up). Returns one line per matrix with the relative error.
pub fn rebuild_kernel_check(v: &Vault, l: usize, n: usize) -> Result<String> {
    let m = v.meta();
    ensure!(m.arch == Arch::Gptoss, "gpt-oss only");
    let g = gpu().context("no CUDA device")?;
    ce(g.ctx.bind_to_thread())?;
    let k = kernels(&g)?;
    let n = n.clamp(1, NBMAX);
    let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
    let dm = upload_stream(&mut mem, v, l, m.codec)?;
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    let bad = mem.alloc(4)?;
    let mut out = String::new();
    let stream = cu::stream::null();
    let rel = |a: &[f32], b: &[f32]| -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    };
    for (i, name) in [(0usize, "q"), (3, "o")] {
        let d = dm[i];
        let (rows, cols) = (d.rows as usize, d.cols as usize);
        let x: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
        // the GEMM sees fp16 inputs: give both paths the same rounded vectors
        let xr: Vec<f32> = x.iter().map(|&a| cube_engine::kernels::f16_to_f32(cube_engine::kernels::f32_to_f16(a))).collect();
        let xh: Vec<u16> = x.iter().map(|&a| cube_engine::kernels::f32_to_f16(a)).collect();
        let xd = mem.upload(&xr)?;
        let yd = mem.alloc(n * rows * 4)?;
        mvb_k(&k, &d, xd, yd, 0, false, n)?;
        let mut yref = vec![0f32; n * rows];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut yref[..], yd) })?;
        let w16 = mem.alloc(rows * cols * 2)?;
        let (un, ug, ub, ua) = unpack_launch(&d, w16, 0, bad);
        launch_s(&k, stream, un, ug, ub, ua)?;
        let xhd = mem.upload(&xh)?;
        let y2 = mem.alloc(n * rows * 4)?;
        launch_s(&k, stream, "hgemm", ((n as u32).div_ceil(128), (rows as u32).div_ceil(128)), 256, args![xhd, cols as i32, 0u64, w16, cols as i32, n as i32, rows as i32, cols as i32, y2, rows as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32])?;
        let mut y = vec![0f32; n * rows];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut y[..], y2) })?;
        out += &format!("kernel check layer {l} {name} ({rows}x{cols}): fp16 decode + hgemm vs mvb fp32, rel err {:.2e}\n", rel(&y, &yref));
    }
    // expert 0 gate_up: mxf4 (fp32) vs mx_dequant + hgemm (NVFP4: nvf_mv fp32 vs hgemm_nv)
    {
        let mo = m.moe.as_ref().context("experts")?;
        let si = mo.expert_stream0 + mo.slot(l).context("slot")? * mo.experts;
        let blob = v.read_stream(si)?;
        let base = mem.upload(&blob)?;
        let gu = base + stream::sub_offset(&blob, 0);
        let (rows, cols) = (2 * mo.inter, m.hidden);
        let x: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
        let xr: Vec<f32> = x.iter().map(|&a| cube_engine::kernels::f16_to_f32(cube_engine::kernels::f32_to_f16(a))).collect();
        let xh: Vec<u16> = x.iter().map(|&a| cube_engine::kernels::f32_to_f16(a)).collect();
        let xd = mem.upload(&xr)?;
        let yd = mem.alloc(n * rows * 4)?;
        let nvx = cube_vault::nvf4::is_nvf4(stream::sub_blobs(&blob)?[0]);
        launch_k(&k, if nvx { "nvf_mv" } else { "mxf4" }, (rows as u32).div_ceil(8), 256, args![gu, rows as i32, cols as i32, xd, yd, n as i32])?;
        let mut yref = vec![0f32; n * rows];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut yref[..], yd) })?;
        let w16 = mem.alloc(rows * cols * 2)?;
        let xhd = mem.upload(&xh)?;
        let y2 = mem.alloc(n * rows * 4)?;
        if nvx {
            launch_s(&k, stream, "hgemm_nv", ((n as u32).div_ceil(128), (rows as u32).div_ceil(128)), 256, args![xhd, cols as i32, 0u64, gu, cols as i32, n as i32, rows as i32, cols as i32, y2, rows as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32])?;
        } else {
            launch_s(&k, stream, "mx_dequant", (((rows * cols / 8) as u32).div_ceil(256), 1), 256, args![gu, rows as i32, cols as i32, w16, bad])?;
            launch_s(&k, stream, "hgemm", ((n as u32).div_ceil(128), (rows as u32).div_ceil(128)), 256, args![xhd, cols as i32, 0u64, w16, cols as i32, n as i32, rows as i32, cols as i32, y2, rows as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, 0f32, 0f32])?;
        }
        let mut y = vec![0f32; n * rows];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut y[..], y2) })?;
        let what = if nvx { "hgemm_nv vs nvf_mv fp32" } else { "mx_dequant + hgemm vs mxf4 fp32" };
        out += &format!("kernel check layer {l} expert 0 gate_up ({rows}x{cols}): {what}, rel err {:.2e}\n", rel(&y, &yref));
    }
    let mut b = [0i32; 1];
    ce(unsafe { cu::memcpy_dtoh_sync(&mut b, bad) })?;
    out += &format!("kernel check: fp16-inexact weights {}\n", b[0]);
    Ok(out)
}
