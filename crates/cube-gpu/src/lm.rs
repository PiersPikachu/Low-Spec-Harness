//! `GpuLm`: every gpt-oss forward (prefill, single-token decode, a ledger rebuild) on the rebuild's row-independent
//! kernels, with the KV cache kept on the GPU.
//!
//! Each kernel computes a row from that row alone (tensor-core GEMMs: a row's dot products do not involve other rows, and
//! every GEMM kernel - large tiles, the M <= 16 decode kernels, fp16 or MXFP4 weights - accumulates an element in the same
//! k16 order with the same epilogue; attention: a query row walks its own keys in fixed 64-key tiles, cut into fixed
//! 512-key segments merged in order, so a block of rows and a decode split into segments give the same bits; the router,
//! norms and RoPE work per row; an expert's output is added to the residual in ascending expert id). So a token's K/V and
//! hidden state come out bit-identical however the tokens are batched: decoding one token at a time and rebuilding the
//! whole ledger in one call are the same computation.
//!
//! Layout: K/V of every layer for every position (fp16, ctx rows; sliding layers keep all rows and attend over a window);
//! the dense matrices fp16-resident as far as the VRAM budget allows (the rest decoded per layer and call from their
//! compressed form); the routers fp32-resident; the output layer fp16-resident when it fits (else the CPU computes the
//! logits); experts in an LRU of VRAM slots (MXFP4 as stored, expanded inside the GEMMs), filled from an LRU in RAM,
//! filled from the vault. A call runs as one pass over all its rows: h / xn of every row stay resident, while attention and
//! each expert's rows go through in sub-chunks of `chunk` rows (the work buffers).
//!
//! Expert loads overlap compute: once layer l's routing is known, a loader thread fills the slots of the layers ahead
//! (pinned staging, copy stream) while the GPU runs layer l's experts and the next attention. Large passes load all
//! experts of the next two layers. Small passes (decode) load the experts that layer l+1's router picks from the residual
//! before layer l's experts (a prediction: it decides only what is loaded). Anything still missing when a layer needs it
//! is loaded then. Where an expert's bytes came from never changes its arithmetic.

use super::rebuild::{ce, launch_s};
use super::*;
use cube_engine::backend::LmDevice;
use cudarc::driver::sys::{CUevent, CUevent_flags, CUevent_wait_flags, CUstream};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc;

/// passes of at least this many rows prefetch every expert of the next two layers; smaller ones the predicted experts
const STREAM_MIN: usize = 64;
/// decode rows (<= this) take the split attention (fa_part + fa_merge_k) and the M <= 16 GEMM kernels
const SMALL: usize = 16;
/// keys per attention segment (kernels.cu FA_SEG tiles of 64)
const SEG: usize = 512;
/// profile stages per layer: dense unpack, attention, router (+ prediction), expert loading stall, experts
const NST: usize = 5;
/// parts of the host time inside the expert-load stall
const HB: usize = 8;
const HB_NAMES: [&str; HB] = [
    "routing readback",
    "waiting for prefetch hand-over",
    "hand-over bookkeeping",
    "miss reads",
    "miss copies and RAM-cache hits queued",
    "next prefetch planned",
    "RAM-slot reuse syncs",
    "other",
];
const STAGES: [&str; NST] = ["dense unpack", "attention", "router", "expert-load stall", "experts"];

#[derive(Clone, Copy)]
struct Raw(u64);
unsafe impl Send for Raw {}

/// where a prefetched expert's bytes come from: a slot of the pinned RAM cache (`filled`: already there, else read into
/// it first), or the job's half of the pinned staging buffer (no RAM cache slot free, or no RAM cache)
#[derive(Clone, Copy)]
enum Src {
    Host { ptr: u64, filled: bool },
    Stage,
}
/// one prefetch: experts of layer `l` into their (reserved) slots; copies on the copy stream, event `ev[half]` after them
struct Job {
    id: u64,
    l: usize,
    half: usize,
    /// (expert, slot, slot address, stream index, source)
    items: Vec<(usize, usize, u64, usize, Src)>,
}
/// Loader -> GpuLm. Every job sends one Item per expert as soon as that expert's copy is queued (so the GPU can take
/// the experts it needs without waiting for the rest of the job), then one End.
enum Msg {
    /// (job id, expert, slot, [gate_up, bias, down, bias], item index: its copy's event is evi[half][index], bytes read)
    Item { id: u64, e: usize, slot: usize, a: [u64; 4], i: usize, nread: u64, len: u64 },
    /// copy-stream time of an earlier job that read nothing from the drive (only copies): first copy queued -> last
    /// copy done, and the bytes it copied. Not tied to the job in flight.
    Span { ms: f64, bytes: u64 },
    /// the job is over: its staging half and held RAM slots may be reused (after ev[half]); err: some item failed
    End { id: u64, err: Option<String>, read_ms: f64 },
}

/// Stream `si` into `dst` (pinned, 4096-aligned, >= its padded size): unbuffered when `direct`, else through the OS.
fn read_into(v: &Vault, direct: Option<&cube_vault::Direct>, si: usize, dst: &mut [u8]) -> Result<usize> {
    let n = v.stream(si).padded as usize;
    ensure!(dst.len() >= n, "expert larger than a slot");
    if let Some(d) = direct {
        if d.read_stream_into(v, si, dst)? {
            return Ok(n);
        }
    }
    v.read_at(v.stream(si).off, &mut dst[..n])?;
    Ok(n)
}

/// [gate_up, bias, down, bias] device addresses of an expert stream `b` copied to `addr`
fn expert_addrs(b: &[u8], addr: u64, l: usize) -> Result<[u64; 4]> {
    let sb = stream::sub_blobs(b)?;
    ensure!(sb.len() == 4 && sb[1].starts_with(b"F32 ") && sb[3].starts_with(b"F32 "), "layer {l}: not a gpt-oss expert stream");
    gptoss_expert_kind(sb[0], sb[2]).with_context(|| format!("layer {l}"))?;
    Ok([addr + stream::sub_offset(b, 0), addr + stream::sub_offset(b, 1) + 8, addr + stream::sub_offset(b, 2), addr + stream::sub_offset(b, 3) + 8])
}

/// The loader thread: each expert of a job is read (unless already in its pinned RAM cache slot) straight into pinned
/// memory - its RAM cache slot, else the job's half of the staging buffer - and copied from there into its VRAM slot on
/// the copy stream (pinned: truly asynchronous); the half's event is recorded after the last copy. Reader threads issue
/// each copy as soon as their expert is in, so copies overlap the remaining reads.
#[allow(clippy::too_many_arguments)]
fn loader(ctx: Arc<CudaContext>, v: Vault, direct: Option<cube_vault::Direct>, c: Raw, ev: [Raw; 2], evt: [[Raw; 2]; 2], evi: [Vec<Raw>; 2], stage: [Raw; 2], slot_bytes: usize, ne: usize, threads: usize, rx: mpsc::Receiver<Job>, tx: mpsc::Sender<Msg>) {
    let _ = ctx.bind_to_thread();
    // per half: the bytes of its last job, if that job read nothing (its copy span is then pure copy time)
    let mut last: [Option<u64>; 2] = [None, None];
    while let Ok(job) = rx.recv() {
        let mut read_ms = 0.0;
        let r = (|| -> Result<()> {
            ensure!(job.items.len() <= ne + 8, "prefetch larger than its staging");
            // the half's previous copies must be done before its staging is overwritten
            ce(unsafe { cu::event::synchronize(ev[job.half].0 as CUevent) })?;
            if let Some(bytes) = last[job.half].take() {
                let ms = ce(unsafe { cu::event::elapsed(evt[job.half][0].0 as CUevent, evt[job.half][1].0 as CUevent) })? as f64;
                let _ = tx.send(Msg::Span { ms, bytes });
            }
            ce(unsafe { cu::event::record(evt[job.half][0].0 as CUevent, c.0 as CUstream) })?;
            let bytes_total = std::sync::atomic::AtomicU64::new(0);
            let base = stage[job.half].0;
            let n = job.items.len();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let errs: std::sync::Mutex<Vec<anyhow::Error>> = std::sync::Mutex::new(Vec::new());
            let any_read = std::sync::atomic::AtomicBool::new(false);
            let (ctx_r, v_r, job_r, dir_r, evi_r) = (&ctx, &v, &job, &direct, &evi[job.half]);
            let tr = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..threads.clamp(1, 16).min(n) {
                    let txi = tx.clone();
                    let (next, errs, any_read, bytes_total) = (&next, &errs, &any_read, &bytes_total);
                    sc.spawn(move || {
                        let bound = ctx_r.bind_to_thread().map_err(|e| anyhow!("{e:?}"));
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            let r = (|| -> Result<([u64; 4], u64, u64)> {
                                if let Err(e) = &bound {
                                    bail!("loader thread: {e}");
                                }
                                let (_, _, addr, si, src) = job_r.items[i];
                                let (ptr, filled) = match src {
                                    Src::Host { ptr, filled } => (ptr, filled),
                                    Src::Stage => (base + (i * slot_bytes) as u64, false),
                                };
                                let full = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, slot_bytes) };
                                let nread = if filled { 0 } else { read_into(v_r, dir_r.as_ref(), si, full)? };
                                let len = v_r.stream(si).padded as usize;
                                let b = &full[..len];
                                let a = expert_addrs(b, addr, job_r.l)?;
                                ce(unsafe { cu::memcpy_htod_async(addr, b, c.0 as CUstream) })?;
                                // this expert's own event: the compute stream waits for exactly the copies it needs
                                ce(unsafe { cu::event::record(evi_r[i].0 as CUevent, c.0 as CUstream) })?;
                                Ok((a, nread as u64, len as u64))
                            })();
                            match r {
                                Ok((a, nread, len)) => {
                                    if nread > 0 {
                                        any_read.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    bytes_total.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                                    let (e, slot, ..) = job_r.items[i];
                                    let _ = txi.send(Msg::Item { id: job_r.id, e, slot, a, i, nread, len });
                                }
                                Err(e) => errs.lock().unwrap().push(e),
                            }
                        }
                    });
                }
            });
            if any_read.load(std::sync::atomic::Ordering::Relaxed) {
                read_ms = tr.elapsed().as_secs_f64() * 1e3;
            }
            // record even on error: copies already issued must finish before the half (or a RAM slot) is reused
            ce(unsafe { cu::event::record(evt[job.half][1].0 as CUevent, c.0 as CUstream) })?;
            ce(unsafe { cu::event::record(ev[job.half].0 as CUevent, c.0 as CUstream) })?;
            if !any_read.load(std::sync::atomic::Ordering::Relaxed) {
                last[job.half] = Some(bytes_total.load(std::sync::atomic::Ordering::Relaxed));
            }
            if let Some(e) = errs.into_inner().unwrap().into_iter().next() {
                return Err(e);
            }
            Ok(())
        })();
        let err = r.err().map(|e| format!("{e:#}"));
        if tx.send(Msg::End { id: job.id, err, read_ms }).is_err() {
            break;
        }
    }
}

/// A prefetch job in flight: what it reserved, and which of its experts have been handed over so far.
struct Pend {
    id: u64,
    l: usize,
    half: usize,
    /// its experts, in job order (with their reserved VRAM slots)
    es: Vec<usize>,
    slots: Vec<usize>,
    /// RAM cache slots it holds: (slot, already filled)
    held: Vec<(usize, bool)>,
    got: Vec<usize>,
}

/// one slot of the pinned RAM expert cache
#[derive(Clone, Default)]
struct HMeta {
    key: Option<(usize, usize)>,
    used: u64,
    /// held by a pending prefetch job
    busy: bool,
    /// the last job that copied from it (its half's event must have passed before the slot is rewritten)
    half: Option<usize>,
    /// the compute-stream epoch it was last copied from on that stream (rewrite: that stream must have synced since)
    s_used: Option<u64>,
}

pub struct GpuLm {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    s: CUstream,
    mem: Mem,
    // shapes
    nl: usize,
    hid: usize,
    nh: usize,
    nkv: usize,
    qd: usize,
    kvd: usize,
    qkvd: usize,
    inter: usize,
    ne: usize,
    kk: usize,
    ctx: usize,
    /// rows per sub-chunk (attention, expert rows)
    sub: usize,
    eps: f32,
    lim: f32,
    al: f32,
    window: i32,
    sliding: Vec<bool>,
    // per layer, resident
    kv: Vec<(u64, u64)>,
    /// fp16 [q|k|v] and o of a layer when resident (else 0: decoded per call from `dense`)
    dq: Vec<(u64, u64)>,
    dense: Vec<Vec<DMat>>,
    /// fp32 routers, all layers
    wr_all: u64,
    res: u64,
    rlen: usize,
    lr: cube_vault::meta::LayerResident,
    bqkv: u64,
    cosd: u64,
    sind: u64,
    // the output layer (fp16 [vocab][hid]) when resident, its input / output staging
    head: u64,
    vocab: usize,
    hx: u64,
    hy: u64,
    // work: every row of a call
    h: u64,
    xn: u64,
    ids: u64,
    wts: u64,
    rows: u64,
    rw: u64,
    // work: one sub-chunk
    q16: u64,
    att: u64,
    y32: u64,
    act: u64,
    cnt: u64,
    bad: u64,
    /// per-call decode buffers for non-resident dense layers (0 when every layer is resident)
    wqkv: u64,
    wo: u64,
    // decode attention partials (segments x 16 rows x heads)
    pm: u64,
    pl: u64,
    po: u64,
    nseg_max: usize,
    // next layer's router picks for a small pass: the decode prediction
    pids: u64,
    pwts: u64,
    // experts
    vault: Vault,
    xs0: Vec<usize>,
    slots: Vec<u64>,
    slot_bytes: usize,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    map: HashMap<(usize, usize), (usize, [u64; 4])>,
    clock: u64,
    /// the pinned RAM expert cache: chunks (pointer), slot pointers, slot state, (layer, expert) -> slot
    harena: Vec<*mut c_void>,
    /// mapped pinned host memory for the routing counts (ne) + predicted experts (STREAM_MIN * kk): host pointer and
    /// its device address
    rb_h: *mut c_void,
    rb_d: u64,
    /// (free, total) VRAM the driver reported once everything was allocated (information only); the VRAM budget when
    /// the slots fill it (no slot cap)
    vfree: (usize, usize),
    slots_auto: Option<usize>,
    /// per VRAM slot: holds a prefetched expert not yet used (for the "prefetched ... used" count)
    pf_fresh: Vec<bool>,
    hslots: Vec<u64>,
    hmeta: Vec<HMeta>,
    hmap: HashMap<(usize, usize), usize>,
    /// bumped at every synchronization of the compute stream (see HMeta::s_used)
    s_epoch: u64,
    io_threads: usize,
    /// NVMe-direct: unbuffered reads into pinned memory, no RAM expert cache (sync loads go through `dscratch`)
    direct: Option<cube_vault::Direct>,
    dscratch: *mut c_void,
    // diagnostics: rows at or below `small` take the decode kernels (CUBE_LM_SMALL); trace the first `trace` small calls
    // (CUBE_LM_TRACE); the last large pass's final attention sub-chunk (q0, rows) for `selfcheck`
    small: usize,
    /// NVFP4 experts (hgemm_nv / hgemv_nv), else MXFP4 (hgemm_mx / hgemv_mx)
    nv: bool,
    trace: usize,
    traced: usize,
    tracing: bool,
    last_chunk: (usize, usize),
    // prefetch
    c: CUstream,
    ev: [CUevent; 2],
    /// one event per item of a job (per half); and, per VRAM slot, the event of a prefetch copy nobody has waited for yet
    evi: [Vec<CUevent>; 2],
    slot_ev: Vec<Option<(usize, usize)>>,
    /// host time inside the expert-load stall (sync return -> the expert kernels queued), by pass kind; bytes copied on the
    /// compute stream (misses)
    pf_host: [f64; 2],
    st_scopy: u64,
    /// pass kind of the call in progress; bytes sent to VRAM per kind [prefetch, miss]; copy spans of drive-free
    /// prefetch jobs per kind (ms, bytes)
    cur_kind: usize,
    st_up: [[u64; 2]; 2],
    st_span: [(f64, u64); 2],
    /// timing events (job start, job end) per staging half
    evt: [[CUevent; 2]; 2],
    /// decode prediction: per layer, the predicted experts' best router rank (parallel to pred); hits by rank; how many
    /// ranks are prefetched (CUBE_PRED_RANKS, default 1)
    pred_rank: Vec<Vec<usize>>,
    st_rank: [(u64, u64); 8],
    pred_cap: usize,
    stage: [*mut c_void; 2],
    job_tx: Option<mpsc::Sender<Job>>,
    done_rx: mpsc::Receiver<Msg>,
    loader: Option<std::thread::JoinHandle<()>>,
    /// jobs sent, oldest first (the front one may be partly handed over)
    pending: VecDeque<Pend>,
    /// host time of the expert-load stall by part, per pass kind (see HB); time spent in RAM-slot reuse syncs
    hb: [[f64; HB]; 2],
    hb_sync: f64,
    reserved: HashSet<usize>,
    next_job: u64,
    /// experts the last pass used, per layer (the prediction for layer 0 of the next decode step)
    last_need: Vec<Vec<usize>>,
    /// experts predicted for each layer by the layer before it (small passes)
    pred: Vec<Vec<usize>>,
    /// the last layer may prefetch layer 0 (decode-sized passes)
    wrap_ok: bool,
    // profile: timing events (NST + 1 per layer), stage ms by pass kind (0 small, 1 large), passes and rows
    pev: Vec<CUevent>,
    pf_ms: [[f64; NST]; 2],
    pf_pass: [u64; 2],
    pf_rows: [u64; 2],
    // stats since the last `stats`
    st_calls: u64,
    st_tokens: u64,
    st_ms: f64,
    st_load_ms: f64,
    st_vram_hits: u64,
    st_ram_hits: u64,
    st_reads: u64,
    st_read_bytes: u64,
    /// wall time spent reading the drive: prefetch jobs (loader, off the critical path) and misses (critical path)
    st_read_ms_pf: f64,
    st_read_ms_cp: f64,
    st_pref: u64,
    st_pref_used: u64,
    st_wait_ms: f64,
    st_pred_need: u64,
    st_pred_hit: u64,
    st_head: u64,
}
unsafe impl Send for GpuLm {}

impl Drop for GpuLm {
    fn drop(&mut self) {
        self.job_tx = None;
        if let Some(h) = self.loader.take() {
            let _ = h.join();
        }
        unsafe {
            let _ = cu::stream::synchronize(self.s);
            let _ = cu::stream::synchronize(self.c);
            let _ = cu::stream::destroy(self.s);
            let _ = cu::stream::destroy(self.c);
            for e in self.ev {
                let _ = cu::event::destroy(e);
            }
            for e in self.evt.iter().flatten() {
                let _ = cu::event::destroy(*e);
            }
            for &e in &self.pev {
                let _ = cu::event::destroy(e);
            }
            for hv in &self.evi {
                for &e in hv {
                    let _ = cu::event::destroy(e);
                }
            }
            for p in self.stage {
                let _ = cu::free_host(p);
            }
            if !self.dscratch.is_null() {
                let _ = cu::free_host(self.dscratch);
            }
            for &p in &self.harena {
                let _ = cu::free_host(p);
            }
            if !self.rb_h.is_null() {
                let _ = cu::free_host(self.rb_h);
            }
        }
    }
}

/// Upload a vault stream into `mem` and lay out its matrices.
fn stream_mats(mem: &mut Mem, v: &Vault, si: usize, codec: Codec) -> Result<Vec<DMat>> {
    upload_stream(mem, v, si, codec)
}

/// Decode matrix `d` (huffman4 / rans4) into `dst` (fp16, or fp32 when `f32o`) on stream `s`.
fn unpack_on(k: &Kernels, s: CUstream, d: &DMat, dst: u64, f32o: i32, bad: u64) -> Result<()> {
    let (name, grid, block, a) = unpack_launch(d, dst, f32o, bad);
    launch_s(k, s, name, grid, block, a)
}

impl GpuLm {
    /// For `e`'s model at context `ctx`: `slots_mb` of VRAM for experts at most, `host_mb` of RAM for them, `chunk` rows
    /// per sub-chunk, `vram_mb` the budget for everything (dense fp16 residency, the output layer and expert slots beyond
    /// the minimum are fitted into it, in that order).
    /// `slots_mb` 0: no cap of its own - the expert slots fill what is left of `vram_mb` (the engine's whole VRAM
    /// budget). The driver's free-VRAM figure is not used: on Windows it reads 0 well before the engine slows down.
    pub fn open(e: &cube_engine::Engine, slots_mb: usize, host_mb: usize, io_threads: usize, chunk: usize, vram_mb: usize, direct: bool) -> Result<GpuLm> {
        let m = e.m.clone();
        ensure!(m.arch == Arch::Gptoss, "the device forward runs gpt-oss only");
        let g = m.gptoss.clone().context("gpt-oss metadata")?;
        ensure!(!g.bf16_experts, "MXFP4 / NVFP4 experts only");
        let mo = m.moe.clone().context("experts")?;
        let (hid, hd, nh, nkv, nl) = (m.hidden, m.head_dim, m.heads, m.kv_heads, m.layers);
        let (qd, kvd, inter, ne, kk) = (nh * hd, nkv * hd, mo.inter, mo.experts, mo.top_k);
        ensure!(hd == 64 && nh == 8 * nkv && hid % 32 == 0 && inter % 32 == 0 && hid <= 4096 && ne <= 128 && kk <= 8, "unsupported shapes");
        ensure!(m.layer_resident.q_norm.is_none() && m.layer_resident.router_bias.is_some(), "unsupported layer layout");
        ensure!(matches!(m.codec, Codec::Huff4 | Codec::Rans4), "huffman4 / rans4 dense matrices only");
        // experts as released: MXFP4 / MXF2 or NVFP4 (one kind per vault)
        let nv = {
            let b = e.vault.read_stream(mo.expert_stream0)?;
            let sb = stream::sub_blobs(&b)?;
            ensure!(sb.len() == 4, "not a gpt-oss expert stream");
            gptoss_expert_kind(sb[0], sb[2])?
        };
        let gpu_ = gpu().context("no CUDA device")?;
        ensure!(gpu_.cc.0 >= 8 && PTX_BUILT.trim().is_empty(), "needs an sm_80+ GPU with NVRTC-compiled kernels");
        ce(gpu_.ctx.bind_to_thread())?;
        let k = kernels(&gpu_)?;
        let ctx = e.opt.ctx;
        let budget = vram_mb as u64 * 1_000_000;
        let (cos, sin, half) = e.rope_tables();
        ensure!(half == 32 && cos.len() >= ctx * 32, "RoPE tables");
        let s = ce(cu::stream::create(cu::stream::StreamKind::NonBlocking))?;
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let mut kv = Vec::with_capacity(nl);
        for _ in 0..nl {
            kv.push((mem.alloc(ctx * kvd * 2)?, mem.alloc(ctx * kvd * 2)?));
        }
        let res = mem.upload(e.vault.resident())?;
        let lr = m.layer_resident.clone();
        let qkvd = qkvd_of(qd, kvd);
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
        let cosd = mem.upload(&cos[..ctx * 32])?;
        let sind = mem.upload(&sin[..ctx * 32])?;
        let sub = chunk.clamp(16, ctx.max(16));
        // every row of a call
        let h = mem.alloc(ctx * hid * 4)?;
        let xn = mem.alloc(ctx * hid * 2)?;
        let ids = mem.alloc(ctx * kk * 4)?;
        let wts = mem.alloc(ctx * kk * 4)?;
        let rows = mem.alloc(ctx * kk * 4)?;
        let rw = mem.alloc(ctx * kk * 4)?;
        // one sub-chunk
        let q16 = mem.alloc(sub * qd * 2)?;
        let att = mem.alloc(sub * qd * 2)?;
        let y32 = mem.alloc(sub * qkvd * 4)?;
        let act = mem.alloc(sub * inter * 2)?;
        let cnt = mem.alloc(ne * 4)?;
        let bad = mem.alloc(4)?;
        let nseg_max = ctx.div_ceil(SEG) + 1;
        let pm = mem.alloc(nseg_max * SMALL * nh * 4)?;
        let pl = mem.alloc(nseg_max * SMALL * nh * 4 * 4)?;
        let po = mem.alloc(nseg_max * SMALL * nh * 64 * 4)?;
        let pids = mem.alloc(STREAM_MIN * kk * 4)?;
        // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
        // (unavailable: the counts are copied back as before)
        let (rb_h, rb_d) = match unsafe { cu::malloc_host((ne + STREAM_MIN * kk) * 4, 0x01 | 0x02) } {
            Ok(p) => {
                let mut d: cudarc::driver::sys::CUdeviceptr = 0;
                match unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) }.result() {
                    Ok(()) if d != 0 => (p, d),
                    _ => {
                        let _ = unsafe { cu::free_host(p) };
                        (std::ptr::null_mut(), 0)
                    }
                }
            }
            Err(_) => (std::ptr::null_mut(), 0),
        };
        let pwts = mem.alloc(STREAM_MIN * kk * 4)?;
        // expert slot size and the minimum: two layers' experts plus a few (one in use, one loading)
        let xs0: Vec<usize> = (0..nl).map(|l| mo.expert_stream0 + mo.slot(l).unwrap_or(0) * ne).collect();
        let slot_bytes = (0..nl).flat_map(|l| (0..ne).map(move |x| (l, x))).map(|(l, x)| e.vault.stream(xs0[l] + x).padded as usize).max().unwrap_or(0).div_ceil(256) * 256;
        let min_slots = 2 * ne + 8;
        let slots_cap = if slots_mb == 0 { usize::MAX } else { ((slots_mb << 20) / slot_bytes.max(1)).max(min_slots) };
        let min_slot_bytes = (min_slots * slot_bytes) as u64;
        // dense matrices: fp16-resident while the budget allows, else compressed (decoded per call)
        let wr_all = mem.alloc(nl * ne * hid * 4)?;
        let dense_fp16 = ((qkvd * hid + hid * qd) * 2) as u64;
        let mut dq = vec![(0u64, 0u64); nl];
        let mut dense: Vec<Vec<DMat>> = vec![Vec::new(); nl];
        for l in 0..nl {
            let resident = mem.bytes + dense_fp16 + min_slot_bytes <= budget;
            let mut tmp = Mem { ptrs: Vec::new(), bytes: 0 };
            let target = if resident { &mut tmp } else { &mut mem };
            let d = stream_mats(target, &e.vault, l, m.codec)?;
            ensure!(d.len() >= 5 && d[0].rows as usize == qd && d[1].rows as usize == kvd && d[2].rows as usize == kvd && d[3].rows as usize == hid && d[4].rows as usize == ne, "layer {l}: matrix shapes");
            unpack_on(&k, s, &d[4], wr_all + (l * ne * hid * 4) as u64, 1, bad)?;
            if resident {
                let wq = mem.alloc(qkvd * hid * 2)?;
                let wo_ = mem.alloc(hid * qd * 2)?;
                for (i, dst) in [(0usize, wq), (1, wq + (qd * hid * 2) as u64), (2, wq + ((qd + kvd) * hid * 2) as u64), (3, wo_)] {
                    unpack_on(&k, s, &d[i], dst, 0, bad)?;
                }
                dq[l] = (wq, wo_);
                ce(unsafe { cu::stream::synchronize(s) })?;
                drop(tmp);
            } else {
                dense[l] = d;
            }
        }
        let all_resident = dq.iter().all(|x| x.0 != 0);
        let (wqkv, wo) = if all_resident { (0, 0) } else { (mem.alloc(qkvd * hid * 2)?, mem.alloc(hid * qd * 2)?) };
        // the output layer: fp16-resident when it fits (decoded once from the vault stream)
        let vocab = m.vocab;
        let head_bytes = (vocab * hid * 2) as u64;
        let (mut head, mut hx, mut hy) = (0u64, 0u64, 0u64);
        if hid <= 2880 && mem.bytes + head_bytes + min_slot_bytes + ((4 * hid + 4 * vocab) * 4) as u64 <= budget {
            let blob = e.vault.read_stream(m.lm_head_stream)?;
            let subs = stream::sub_blobs(&blob)?;
            let mut tmp = Mem { ptrs: Vec::new(), bytes: 0 };
            let free_ok = vram().map_or(true, |(f, _)| (f as u64) > head_bytes + blob.len() as u64 + (256 << 20));
            if free_ok {
                let base = tmp.upload(&blob)?;
                let (mut dm, tab) = mat_layout(subs[0], base + stream::sub_offset(&blob, 0) as u64, m.codec)?;
                if dm.rows as usize == vocab && dm.cols as usize == hid {
                    dm.tab = tmp.upload(&tab)?;
                    head = mem.alloc(vocab * hid * 2)?;
                    unpack_on(&k, s, &dm, head, 0, bad)?;
                    ce(unsafe { cu::stream::synchronize(s) })?;
                    hx = mem.alloc(4 * hid * 4)?;
                    hy = mem.alloc(4 * vocab * 4)?;
                }
            }
            drop(tmp);
        }
        ce(unsafe { cu::stream::synchronize(s) })?;
        // expert slots: what is left of the budget, between the minimum and slots_mb (0: no cap). 17 Dec 2026, 4K: expert
        // kernels keep full speed up to 5.43 GB of engine VRAM (195 slots) and slow by half at 5.65 GB (212 slots)
        let left = budget.saturating_sub(mem.bytes) as usize;
        let nslots = (left / slot_bytes.max(1)).clamp(min_slots, slots_cap);
        let mut slots = Vec::with_capacity(nslots);
        for _ in 0..nslots {
            slots.push(mem.alloc(slot_bytes)?);
        }
        let c = ce(cu::stream::create(cu::stream::StreamKind::NonBlocking))?;
        let ev = [ce(cu::event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING))?, ce(cu::event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING))?];
        let mut evt: [[CUevent; 2]; 2] = [[std::ptr::null_mut(); 2]; 2];
        for h in evt.iter_mut() {
            for x in h.iter_mut() {
                *x = ce(cu::event::create(CUevent_flags::CU_EVENT_DEFAULT))?;
            }
        }
        let levt = [[Raw(evt[0][0] as u64), Raw(evt[0][1] as u64)], [Raw(evt[1][0] as u64), Raw(evt[1][1] as u64)]];
        let mut pev = Vec::with_capacity(nl * (NST + 1));
        for _ in 0..nl * (NST + 1) {
            pev.push(ce(cu::event::create(CUevent_flags::CU_EVENT_DEFAULT))?);
        }
        let stage_bytes = (ne + 8) * slot_bytes;
        let stage = [
            unsafe { cu::malloc_host(stage_bytes, 0) }.map_err(|e| anyhow!("pinned RAM ({:.0} MB): {e:?}", stage_bytes as f64 / 1e6))?,
            unsafe { cu::malloc_host(stage_bytes, 0) }.map_err(|e| anyhow!("pinned RAM ({:.0} MB): {e:?}", stage_bytes as f64 / 1e6))?,
        ];
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (done_tx, done_rx) = mpsc::channel::<Msg>();
        let lv = Vault::open(&e.vault.dir)?;
        let mut evi: [Vec<CUevent>; 2] = [Vec::new(), Vec::new()];
        for hv in evi.iter_mut() {
            for _ in 0..ne + 8 {
                hv.push(ce(cu::event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING))?);
            }
        }
        let levi = [evi[0].iter().map(|&e| Raw(e as u64)).collect::<Vec<_>>(), evi[1].iter().map(|&e| Raw(e as u64)).collect::<Vec<_>>()];
        let (lctx, lc, lev, lst) = (gpu_.ctx.clone(), Raw(c as u64), [Raw(ev[0] as u64), Raw(ev[1] as u64)], [Raw(stage[0] as u64), Raw(stage[1] as u64)]);
        let lt = io_threads.max(1);
        let ldir = if direct { Some(lv.direct()?) } else { None };
        let loader_h = std::thread::spawn(move || loader(lctx, lv, ldir, lc, lev, levt, levi, lst, slot_bytes, ne, lt, job_rx, done_tx));
        let (mdirect, dscratch) = if direct {
            let b = io_threads.max(1) * slot_bytes;
            (Some(e.vault.direct()?), unsafe { cu::malloc_host(b, 0) }.map_err(|e| anyhow!("pinned RAM ({:.0} MB): {e:?}", b as f64 / 1e6))?)
        } else {
            (None, std::ptr::null_mut())
        };
        let envn = |k: &str, d: usize| std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d);
        // the pinned RAM expert cache: host_mb in chunks of 32 slots, as far as the OS grants pinned memory
        let (mut harena, mut hslots) = (Vec::new(), Vec::new());
        let want = (host_mb << 20) / slot_bytes.max(1);
        while hslots.len() < want {
            let k = 32.min(want - hslots.len());
            match unsafe { cu::malloc_host(k * slot_bytes, 0) } {
                Ok(p) => {
                    harena.push(p);
                    for i in 0..k {
                        hslots.push(p as u64 + (i * slot_bytes) as u64);
                    }
                }
                Err(_) => break,
            }
        }
        let nhs = hslots.len();
        let vfree = cu::mem_get_info().unwrap_or((0, 0));
        Ok(GpuLm {
            vfree,
            slots_auto: if slots_mb == 0 { Some(vram_mb) } else { None },
            c,
            ev,
            evi,
            slot_ev: vec![None; nslots],
            pf_fresh: vec![false; nslots],
            rb_h,
            rb_d: rb_d as u64,
            hb: [[0.0; HB]; 2],
            hb_sync: 0.0,
            pf_host: [0.0; 2],
            st_scopy: 0,
            cur_kind: 0,
            st_up: [[0; 2]; 2],
            st_span: [(0.0, 0); 2],
            evt,
            pred_rank: vec![Vec::new(); nl],
            st_rank: [(0, 0); 8],
            // default: rank 1 only (17 Dec 2026 sweep: 4K 56.4 / 55.0 / 56.2 / 63.7 ms per token for ranks 1-4, 32K 71.0 / 77.4 /
            // 75.8 / 80.1 - the link is PCIe 3.0 x8, ~6.7 GB/s, so a wrong prefetch costs as much as a miss)
            pred_cap: std::env::var("CUBE_PRED_RANKS").ok().and_then(|x| x.trim().parse::<usize>().ok()).filter(|&x| x > 0).unwrap_or(1),
            stage,
            job_tx: Some(job_tx),
            done_rx,
            loader: Some(loader_h),
            pending: VecDeque::new(),
            reserved: HashSet::new(),
            next_job: 0,
            last_need: vec![Vec::new(); nl],
            pred: vec![Vec::new(); nl],
            wrap_ok: false,
            pev,
            pf_ms: [[0.0; NST]; 2],
            pf_pass: [0; 2],
            pf_rows: [0; 2],
            gpu: gpu_,
            k,
            s,
            mem,
            nl,
            hid,
            nh,
            nkv,
            qd,
            kvd,
            qkvd,
            inter,
            ne,
            kk,
            ctx,
            sub,
            eps: m.rms_eps as f32,
            lim: g.swiglu_limit as f32,
            al: g.swiglu_alpha as f32,
            window: g.sliding_window as i32,
            sliding: (0..nl).map(|l| e.is_sliding_layer(l)).collect(),
            kv,
            dq,
            dense,
            wr_all,
            res,
            rlen: lr.len,
            lr,
            bqkv,
            cosd,
            sind,
            head,
            vocab,
            hx,
            hy,
            h,
            xn,
            ids,
            wts,
            rows,
            rw,
            q16,
            att,
            y32,
            act,
            cnt,
            bad,
            wqkv,
            wo,
            pm,
            pl,
            po,
            nseg_max,
            pids,
            pwts,
            vault: Vault::open(&e.vault.dir)?,
            xs0,
            slot_bytes,
            owner: vec![None; nslots],
            used: vec![0; nslots],
            slots,
            map: HashMap::new(),
            clock: 0,
            harena,
            hslots,
            hmeta: vec![HMeta::default(); nhs],
            hmap: HashMap::new(),
            s_epoch: 0,
            io_threads: io_threads.max(1),
            direct: mdirect,
            dscratch,
            small: envn("CUBE_LM_SMALL", SMALL),
            nv,
            trace: envn("CUBE_LM_TRACE", 0),
            traced: 0,
            tracing: false,
            last_chunk: (0, 0),
            st_calls: 0,
            st_tokens: 0,
            st_ms: 0.0,
            st_load_ms: 0.0,
            st_vram_hits: 0,
            st_ram_hits: 0,
            st_reads: 0,
            st_read_bytes: 0,
            st_read_ms_pf: 0.0,
            st_read_ms_cp: 0.0,
            st_pref: 0,
            st_pref_used: 0,
            st_wait_ms: 0.0,
            st_pred_need: 0,
            st_pred_hit: 0,
            st_head: 0,
        })
    }

    fn run(&self, name: &str, grid: (u32, u32), block: u32, a: Vec<Box<dyn std::any::Any>>) -> Result<()> {
        launch_s(&self.k, self.s, name, grid, block, a)
    }

    fn rptr(&self, l: usize, o: Option<usize>) -> u64 {
        o.map_or(0u64, |o| self.res + ((l * self.rlen + o) * 4) as u64)
    }

    /// C (+)= A (M rows, fp16; row r = A[arow[r]] when arow != 0) . B^T, B fp16 [N][K] (`mx` = false) or an MXFP4 / MXF2
    /// / NVF4 sub-blob (the vault's expert kind); the M <= 16 kernels for decode rows (same bits as the tiled kernel)
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, mx: bool, a: u64, lda: usize, arow: u64, b: u64, m_: usize, n_: usize, k_: usize, c: u64, ldc: usize, bias: u64, mode: i32, crow: u64, cw: u64, hh: u64, ldh: usize) -> Result<()> {
        let small = m_ <= self.small.min(SMALL);
        let name = match (mx, small) {
            (false, false) => "hgemm",
            (true, false) if self.nv => "hgemm_nv",
            (true, false) => "hgemm_mx",
            (false, true) => "hgemv",
            (true, true) if self.nv => "hgemv_nv",
            (true, true) => "hgemv_mx",
        };
        let grid = if small { ((n_ as u32).div_ceil(32), 1) } else { ((m_ as u32).div_ceil(128), (n_ as u32).div_ceil(128)) };
        self.run(name, grid, if small { 128 } else { 256 }, args![a, lda as i32, arow, b, k_ as i32, m_ as i32, n_ as i32, k_ as i32, c, ldc as i32, bias, mode, crow, cw, hh, ldh as i32, self.lim, self.al])
    }

    /// attention of rows [0, nq) of `q16` at positions q0.. over layer l's keys -> `att`
    fn attention(&self, l: usize, q0: usize, nq: usize) -> Result<()> {
        let (nh, nkv) = (self.nh, self.nkv);
        let (kb, vb) = self.kv[l];
        let window = if self.sliding[l] { self.window } else { 0 };
        let sl2 = (1.0 / 8.0 * std::f64::consts::LOG2_E) as f32;
        let sinks = self.rptr(l, self.lr.sinks);
        if nq <= self.small.min(SMALL) {
            let kbeg = if window > 0 { (q0 + 1).saturating_sub(window as usize) } else { 0 };
            let (s0, s1) = ((kbeg >> 6) / (SEG / 64), ((q0 + nq - 1) >> 6) / (SEG / 64));
            let nseg = s1 - s0 + 1;
            ensure!(nseg <= self.nseg_max, "attention segments");
            self.run("fa_part", ((nseg * nkv) as u32, 1), 256, args![self.q16, kb, vb, self.pm, self.pl, self.po, q0 as i32, nq as i32, nh as i32, nkv as i32, window, sl2, s0 as i32])?;
            self.run("fa_merge_k", ((nq * nh) as u32, 1), 64, args![self.pm, self.pl, self.po, sinks, self.att, nseg as i32, nh as i32])
        } else {
            self.run("fa_prefill", ((nq.div_ceil(16) * nkv) as u32, 1), 256, args![self.q16, 0u64, kb, vb, self.att, 0u64, sinks, q0 as i32, nq as i32, nh as i32, nkv as i32, window, sl2])
        }
    }

    /// A free slot, else the least recently used one, never one in `keep` or reserved by a prefetch in flight.
    fn victim(&self, keep: &HashSet<usize>) -> Result<usize> {
        (0..self.slots.len())
            .filter(|s| !keep.contains(s) && !self.reserved.contains(s))
            .min_by_key(|&s| if self.owner[s].is_none() { 0 } else { self.used[s] + 1 })
            .context("no expert slot free")
    }

    /// Synchronize the compute stream (and note it: RAM cache slots copied from on it are free to rewrite).
    fn sync_s(&mut self) -> Result<()> {
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        self.s_epoch += 1;
        Ok(())
    }

    /// Before the compute stream reads or overwrites VRAM slot `slot`: wait for a prefetch copy into it that nobody
    /// has waited for yet.
    fn owe(&mut self, slot: usize) -> Result<()> {
        if let Some((h, i)) = self.slot_ev[slot].take() {
            ce(unsafe { cu::stream::wait_event(self.s, self.evi[h][i], CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
        }
        Ok(())
    }

    /// A RAM cache slot to (re)fill: free, else the least recently used one not held by a pending job; waits for any
    /// copy still reading it. None: every slot is held.
    fn host_take(&mut self) -> Result<Option<usize>> {
        let Some(i) = (0..self.hslots.len()).filter(|&i| !self.hmeta[i].busy).min_by_key(|&i| if self.hmeta[i].key.is_none() { 0 } else { self.hmeta[i].used + 1 }) else {
            return Ok(None);
        };
        let t0 = Instant::now();
        if let Some(h) = self.hmeta[i].half.take() {
            ce(unsafe { cu::event::synchronize(self.ev[h]) })?;
        }
        if self.hmeta[i].s_used.take() == Some(self.s_epoch) {
            self.sync_s()?;
        }
        self.hb_sync += t0.elapsed().as_secs_f64() * 1e3;
        if let Some(k) = self.hmeta[i].key.take() {
            self.hmap.remove(&k);
        }
        Ok(Some(i))
    }

    /// Prefetch `want` of layer `l` (its slots are filled by the loader while the GPU works). Called while the
    /// compute stream is idle (after a layer's routing sync, or at the start of a call), so no kernel still reads a
    /// slot that is not protected by `keep`. At most two jobs are in flight (two staging halves), one per layer.
    fn plan(&mut self, l: usize, want: Vec<usize>, keep: &HashSet<usize>) -> Result<()> {
        if self.job_tx.is_none() || self.pending.len() >= 2 || self.pending.iter().any(|p| p.l == l) || want.is_empty() {
            return Ok(());
        }
        let busy: HashSet<usize> = self.pending.iter().flat_map(|p| p.slots.iter().copied()).collect();
        let half = (self.next_job % 2) as usize;
        let mut items = Vec::new();
        let mut slots = Vec::new();
        let mut held: Vec<(usize, bool)> = Vec::new();
        let mut keep2 = keep.clone();
        // experts already resident for the layers queued ahead stay (they are not in those jobs)
        let ahead: HashSet<usize> = self.pending.iter().map(|p| p.l).collect();
        for (sl, o) in self.owner.iter().enumerate() {
            if let Some((ol, _)) = o {
                if ahead.contains(ol) && !self.reserved.contains(&sl) {
                    keep2.insert(sl);
                }
            }
        }
        for e in want {
            if self.map.contains_key(&(l, e)) {
                if let Some(&(sl, _)) = self.map.get(&(l, e)) {
                    keep2.insert(sl);
                }
                continue;
            }
            if busy.iter().any(|&sl| self.owner[sl] == Some((l, e))) {
                continue;
            }
            let slot = match (0..self.slots.len()).filter(|x| !keep2.contains(x) && !self.reserved.contains(x)).min_by_key(|&x| if self.owner[x].is_none() { 0 } else { self.used[x] + 1 }) {
                Some(x) => x,
                None => break,
            };
            if let Some(old) = self.owner[slot].take() {
                self.map.remove(&old);
            }
            // the slot now belongs to the prefetch; it becomes usable when the job is absorbed
            self.slot_ev[slot] = None;
            self.pf_fresh[slot] = false;
            self.owner[slot] = Some((l, e));
            self.reserved.insert(slot);
            keep2.insert(slot);
            // the bytes: its RAM cache slot (held until the job is absorbed), else a fresh RAM slot it is read into,
            // else the staging buffer
            let src = if let Some(&hi) = self.hmap.get(&(l, e)) {
                held.push((hi, true));
                Src::Host { ptr: self.hslots[hi], filled: true }
            } else if let Some(hi) = self.host_take()? {
                self.hmeta[hi].key = Some((l, e));
                self.hmap.insert((l, e), hi);
                held.push((hi, false));
                Src::Host { ptr: self.hslots[hi], filled: false }
            } else {
                Src::Stage
            };
            if let Src::Host { .. } = src {
                let hi = held.last().unwrap().0;
                let m = &mut self.hmeta[hi];
                m.busy = true;
                m.used = self.clock;
                m.half = Some(half);
            }
            items.push((e, slot, self.slots[slot], self.xs0[l] + e, src));
            slots.push(slot);
        }
        if items.is_empty() {
            return Ok(());
        }
        let id = self.next_job;
        self.next_job += 1;
        self.st_pref += items.len() as u64;
        let es: Vec<usize> = items.iter().map(|x| x.0).collect();
        self.job_tx.as_ref().unwrap().send(Job { id, l, half, items }).map_err(|_| anyhow!("expert loader stopped"))?;
        self.pending.push_back(Pend { id, l, half, es, slots, held, got: Vec::new() });
        Ok(())
    }

    /// One loader message for the oldest job in flight (`block`: wait for it). An expert handed over joins the map; the
    /// compute stream waits for its copy now if layer `l` needs it, else whoever touches its slot next does. Ok(false):
    /// nothing to take.
    fn recv_one(&mut self, block: bool, l: usize, need: &[usize]) -> Result<bool> {
        if self.pending.is_empty() {
            return Ok(false);
        }
        let m = if block {
            let t0 = Instant::now();
            let m = self.done_rx.recv().map_err(|_| anyhow!("expert loader stopped"))?;
            self.st_wait_ms += t0.elapsed().as_secs_f64() * 1e3;
            m
        } else {
            match self.done_rx.try_recv() {
                Ok(m) => m,
                Err(mpsc::TryRecvError::Empty) => return Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => bail!("expert loader stopped"),
            }
        };
        match m {
            Msg::Span { ms, bytes } => {
                let k = self.cur_kind;
                self.st_span[k].0 += ms;
                self.st_span[k].1 += bytes;
            }
            Msg::Item { id, e, slot, a, i, nread, len } => {
                self.st_up[self.cur_kind][0] += len;
                let (pl, half) = {
                    let p = self.pending.front_mut().unwrap();
                    ensure!(p.id == id, "prefetch order");
                    p.got.push(e);
                    (p.l, p.half)
                };
                if nread > 0 {
                    self.st_reads += 1;
                    self.st_read_bytes += nread;
                }
                if pl == l && need.contains(&e) {
                    ce(unsafe { cu::stream::wait_event(self.s, self.evi[half][i], CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
                    self.slot_ev[slot] = None;
                } else {
                    self.slot_ev[slot] = Some((half, i));
                }
                self.pf_fresh[slot] = true;
                self.map.insert((pl, e), (slot, a));
                self.used[slot] = self.clock;
            }
            Msg::End { id, err, read_ms } => {
                let p = self.pending.pop_front().unwrap();
                ensure!(p.id == id, "prefetch order");
                for sl in &p.slots {
                    self.reserved.remove(sl);
                }
                for &(hi, _) in &p.held {
                    self.hmeta[hi].busy = false;
                }
                self.st_read_ms_pf += read_ms;
                if let Some(er) = err {
                    // experts never handed over: their slots and RAM slots hold nothing valid
                    for (k, &sl) in p.slots.iter().enumerate() {
                        if !p.got.contains(&p.es[k]) {
                            self.owner[sl] = None;
                        }
                    }
                    for (hi, filled) in p.held {
                        if !filled {
                            if let Some(k) = self.hmeta[hi].key {
                                if !(k.0 == p.l && p.got.contains(&k.1)) {
                                    self.hmeta[hi].key = None;
                                    self.hmap.remove(&k);
                                }
                            }
                        }
                    }
                    bail!("expert prefetch: {er}");
                }
            }
        }
        Ok(true)
    }

    /// Take in the prefetched experts layer `l` needs: older jobs are drained whole (the channel is in order); the job
    /// for layer l only until its needed experts are in (its other experts arrive later). Then whatever has arrived.
    fn absorb(&mut self, l: usize, need: &[usize]) -> Result<()> {
        loop {
            if !self.pending.iter().any(|p| p.l == l) {
                break;
            }
            let p = self.pending.front().unwrap();
            if p.l == l && p.got.len() < p.es.len() && need.iter().all(|e| !p.es.contains(e) || p.got.contains(e)) {
                break;
            }
            self.recv_one(true, l, need)?;
        }
        while self.recv_one(false, l, need)? {}
        Ok(())
    }

    /// Make every expert in `need` (layer l) VRAM-resident; returns its [gate_up, bias, down, bias] addresses. Also
    /// plans the prefetch of layer l+1 (wrapping to layer 0 of the next pass).
    fn ensure_experts(&mut self, l: usize, need: &[usize], nc: usize) -> Result<Vec<[u64; 4]>> {
        let t0 = Instant::now();
        let kind = usize::from(nc >= STREAM_MIN);
        let (w0, rc0, sy0) = (self.st_wait_ms, self.st_read_ms_cp, self.hb_sync);
        self.clock += 1;
        self.absorb(l, need)?;
        let t_abs = t0.elapsed().as_secs_f64() * 1e3;
        let (w1, sy1) = (self.st_wait_ms, self.hb_sync);
        self.hb[kind][1] += w1 - w0;
        self.hb[kind][2] += t_abs - (w1 - w0) - (sy1 - sy0);
        let keep: HashSet<usize> = need.iter().filter_map(|&e| self.map.get(&(l, e)).map(|x| x.0)).collect();
        let mut out = vec![[0u64; 4]; need.len()];
        let mut miss: Vec<usize> = Vec::new();
        for (i, &e) in need.iter().enumerate() {
            if let Some(&(slot, a)) = self.map.get(&(l, e)) {
                self.owe(slot)?;
                if std::mem::take(&mut self.pf_fresh[slot]) {
                    self.st_pref_used += 1;
                }
                self.used[slot] = self.clock;
                out[i] = a;
                self.st_vram_hits += 1;
            } else {
                miss.push(i);
            }
        }
        let mut keep = keep;
        if !miss.is_empty() && !self.hslots.is_empty() {
            // the pinned RAM cache: hits copy from their slot; the rest are read (in parallel) straight into fresh slots;
            // every copy goes on the compute stream (pinned: asynchronous, ordered before the expert's kernels)
            let mut src: Vec<(usize, usize, bool)> = Vec::new();
            for &i in &miss {
                let key = (l, need[i]);
                // each chosen slot is held (busy) until its copy is queued, so a later miss cannot take it
                if let Some(&hi) = self.hmap.get(&key) {
                    self.hmeta[hi].used = self.clock;
                    self.hmeta[hi].busy = true;
                    self.st_ram_hits += 1;
                    src.push((i, hi, true));
                } else if let Some(hi) = self.host_take()? {
                    self.hmeta[hi].key = Some(key);
                    self.hmeta[hi].used = self.clock;
                    self.hmeta[hi].busy = true;
                    self.hmap.insert(key, hi);
                    src.push((i, hi, false));
                } else {
                    for &(_, hi, _) in &src {
                        self.hmeta[hi].busy = false;
                    }
                    bail!("pinned RAM expert cache: every slot is held by a prefetch");
                }
            }
            let reads: Vec<(usize, u64, usize)> = src.iter().filter(|x| !x.2).map(|&(i, hi, _)| (self.xs0[l] + need[i], self.hslots[hi], hi)).collect();
            if !reads.is_empty() {
                let (v, d, sb_) = (&self.vault, self.direct.as_ref(), self.slot_bytes);
                let nt = self.io_threads.min(reads.len());
                let next = std::sync::atomic::AtomicUsize::new(0);
                let errs: std::sync::Mutex<Vec<(usize, anyhow::Error)>> = std::sync::Mutex::new(Vec::new());
                let tr = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        sc.spawn(|| loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if k >= reads.len() {
                                break;
                            }
                            let (si, ptr, _) = reads[k];
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, sb_) };
                            if let Err(e) = read_into(v, d, si, dst) {
                                errs.lock().unwrap().push((k, e));
                            }
                        });
                    }
                });
                self.st_read_ms_cp += tr.elapsed().as_secs_f64() * 1e3;
                if let Some((k, e)) = errs.into_inner().unwrap().into_iter().next() {
                    for &(_, hi, _) in &src {
                        self.hmeta[hi].busy = false;
                    }
                    for &(_, _, hi) in &reads {
                        if let Some(key) = self.hmeta[hi].key.take() {
                            self.hmap.remove(&key);
                        }
                    }
                    bail!("expert read ({}): {e:#}", reads[k].0);
                }
                for &(si, _, _) in &reads {
                    self.st_reads += 1;
                    self.st_read_bytes += self.vault.stream(si).padded;
                }
            }
            for (i, hi, _) in src {
                let si = self.xs0[l] + need[i];
                let len = self.vault.stream(si).padded as usize;
                let b = unsafe { std::slice::from_raw_parts(self.hslots[hi] as *const u8, len) };
                let slot = self.victim(&keep)?;
                self.owe(slot)?;
                self.pf_fresh[slot] = false;
                if let Some(old) = self.owner[slot].take() {
                    self.map.remove(&old);
                }
                let a = expert_addrs(b, self.slots[slot], l)?;
                ce(unsafe { cu::memcpy_htod_async(self.slots[slot], b, self.s) })?;
                self.st_scopy += len as u64;
                self.st_up[kind][1] += len as u64;
                self.hmeta[hi].s_used = Some(self.s_epoch);
                self.hmeta[hi].busy = false;
                self.owner[slot] = Some((l, need[i]));
                self.used[slot] = self.clock;
                self.map.insert((l, need[i]), (slot, a));
                keep.insert(slot);
                out[i] = a;
            }
        } else if !miss.is_empty() && self.direct.is_some() {
            // NVMe-direct: batches of io_threads unbuffered reads into the pinned scratch, each copied into its slot
            let sb_ = self.slot_bytes;
            for chunk in miss.chunks(self.io_threads) {
                let sis: Vec<usize> = chunk.iter().map(|&i| self.xs0[l] + need[i]).collect();
                let base = self.dscratch as usize;
                let (d, v) = (self.direct.as_ref().unwrap(), &self.vault);
                let tr = Instant::now();
                let res: Vec<Result<bool>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = sis
                        .iter()
                        .enumerate()
                        .map(|(j, &si)| {
                            sc.spawn(move || {
                                let dst = unsafe { std::slice::from_raw_parts_mut((base as *mut u8).add(j * sb_), sb_) };
                                d.read_stream_into(v, si, dst)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("read thread panicked")))).collect()
                });
                self.st_read_ms_cp += tr.elapsed().as_secs_f64() * 1e3;
                for (j, &i) in chunk.iter().enumerate() {
                    let n = self.vault.stream(sis[j]).padded as usize;
                    let owned;
                    let b: &[u8] = if res[j].as_ref().map_or(false, |&x| x) {
                        unsafe { std::slice::from_raw_parts((base as *const u8).add(j * sb_), n) }
                    } else {
                        owned = self.vault.read_stream(sis[j])?;
                        &owned[..]
                    };
                    self.st_reads += 1;
                    self.st_read_bytes += n as u64;
                    ensure!(b.len() <= self.slot_bytes, "expert larger than a slot");
                    let slot = self.victim(&keep)?;
                    self.owe(slot)?;
                    self.pf_fresh[slot] = false;
                self.owe(slot)?;
                    if let Some(old) = self.owner[slot].take() {
                        self.map.remove(&old);
                    }
                    // pinned source: a synchronous copy is complete on return (it is ordered before the kernels)
                    ce(unsafe { cu::memcpy_htod_sync(self.slots[slot], b) })?;
                    self.st_up[kind][1] += b.len() as u64;
                    let sb = stream::sub_blobs(b)?;
                    ensure!(sb.len() == 4 && sb[1].starts_with(b"F32 ") && sb[3].starts_with(b"F32 ") && gptoss_expert_kind(sb[0], sb[2])? == self.nv, "layer {l}: not a gpt-oss expert stream of this vault's kind");
                    let sbase = self.slots[slot];
                    let a = [sbase + stream::sub_offset(b, 0), sbase + stream::sub_offset(b, 1) + 8, sbase + stream::sub_offset(b, 2), sbase + stream::sub_offset(b, 3) + 8];
                    self.owner[slot] = Some((l, need[i]));
                    self.used[slot] = self.clock;
                    self.map.insert((l, need[i]), (slot, a));
                    keep.insert(slot);
                    out[i] = a;
                }
            }
        } else if !miss.is_empty() {
            // no RAM cache: the vault (parallel reads into RAM)
            let mut blobs: Vec<Option<Arc<Vec<u8>>>> = vec![None; miss.len()];
            let to_read: Vec<usize> = (0..miss.len()).collect();
            if !to_read.is_empty() {
                let v = &self.vault;
                let sis: Vec<usize> = to_read.iter().map(|&j| self.xs0[l] + need[miss[j]]).collect();
                let next = std::sync::atomic::AtomicUsize::new(0);
                let got: std::sync::Mutex<Vec<(usize, Result<Vec<u8>>)>> = std::sync::Mutex::new(Vec::new());
                let tr = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..self.io_threads.min(sis.len()) {
                        sc.spawn(|| loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= sis.len() {
                                break;
                            }
                            let r = v.read_stream(sis[i]);
                            got.lock().unwrap().push((i, r));
                        });
                    }
                });
                self.st_read_ms_cp += tr.elapsed().as_secs_f64() * 1e3;
                for (i, r) in got.into_inner().unwrap() {
                    let b = Arc::new(r?);
                    self.st_reads += 1;
                    self.st_read_bytes += b.len() as u64;
                    let j = to_read[i];
                    blobs[j] = Some(b);
                }
            }
            for (j, &i) in miss.iter().enumerate() {
                let slot = self.victim(&keep)?;
                self.owe(slot)?;
                self.pf_fresh[slot] = false;
                if let Some(old) = self.owner[slot].take() {
                    self.map.remove(&old);
                }
                let b = blobs[j].take().unwrap();
                ensure!(b.len() <= self.slot_bytes, "expert larger than a slot");
                // pageable source: a "synchronous" copy may return before its DMA lands, and the compute stream is
                // non-blocking - so the copy goes on the compute stream itself (ordered before the expert's kernels)
                ce(unsafe { cu::memcpy_htod_async(self.slots[slot], &b[..], self.s) })?;
                self.st_scopy += b.len() as u64;
                self.st_up[kind][1] += b.len() as u64;
                let sb = stream::sub_blobs(&b)?;
                ensure!(sb.len() == 4 && sb[1].starts_with(b"F32 ") && sb[3].starts_with(b"F32 ") && gptoss_expert_kind(sb[0], sb[2])? == self.nv, "layer {l}: not a gpt-oss expert stream of this vault's kind");
                let base = self.slots[slot];
                let a = [base + stream::sub_offset(&b, 0), base + stream::sub_offset(&b, 1) + 8, base + stream::sub_offset(&b, 2), base + stream::sub_offset(&b, 3) + 8];
                self.owner[slot] = Some((l, need[i]));
                self.used[slot] = self.clock;
                self.map.insert((l, need[i]), (slot, a));
                keep.insert(slot);
                out[i] = a;
            }
        }
        self.last_need[l] = need.to_vec();
        if nc < STREAM_MIN {
            let p = std::mem::take(&mut self.pred[l]);
            let pr = std::mem::take(&mut self.pred_rank[l]);
            if !p.is_empty() {
                self.st_pred_need += need.len() as u64;
                self.st_pred_hit += need.iter().filter(|e| p.contains(e)).count() as u64;
                for (e, r) in p.iter().zip(pr.iter()) {
                    let r = (*r).min(7);
                    self.st_rank[r].0 += 1;
                    if need.contains(e) {
                        self.st_rank[r].1 += 1;
                    }
                }
            }
        }
        let t_miss = t0.elapsed().as_secs_f64() * 1e3;
        let (rc1, sy2) = (self.st_read_ms_cp, self.hb_sync);
        self.hb[kind][3] += rc1 - rc0;
        self.hb[kind][4] += (t_miss - t_abs) - (rc1 - rc0) - (sy2 - sy1);
        // the layers ahead load while this layer's experts and the next attention run
        let all: Vec<usize> = (0..self.ne).collect();
        let depth = if nc >= STREAM_MIN { 2 } else { 1 };
        for d in 1..=depth {
            if l + d >= self.nl && !self.wrap_ok {
                break;
            }
            let t = (l + d) % self.nl;
            let want = if nc >= STREAM_MIN {
                all.clone()
            } else if l + d < self.nl {
                // in rank order (most likely first: the loader copies in this order); ranks past the cap are not fetched
                let cap = self.pred_cap;
                self.pred[t].iter().zip(self.pred_rank[t].iter()).filter(|x| *x.1 < cap).map(|x| *x.0).collect()
            } else {
                self.last_need[t].clone()
            };
            self.plan(t, want, &keep)?;
        }
        let t_end = t0.elapsed().as_secs_f64() * 1e3;
        let sy3 = self.hb_sync;
        self.hb[kind][5] += (t_end - t_miss) - (sy3 - sy2);
        self.hb[kind][6] += sy3 - sy0;
        self.st_load_ms += t_end;
        Ok(out)
    }

    fn mark(&self, l: usize, k: usize) -> Result<()> {
        ce(unsafe { cu::event::record(self.pev[l * (NST + 1) + k], self.s) })
    }

    /// Every row of the call (`n` rows in `h`, positions p0..) through layer l.
    fn layer(&mut self, l: usize, p0: usize, n: usize) -> Result<()> {
        let (hid, nh, nkv, qd, kvd, qkvd, inter, ne, kk, sub) = (self.hid, self.nh, self.nkv, self.qd, self.kvd, self.qkvd, self.inter, self.ne, self.kk, self.sub);
        let lr = self.lr.clone();
        self.mark(l, 0)?;
        // dense matrices: resident fp16, else decoded now
        let (wq, wo) = if self.dq[l].0 != 0 {
            self.dq[l]
        } else {
            for (i, dst) in [(0usize, self.wqkv), (1, self.wqkv + (qd * hid * 2) as u64), (2, self.wqkv + ((qd + kvd) * hid * 2) as u64), (3, self.wo)] {
                unpack_on(&self.k, self.s, &self.dense[l][i], dst, 0, self.bad)?;
            }
            (self.wqkv, self.wo)
        };
        self.mark(l, 1)?;
        let (kb, vb) = self.kv[l];
        let (h, xn, eps) = (self.h, self.xn, self.eps);
        self.run("rms_h", (n as u32, 1), 256, args![h, self.rptr(l, Some(lr.ln_in)), xn, 0u64, hid as i32, eps])?;
        let mut c0 = 0;
        while c0 < n {
            let nc = sub.min(n - c0);
            if l + 1 == self.nl && n >= STREAM_MIN {
                self.last_chunk = (p0 + c0, nc);
            }
            self.gemm(false, xn + (c0 * hid * 2) as u64, hid, 0, wq, nc, qkvd, hid, self.y32, qkvd, self.bqkv + (l * qkvd * 4) as u64, 0, 0, 0, 0, 0)?;
            self.run("qkv_rope", (((nc * (nh + 2 * nkv) * 32) as u32).div_ceil(256), 1), 256, args![self.y32, self.cosd, self.sind, self.q16, 0u64, kb, vb, nc as i32, (p0 + c0) as i32, (p0 + c0) as i32, nh as i32, nkv as i32])?;
            self.attention(l, p0 + c0, nc)?;
            self.gemm(false, self.att, qd, 0, wo, nc, hid, qd, h + (c0 * hid * 4) as u64, hid, self.rptr(l, lr.bo), 1, 0, 0, 0, 0)?;
            c0 += nc;
        }
        self.mark(l, 2)?;
        let trace_a = if self.tracing { Some(self.h_stats(n)?) } else { None };
        self.run("rms_h", (n as u32, 1), 256, args![h, self.rptr(l, Some(lr.ln_post)), xn, 0u64, hid as i32, eps])?;
        let wr = self.wr_all + (l * ne * hid * 4) as u64;
        self.run("router_topk", (n as u32, 1), 256, args![h, self.rptr(l, Some(lr.ln_post)), wr, self.rptr(l, lr.router_bias), self.ids, self.wts, hid as i32, ne as i32, kk as i32, eps])?;
        ce(unsafe { cu::memset_d8_async(self.cnt, 0, ne * 4, self.s) })?;
        self.run("moe_count", (((n * kk) as u32).div_ceil(256), 1), 256, args![self.ids, (n * kk) as i32, self.cnt])?;
        self.run("moe_place", (ne as u32, 1), 1024, args![self.ids, self.wts, (n * kk) as i32, kk as i32, self.cnt, self.rows, self.rw])?;
        // small pass: layer l+1's router on this residual (before layer l's experts) predicts what to load next; it writes
        // only its own buffers
        let predict = n < STREAM_MIN && l + 1 < self.nl;
        if predict {
            let wr2 = self.wr_all + ((l + 1) * ne * hid * 4) as u64;
            self.run("router_topk", (n as u32, 1), 256, args![h, self.rptr(l + 1, Some(lr.ln_post)), wr2, self.rptr(l + 1, lr.router_bias), self.pids, self.pwts, hid as i32, ne as i32, kk as i32, eps])?;
        }
        // the counts (and predictions) go to mapped host memory by a kernel: a copy-engine readback would queue behind
        // the expert uploads
        let mapped = !self.rb_h.is_null();
        if mapped {
            self.run("cp_i32", ((ne as u32).div_ceil(256), 1), 256, args![self.rb_d, self.cnt, ne as i32])?;
            if predict {
                self.run("cp_i32", (((n * kk) as u32).div_ceil(256), 1), 256, args![self.rb_d + (ne * 4) as u64, self.pids, (n * kk) as i32])?;
            }
        }
        self.mark(l, 3)?;
        self.sync_s()?;
        let th = Instant::now();
        let hkind = usize::from(n >= STREAM_MIN);
        let rb = self.rb_h as *const i32;
        let mut cnt_h = vec![0i32; ne];
        if mapped {
            for (i, c) in cnt_h.iter_mut().enumerate() {
                *c = unsafe { std::ptr::read_volatile(rb.add(i)) };
            }
        } else {
            ce(unsafe { cu::memcpy_dtoh_sync(&mut cnt_h[..], self.cnt) })?;
        }
        if predict {
            let mut pi = vec![0i32; n * kk];
            if mapped {
                for (i, x) in pi.iter_mut().enumerate() {
                    *x = unsafe { std::ptr::read_volatile(rb.add(ne + i)) };
                }
            } else {
                ce(unsafe { cu::memcpy_dtoh_sync(&mut pi[..], self.pids) })?;
            }
            // each predicted expert by its best router rank over the rows (then by how many rows chose it)
            let mut best: Vec<(usize, usize, usize)> = Vec::new(); // (expert, best rank, rows)
            for (j, &x) in pi.iter().enumerate() {
                if x < 0 || x as usize >= ne {
                    continue;
                }
                let (e, r) = (x as usize, j % kk);
                match best.iter_mut().find(|b| b.0 == e) {
                    Some(b) => {
                        b.1 = b.1.min(r);
                        b.2 += 1;
                    }
                    None => best.push((e, r, 1)),
                }
            }
            best.sort_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
            self.pred[l + 1] = best.iter().map(|b| b.0).collect();
            self.pred_rank[l + 1] = best.iter().map(|b| b.1).collect();
        }
        let counts: Vec<usize> = cnt_h.iter().map(|&x| x.max(0) as usize).collect();
        ensure!(counts.iter().sum::<usize>() == n * kk, "layer {l}: routing counts");
        let need: Vec<usize> = (0..ne).filter(|&x| counts[x] > 0).collect();
        self.hb[hkind][0] += th.elapsed().as_secs_f64() * 1e3;
        let te = Instant::now();
        let addr = self.ensure_experts(l, &need, n)?;
        let t_ens = te.elapsed().as_secs_f64() * 1e3;
        self.mark(l, 4)?;
        let t_host = th.elapsed().as_secs_f64() * 1e3;
        // mark + anything between the timers
        self.hb[hkind][7] += t_host - t_ens - (te - th).as_secs_f64() * 1e3;
        self.pf_host[hkind] += t_host;
        let mut off = 0usize;
        let mut ai = 0usize;
        for &ce_ in counts.iter() {
            if ce_ == 0 {
                continue;
            }
            let [gu, bgu, dn, bd] = addr[ai];
            ai += 1;
            let mut r0 = 0;
            while r0 < ce_ {
                let nr = sub.min(ce_ - r0);
                let rows_e = self.rows + ((off + r0) * 4) as u64;
                let rw_e = self.rw + ((off + r0) * 4) as u64;
                self.gemm(true, xn, hid, rows_e, gu, nr, 2 * inter, hid, 0, 0, bgu, 2, 0, 0, self.act, inter)?;
                self.gemm(true, self.act, inter, 0, dn, nr, hid, inter, h, hid, bd, 3, rows_e, rw_e, 0, 0)?;
                r0 += nr;
            }
            off += ce_;
        }
        self.mark(l, 5)?;
        if let Some((na, ma)) = trace_a {
            let (nb, mb) = self.h_stats(n)?;
            println!("TRACE decode call {} layer {l}: residual after attention non-finite {na} max |h| {ma:.3e} | after experts non-finite {nb} max |h| {mb:.3e}", self.traced);
        }
        Ok(())
    }

    /// (non-finite count, max |h|) over the call's residual rows (synchronizes)
    fn h_stats(&self, n: usize) -> Result<(usize, f32)> {
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        let mut v = vec![0f32; n * self.hid];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut v[..], self.h) })?;
        Ok((v.iter().filter(|x| !x.is_finite()).count(), v.iter().filter(|x| x.is_finite()).fold(0f32, |a, &x| a.max(x.abs()))))
    }

    /// Decode kernels against the large-pass kernels on this model's data, on the device: dense M <= 16 GEMM vs the tiled
    /// GEMM (layer 0's q|k|v), MXFP4 (a resident expert: hgemv_mx vs hgemm_mx vs mx_dequant + hgemm), and attention (the
    /// last row of the last large pass: fa_part + fa_merge_k vs fa_prefill, full and sliding windows). Same bits expected.
    pub fn selfcheck_impl(&mut self) -> Result<String> {
        ce(self.gpu.ctx.bind_to_thread())?;
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        let (hid, qd, qkvd, inter, nh, nkv) = (self.hid, self.qd, self.qkvd, self.inter, self.nh, self.nkv);
        let mut out = String::new();
        let mut tmp = Mem { ptrs: Vec::new(), bytes: 0 };
        let cmp32 = |a: u64, b: u64, n: usize| -> Result<(usize, usize, f32)> {
            let (mut x, mut y) = (vec![0f32; n], vec![0f32; n]);
            ce(unsafe { cu::memcpy_dtoh_sync(&mut x[..], a) })?;
            ce(unsafe { cu::memcpy_dtoh_sync(&mut y[..], b) })?;
            let d = x.iter().zip(&y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let nf = x.iter().chain(y.iter()).filter(|v| !v.is_finite()).count();
            let md = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).filter(|v| v.is_finite()).fold(0f32, f32::max);
            Ok((d, nf, md))
        };
        let cmp16 = |a: u64, b: u64, n: usize| -> Result<(usize, usize, f32)> {
            let (mut x, mut y) = (vec![0u16; n], vec![0u16; n]);
            ce(unsafe { cu::memcpy_dtoh_sync(&mut x[..], a) })?;
            ce(unsafe { cu::memcpy_dtoh_sync(&mut y[..], b) })?;
            let f = |v: u16| cube_engine::kernels::f16_to_f32(v);
            let d = x.iter().zip(&y).filter(|(p, q)| p != q).count();
            let nf = x.iter().chain(y.iter()).filter(|&&v| !f(v).is_finite()).count();
            let md = x.iter().zip(&y).map(|(&p, &q)| (f(p) - f(q)).abs()).filter(|v| v.is_finite()).fold(0f32, f32::max);
            Ok((d, nf, md))
        };
        let line = |what: &str, r: (usize, usize, f32)| format!("SELFCHECK {what}: {} differing, {} non-finite, max |diff| {:.3e} -> {}\n", r.0, r.1, r.2, if r.0 == 0 && r.1 == 0 { "same bits" } else { "DIFFER" });
        // dense: rows 0..16 of xn (the last layer's post-norm rows of the last call) through layer 0's q|k|v
        let m_ = 16usize;
        if self.dq[0].0 != 0 {
            let (c1, c2) = (tmp.alloc(m_ * qkvd * 4)?, tmp.alloc(m_ * qkvd * 4)?);
            let bias = self.bqkv;
            for (name, dst) in [("hgemm", c1), ("hgemv", c2)] {
                let grid = if name == "hgemv" { ((qkvd as u32).div_ceil(32), 1) } else { (1, (qkvd as u32).div_ceil(128)) };
                self.run(name, grid, if name == "hgemv" { 128 } else { 256 }, args![self.xn, hid as i32, 0u64, self.dq[0].0, hid as i32, m_ as i32, qkvd as i32, hid as i32, dst, qkvd as i32, bias, 0i32, 0u64, 0u64, 0u64, 0i32, self.lim, self.al])?;
            }
            ce(unsafe { cu::stream::synchronize(self.s) })?;
            out += &line("dense q|k|v, 16 rows: hgemv vs hgemm", cmp32(c1, c2, m_ * qkvd)?);
        }
        // MXFP4: any resident expert's gate_up (rows 2 x inter, cols hid), 16 rows, mode 0
        if let Some((&(le, ee), &(_, a))) = self.map.iter().next() {
            let n_ = 2 * inter;
            let (c1, c2, c3) = (tmp.alloc(m_ * n_ * 4)?, tmp.alloc(m_ * n_ * 4)?, tmp.alloc(m_ * n_ * 4)?);
            let w16 = tmp.alloc(n_ * hid * 2)?;
            let (gm, gv) = if self.nv { ("hgemm_nv", "hgemv_nv") } else { ("hgemm_mx", "hgemv_mx") };
            self.run(gm, (1, (n_ as u32).div_ceil(128)), 256, args![self.xn, hid as i32, 0u64, a[0], hid as i32, m_ as i32, n_ as i32, hid as i32, c1, n_ as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, self.lim, self.al])?;
            self.run(gv, ((n_ as u32).div_ceil(32), 1), 128, args![self.xn, hid as i32, 0u64, a[0], hid as i32, m_ as i32, n_ as i32, hid as i32, c2, n_ as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, self.lim, self.al])?;
            if self.nv {
                // NVFP4: the per-tensor scale is applied to the sums, so a dequantized fp16 copy is not the reference;
                // the reference is the fp32 kernel of the VRAM expert tier on the same fp16 inputs widened to fp32
                let xs = tmp.alloc(m_ * hid * 4)?;
                let mut h16 = vec![0u16; m_ * hid];
                ce(unsafe { cu::memcpy_dtoh_sync(&mut h16[..], self.xn) })?;
                let xf: Vec<f32> = h16.iter().map(|&x| cube_engine::kernels::f16_to_f32(x)).collect();
                ce(unsafe { cu::memcpy_htod_sync(xs, &xf[..]) })?;
                self.run("nvf_mv", ((n_ as u32).div_ceil(8), 1), 256, args![a[0], n_ as i32, hid as i32, xs, c3, m_ as i32])?;
                ce(unsafe { cu::stream::synchronize(self.s) })?;
                out += &line(&format!("expert ({le},{ee}) gate_up NVFP4, 16 rows: hgemv_nv vs hgemm_nv"), cmp32(c2, c1, m_ * n_)?);
                // fp32 sums in another order: a relative error, not bits
                let (mut x, mut y) = (vec![0f32; m_ * n_], vec![0f32; m_ * n_]);
                ce(unsafe { cu::memcpy_dtoh_sync(&mut x[..], c1) })?;
                ce(unsafe { cu::memcpy_dtoh_sync(&mut y[..], c3) })?;
                let (e2, n2) = x.iter().zip(&y).fold((0f64, 0f64), |a, (p, q)| (a.0 + ((p - q) as f64).powi(2), a.1 + (*q as f64).powi(2)));
                let rel = (e2 / n2.max(1e-30)).sqrt();
                out += &format!("SELFCHECK expert ({le},{ee}) gate_up NVFP4, 16 rows: hgemm_nv vs fp32 nvf_mv: rel L2 {rel:.2e} -> {}\n", if rel < 1e-5 { "close" } else { "FAR" });
            } else {
                self.run("mx_dequant", (((n_ * hid / 8) as u32).div_ceil(256), 1), 256, args![a[0], n_ as i32, hid as i32, w16, self.bad])?;
                self.run("hgemm", (1, (n_ as u32).div_ceil(128)), 256, args![self.xn, hid as i32, 0u64, w16, hid as i32, m_ as i32, n_ as i32, hid as i32, c3, n_ as i32, 0u64, 0i32, 0u64, 0u64, 0u64, 0i32, self.lim, self.al])?;
                ce(unsafe { cu::stream::synchronize(self.s) })?;
                out += &line(&format!("expert ({le},{ee}) gate_up, 16 rows: hgemm_mx vs mx_dequant + hgemm"), cmp32(c1, c3, m_ * n_)?);
                out += &line(&format!("expert ({le},{ee}) gate_up, 16 rows: hgemv_mx vs mx_dequant + hgemm"), cmp32(c2, c3, m_ * n_)?);
            }
        }
        // attention: q16 holds the last layer's Q of the last large pass's final sub-chunk (positions q0..q0+nc)
        let (q0, nc) = self.last_chunk;
        if nc >= 16 {
            let sl2 = (1.0 / 8.0 * std::f64::consts::LOG2_E) as f32;
            for l in [self.nl - 1, self.nl - 2] {
                let (kb, vb) = self.kv[l];
                let window = if self.sliding[l] { self.window } else { 0 };
                let sinks = self.rptr(l, self.lr.sinks);
                let (o1, o2) = (tmp.alloc(16 * qd * 2)?, tmp.alloc(qd * 2)?);
                let qa = self.q16 + ((nc - 16) * qd * 2) as u64;
                let p = q0 + nc - 1;
                self.run("fa_prefill", (nkv as u32, 1), 256, args![qa, 0u64, kb, vb, o1, 0u64, sinks, (q0 + nc - 16) as i32, 16i32, nh as i32, nkv as i32, window, sl2])?;
                let kbeg = if window > 0 { (p + 1).saturating_sub(window as usize) } else { 0 };
                let (s0, s1) = ((kbeg >> 6) / (SEG / 64), (p >> 6) / (SEG / 64));
                let nseg = s1 - s0 + 1;
                let ql = self.q16 + ((nc - 1) * qd * 2) as u64;
                self.run("fa_part", ((nseg * nkv) as u32, 1), 256, args![ql, kb, vb, self.pm, self.pl, self.po, p as i32, 1i32, nh as i32, nkv as i32, window, sl2, s0 as i32])?;
                self.run("fa_merge_k", (nh as u32, 1), 64, args![self.pm, self.pl, self.po, sinks, o2, nseg as i32, nh as i32])?;
                ce(unsafe { cu::stream::synchronize(self.s) })?;
                out += &line(&format!("attention layer {l} (window {window}), row {p}, {nseg} segments: fa_part + fa_merge_k vs fa_prefill"), cmp16(o1 + (15 * qd * 2) as u64, o2, qd)?);
            }
        } else {
            out += "SELFCHECK attention: no large pass yet\n";
        }
        drop(tmp);
        Ok(out)
    }

    /// After a pass (stream synchronized): add its per-layer stage times.
    fn profile_pass(&mut self, n: usize) -> Result<()> {
        let kind = usize::from(n >= STREAM_MIN);
        for l in 0..self.nl {
            for k in 0..NST {
                let (a, b) = (self.pev[l * (NST + 1) + k], self.pev[l * (NST + 1) + k + 1]);
                self.pf_ms[kind][k] += ce(unsafe { cu::event::elapsed(a, b) })? as f64;
            }
        }
        self.pf_pass[kind] += 1;
        self.pf_rows[kind] += n as u64;
        Ok(())
    }
}

fn qkvd_of(qd: usize, kvd: usize) -> usize {
    qd + 2 * kvd
}

impl LmDevice for GpuLm {
    fn forward(&mut self, emb: &[f32], pos: usize, n: usize, all: bool) -> Result<Vec<f32>> {
        let hid = self.hid;
        ensure!(emb.len() == n * hid && n > 0, "device forward: embedding rows");
        ensure!(pos + n <= self.ctx, "device forward: context full ({pos} + {n} > {})", self.ctx);
        ce(self.gpu.ctx.bind_to_thread())?;
        let t0 = Instant::now();
        // the first layers' experts start loading now (the embedding upload and layer 0's attention run meanwhile)
        self.sync_s()?;
        self.clock += 1;
        self.cur_kind = usize::from(n >= STREAM_MIN);
        if n >= STREAM_MIN {
            for t in 0..2.min(self.nl) {
                self.plan(t, (0..self.ne).collect(), &HashSet::new())?;
            }
        } else {
            let w = self.last_need[0].clone();
            self.plan(0, w, &HashSet::new())?;
        }
        self.wrap_ok = n < STREAM_MIN;
        self.tracing = n < STREAM_MIN && self.traced < self.trace;
        if self.tracing {
            self.traced += 1;
        }
        ce(unsafe { cu::memcpy_htod_async(self.h, emb, self.s) })?;
        for l in 0..self.nl {
            self.layer(l, pos, n)?;
        }
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        self.profile_pass(n)?;
        let out = if all {
            let mut o = vec![0f32; n * hid];
            ce(unsafe { cu::memcpy_dtoh_sync(&mut o[..], self.h) })?;
            o
        } else {
            let mut o = vec![0f32; hid];
            ce(unsafe { cu::memcpy_dtoh_sync(&mut o[..], self.h + ((n - 1) * hid * 4) as u64) })?;
            o
        };
        self.st_calls += 1;
        self.st_tokens += n as u64;
        self.st_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    fn selfcheck(&mut self) -> String {
        self.selfcheck_impl().unwrap_or_else(|e| format!("SELFCHECK error: {e:#}\n"))
    }

    fn logits(&mut self, xn: &[f32], n: usize, out: &mut [f32]) -> Result<bool> {
        if self.head == 0 {
            return Ok(false);
        }
        let (hid, vocab) = (self.hid, self.vocab);
        ensure!(xn.len() >= n * hid && out.len() >= n * vocab, "logits: buffers");
        ce(self.gpu.ctx.bind_to_thread())?;
        let mut v0 = 0;
        while v0 < n {
            let nv = 4.min(n - v0);
            ce(unsafe { cu::memcpy_htod_async(self.hx, &xn[v0 * hid..(v0 + nv) * hid], self.s) })?;
            self.run("head16", ((vocab as u32).div_ceil(8), 1), 256, args![self.head, vocab as i32, hid as i32, self.hx, self.hy, nv as i32])?;
            ce(unsafe { cu::stream::synchronize(self.s) })?;
            ce(unsafe { cu::memcpy_dtoh_sync(&mut out[v0 * vocab..(v0 + nv) * vocab], self.hy) })?;
            v0 += nv;
        }
        self.st_head += n as u64;
        Ok(true)
    }

    fn kv_rows(&self, l: usize, lo: usize, hi: usize, k: &mut [f32], v: &mut [f32]) -> Result<()> {
        ensure!(hi <= self.ctx && lo <= hi && l < self.nl, "kv_rows: range");
        let kvd = self.kvd;
        let n = (hi - lo) * kvd;
        ensure!(k.len() >= n && v.len() >= n, "kv_rows: buffers");
        ce(self.gpu.ctx.bind_to_thread())?;
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        let mut kh = vec![0u16; n];
        let mut vh = vec![0u16; n];
        ce(unsafe { cu::memcpy_dtoh_sync(&mut kh[..], self.kv[l].0 + (lo * kvd * 2) as u64) })?;
        ce(unsafe { cu::memcpy_dtoh_sync(&mut vh[..], self.kv[l].1 + (lo * kvd * 2) as u64) })?;
        for i in 0..n {
            k[i] = cube_engine::kernels::f16_to_f32(kh[i]);
            v[i] = cube_engine::kernels::f16_to_f32(vh[i]);
        }
        Ok(())
    }

    fn put_rows16(&mut self, l: usize, p0: usize, k: &[u16], v: &[u16]) -> Result<()> {
        let kvd = self.kvd;
        let n = k.len() / kvd;
        ensure!(v.len() == k.len() && p0 + n <= self.ctx, "put_rows16: range");
        ce(self.gpu.ctx.bind_to_thread())?;
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        ce(unsafe { cu::memcpy_htod_async(self.kv[l].0 + (p0 * kvd * 2) as u64, k, self.s) })?;
        ce(unsafe { cu::memcpy_htod_async(self.kv[l].1 + (p0 * kvd * 2) as u64, v, self.s) })?;
        ce(unsafe { cu::stream::synchronize(self.s) })?;
        Ok(())
    }

    fn describe(&self) -> String {
        let nres = self.dq.iter().filter(|x| x.0 != 0).count();
        format!(
            "device forward on {}: {} layers, K/V {} positions on the GPU, one pass per call (sub-chunks of {} rows), dense fp16-resident {}/{} layers, output layer {}, {} expert slots ({:.2} GB{}){}, {}, routing read back {}; {:.2} GB VRAM, driver reports {:.2} GB of {:.2} GB free after setup",
            self.gpu.name,
            self.nl,
            self.ctx,
            self.sub,
            nres,
            self.nl,
            if self.head != 0 { "on the GPU (fp16)" } else { "on the CPU" },
            self.slots.len(),
            (self.slots.len() * self.slot_bytes) as f64 / 1e9,
            match self.slots_auto {
                Some(b) => format!(", filling the {b} MB VRAM budget"),
                None => String::new(),
            },
            {
                // one decode token touches layers x top-k experts; with fewer slots than ~1.25x that, each token evicts
                // and re-uploads its own experts (17 Dec 2026, 32K: 72-86 slots -> 1,257 MB of uploads per token)
                let ws = self.nl * self.kk;
                if self.slots.len() * 4 < ws * 5 {
                    format!(" - WARNING: fewer slots than 1.25x the {ws} experts one decode token uses: decode will re-upload experts every token")
                } else {
                    String::new()
                }
            },
            match (self.direct.is_some(), self.hslots.len()) {
                (d, 0) => format!("no RAM expert cache{}", if d { ", NVMe-direct (unbuffered reads into pinned RAM)" } else { "" }),
                (d, n) => format!("pinned RAM expert cache {n} slots ({:.1} GB){}", (n * self.slot_bytes) as f64 / 1e9, if d { ", NVMe-direct reads" } else { "" }),
            },
            if self.rb_h.is_null() { "by copy (mapped memory unavailable)" } else { "through mapped pinned memory" },
            self.mem.bytes as f64 / 1e9,
            self.vfree.0 as f64 / 1e9,
            self.vfree.1 as f64 / 1e9
        )
    }

    fn stats(&mut self) -> String {
        let s = format!(
            "{} calls, {} tokens, {:.0} ms ({:.1} ms/token), expert loading on the critical path {:.0} ms (of it waiting for prefetches {:.0} ms) | experts: {} in VRAM, {} from RAM, {} read ({:.2} GB) | prefetched {} ({} used before eviction)",
            self.st_calls,
            self.st_tokens,
            self.st_ms,
            self.st_ms / self.st_tokens.max(1) as f64,
            self.st_load_ms,
            self.st_wait_ms,
            self.st_vram_hits,
            self.st_ram_hits,
            self.st_reads,
            self.st_read_bytes as f64 / 1e9,
            self.st_pref,
            self.st_pref_used
        );
        let mut s = s;
        let rms = self.st_read_ms_pf + self.st_read_ms_cp;
        if rms > 0.0 && self.st_read_bytes > 0 {
            s += &format!(
                " | drive: {:.2} GB in {:.0} ms of reading = {:.2} GB/s (prefetch reads {:.0} ms, critical-path reads {:.0} ms)",
                self.st_read_bytes as f64 / 1e9,
                rms,
                self.st_read_bytes as f64 / 1e6 / rms,
                self.st_read_ms_pf,
                self.st_read_ms_cp
            );
        }
        if self.st_pred_need > 0 {
            s += &format!(" | decode prediction: {}/{} needed experts predicted ({:.1}%)", self.st_pred_hit, self.st_pred_need, 100.0 * self.st_pred_hit as f64 / self.st_pred_need as f64);
            let rk: Vec<String> = (0..8).filter(|&r| self.st_rank[r].0 > 0).map(|r| format!("{} {:.1}% of {}", r + 1, 100.0 * self.st_rank[r].1 as f64 / self.st_rank[r].0 as f64, self.st_rank[r].0)).collect();
            s += &format!(", right by router rank: {}", rk.join(", "));
            if self.pred_cap < usize::MAX {
                s += &format!(" (ranks 1-{} prefetched)", self.pred_cap);
            }
        }
        for kind in [1usize, 0] {
            if self.pf_pass[kind] == 0 {
                continue;
            }
            let tot: f64 = self.pf_ms[kind].iter().sum();
            let per = if kind == 0 { self.pf_rows[kind] as f64 } else { 1.0 };
            let unit = if kind == 0 { "ms/token" } else { "ms" };
            let parts: Vec<String> = (0..NST).map(|k| format!("{} {:.1}", STAGES[k], self.pf_ms[kind][k] / per)).collect();
            let stall = self.pf_ms[kind][3] / per;
            let host = self.pf_host[kind] / per;
            s += &format!(
                "\n    GPU stages, {} ({} passes, {} rows): {} | total {:.1} {unit}\n      expert-load stall {:.1} = host (routing counts back, prefetch hand-over, misses read and queued, next prefetch planned) {:.1} + GPU-side (waits for prefetch copies, miss copies on the compute stream, sync latency) {:.1}",
                if kind == 0 { "small passes, per token" } else { "large passes, summed" },
                self.pf_pass[kind],
                self.pf_rows[kind],
                parts.join(", "),
                tot / per,
                stall,
                host,
                (stall - host).max(0.0)
            );
            let hb: Vec<String> = (0..HB).filter(|&k| self.hb[kind][k].abs() >= 0.05 * per).map(|k| format!("{} {:.1}", HB_NAMES[k], self.hb[kind][k] / per)).collect();
            s += &format!("\n      host part: {}", hb.join(", "));
            let (upf, ums) = (self.st_up[kind][0] as f64 / 1e6 / per, self.st_up[kind][1] as f64 / 1e6 / per);
            s += &format!("\n      uploads to VRAM: prefetch {:.1} + misses {:.1} = {:.1} MB{}", upf, ums, upf + ums, if kind == 0 { "/token" } else { "" });
            let (sm, sb) = self.st_span[kind];
            // only on a sample big enough to mean something (prefill jobs nearly always read the drive)
            if sm > 0.0 && sb >= 1_000_000_000 {
                let gbs = sb as f64 / 1e6 / sm;
                s += &format!(" | copy rate on drive-free prefetch jobs {:.2} GB/s ({:.0} MB in {:.0} ms) -> uploads take about {:.1} ms{}", gbs, sb as f64 / 1e6, sm, (upf + ums) / gbs, if kind == 0 { "/token" } else { "" });
            }
        }
        if self.st_head > 0 {
            s += &format!(" | output layer on the GPU: {} rows", self.st_head);
        }
        self.st_head = 0;
        self.pf_ms = [[0.0; NST]; 2];
        self.pf_host = [0.0; 2];
        self.hb = [[0.0; HB]; 2];
        self.hb_sync = 0.0;
        self.st_scopy = 0;
        self.st_up = [[0; 2]; 2];
        self.st_span = [(0.0, 0); 2];
        self.st_rank = [(0, 0); 8];
        self.pf_pass = [0; 2];
        self.pf_rows = [0; 2];
        self.st_pred_need = 0;
        self.st_pred_hit = 0;
        self.st_calls = 0;
        self.st_tokens = 0;
        self.st_ms = 0.0;
        self.st_load_ms = 0.0;
        self.st_vram_hits = 0;
        self.st_ram_hits = 0;
        self.st_reads = 0;
        self.st_read_bytes = 0;
        self.st_read_ms_pf = 0.0;
        self.st_read_ms_cp = 0.0;
        self.st_pref = 0;
        self.st_pref_used = 0;
        self.st_wait_ms = 0.0;
        s
    }
}

/// Attach a `GpuLm` to `e` (empty, gpt-oss): every forward then runs on the device.
pub fn attach_lm(e: &mut cube_engine::Engine, slots_mb: usize, host_mb: usize, io_threads: usize, chunk: usize, vram_mb: usize, direct: bool) -> Result<String> {
    let d = GpuLm::open(e, slots_mb, host_mb, io_threads, chunk, vram_mb, direct)?;
    let s = d.describe();
    e.attach_lm(Box::new(d))?;
    Ok(s)
}
