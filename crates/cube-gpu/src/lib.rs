//! The GPU engine (CUDA via cudarc): weights stay compressed in VRAM and are decoded inside every matvec — the port of the C
//! harness's gpu_engine.cu. Two uses:
//!
//! * [`GpuDense`] as a [`Backend`]: the whole dense model in VRAM (GPU-resident mode).
//! * [`GpuDense`] as a [`LayerPrefix`]: layers `[0, n)` in VRAM, the CPU engine runs the rest (split mode).
//!
//! The kernels (kernels.cu) are compiled to PTX by nvcc at build time when it is installed, otherwise by NVRTC the first time
//! the GPU is used. The CUDA driver and NVRTC are loaded at run time, so the program runs on machines without CUDA (the GPU
//! is then simply not offered). fp32 throughout; sums run in a different order than on the CPU, so logits agree to ~1e-5,
//! not bit for bit.

use anyhow::{anyhow, bail, ensure, Context, Result};
use cube_engine::backend::{Backend, LayerPrefix};
use cube_engine::model::{rope_tables, Timing};
use cube_vault::meta::{Arch, ModelMeta};
use cube_vault::{stream, Codec, Vault};
use cudarc::driver::result as cu;
use cudarc::driver::sys::{CUdeviceptr, CUfunction, CUmodule};
use cudarc::driver::CudaContext;
use std::ffi::{c_void, CString};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const NBMAX: usize = 16;
const KERNELS: &str = include_str!("kernels.cu");
const PTX_BUILT: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

/// The CUDA device, if this machine has one and its driver loads.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub name: String,
    pub cc: (i32, i32),
}

static GPU: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();

/// The first CUDA device (None when there is no NVIDIA driver / device). Probed once.
pub fn gpu() -> Option<Arc<Gpu>> {
    GPU.get_or_init(|| {
        // no NVIDIA driver library: no GPU (checked first so nothing panics)
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return None;
        }
        let r = std::panic::catch_unwind(|| -> Result<Gpu> {
            let ctx = CudaContext::new(0).map_err(|e| anyhow!("{e:?}"))?;
            Ok(Gpu { name: ctx.name().unwrap_or_default(), cc: ctx.compute_capability().unwrap_or((0, 0)), ctx })
        });
        match r {
            Ok(Ok(g)) => Some(Arc::new(g)),
            _ => None,
        }
    })
    .clone()
}

/// (free, total) bytes of VRAM.
pub fn vram() -> Option<(usize, usize)> {
    let g = gpu()?;
    g.ctx.bind_to_thread().ok()?;
    cu::mem_get_info().ok()
}

struct Kernels {
    _module: CUmodule,
    f: std::collections::HashMap<&'static str, CUfunction>,
}
unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

const NAMES: [&str; 66] = [
    "mvb_huff1", "mvb_huff4", "mvb_huff16", "embed_huff", "mvb_rans1", "mvb_rans4", "mvb_rans16", "embed_rans", "rms", "rope", "attn", "silu_mul", "mxf4", "act_gptoss", "add_bias", "patch_dot", "patch_axpy", "attn_list", "unpack_huff", "mvb_dense32", "mvb_tile", "tile64r32", "tile64r64", "tile32r64", "tile16r64",
    "kv_keel64_v2", "kv_keel64_v4", "kv_f16_64", "kv_reduce64", "kv_prefill64", "kv_keelp64_v2", "kv_keelp64_v4",
    "hgemm", "fa_prefill", "rms_h", "qkv_rope", "router_topk", "moe_count", "moe_place", "mx_dequant", "unpack_huff_n", "unpack_rans_n", "fa_prefill_x", "act_split",
    "hgemm_mx", "hgemv", "hgemv_mx", "fa_part", "fa_merge_k", "head16", "kv_keelb64_v2", "kv_keelb64_v4", "cp_i32",
    "mvb_nvf1", "mvb_nvf4", "mvb_nvf16", "mvb_f8_1", "mvb_f8_4", "mvb_f8_16", "embed_nvf", "embed_f8", "unpack_nvf_n", "unpack_f8_n", "nvf_mv", "hgemm_nv", "hgemv_nv",
];

/// tokens per product at which the matrix offload decodes a huffman4 matrix once into bf16 and multiplies all tokens
/// against it (prompts); tree passes (<= 32 nodes) and decoding keep the fused kernel. Both give the same bits.
const DENSE_MIN: usize = 33;

/// keys per token the `attn_list` kernel holds (its scores live in 32 KB of shared memory)
const ATT_MAXK: usize = 8192;

static KER: OnceLock<std::result::Result<Arc<Kernels>, String>> = OnceLock::new();

/// PTX of kernels.cu: built by nvcc at compile time, else compiled now by NVRTC.
fn ptx(cc: (i32, i32)) -> Result<String> {
    if !PTX_BUILT.trim().is_empty() {
        return Ok(PTX_BUILT.to_string());
    }
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        bail!("the GPU kernels need NVRTC (nvrtc64_*.dll from the CUDA toolkit) on PATH, or a build with nvcc");
    }
    let arch: &'static str = match cc.0 * 10 + cc.1 {
        x if x >= 90 => "compute_90",
        x if x >= 89 => "compute_89",
        x if x >= 86 => "compute_86",
        x if x >= 80 => "compute_80",
        x if x >= 75 => "compute_75",
        x if x >= 70 => "compute_70",
        _ => "compute_61",
    };
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), fmad: Some(true), options: vec!["--std=c++14".into(), "-default-device".into()], ..Default::default() };
    let p = cudarc::nvrtc::compile_ptx_with_opts(KERNELS, opts).map_err(|e| anyhow!("NVRTC could not compile the GPU kernels (is the CUDA toolkit's nvrtc on PATH?): {e:?}"))?;
    Ok(p.to_src())
}

fn kernels(g: &Gpu) -> Result<Arc<Kernels>> {
    KER.get_or_init(|| {
        (|| -> Result<Arc<Kernels>> {
            g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
            let src = CString::new(ptx(g.cc)?)?;
            let module = unsafe { cu::module::load_data(src.as_ptr() as *const c_void) }.map_err(|e| anyhow!("loading the GPU kernels: {e:?}"))?;
            let mut f = std::collections::HashMap::new();
            for n in NAMES {
                let h = unsafe { cu::module::get_function(module, CString::new(n)?) }.map_err(|e| anyhow!("kernel {n}: {e:?}"))?;
                f.insert(n, h);
            }
            Ok(Arc::new(Kernels { _module: module, f }))
        })()
        .map_err(|e| format!("{e:#}"))
    })
    .clone()
    .map_err(|e| anyhow!(e))
}

/// A matrix in VRAM (device addresses of its parts).
#[derive(Clone, Copy, Debug, Default)]
struct DMat {
    es: u64,
    off: u64,
    sm: u64,
    /// huffman4: 4096 x u16 decode table; rans4: 4096 x u32 slot table
    tab: u64,
    rows: i32,
    cols: i32,
    /// rans4 rows per chain block (0 = huffman4); R_NVF / R_F8: an NVF4 / F8E4 blob kept as released (`es` = its address)
    r: i32,
}

/// `DMat::r` of an NVFP4 matrix (NVF4 blob: codes, FP8 block scales and the per-tensor scale, read in place)
const R_NVF: i32 = -1;
/// `DMat::r` of an FP8 matrix (F8E4 blob)
const R_F8: i32 = -2;

/// Owner of every device allocation of one model.
struct Mem {
    ptrs: Vec<CUdeviceptr>,
    bytes: u64,
}
impl Mem {
    fn alloc(&mut self, n: usize) -> Result<u64> {
        let p = unsafe { cu::malloc_sync(n.max(4)) }.map_err(|e| anyhow!("VRAM allocation of {:.0} MB failed: {e:?}", n as f64 / 1e6))?;
        unsafe { cu::memset_d8_sync(p, 0, n.max(4)) }.map_err(|e| anyhow!("{e:?}"))?;
        self.ptrs.push(p);
        self.bytes += n as u64;
        Ok(p)
    }
    fn upload<T>(&mut self, v: &[T]) -> Result<u64> {
        let p = self.alloc(std::mem::size_of_val(v))?;
        if !v.is_empty() {
            unsafe { cu::memcpy_htod_sync(p, v) }.map_err(|e| anyhow!("{e:?}"))?;
        }
        Ok(p)
    }
}
impl Drop for Mem {
    fn drop(&mut self) {
        for p in self.ptrs.drain(..) {
            unsafe {
                let _ = cu::free_sync(p);
            }
        }
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Decode table bytes (16 KB at most: rans4 4096 x u32, huffman4 4096 x u16).
const TAB_MAX: u64 = 16384;

/// One compressed matrix (sub-blob `b`, at device address `dev`): its device layout (`tab` left 0) and decode table bytes.
fn mat_layout(b: &[u8], dev: u64, codec: Codec) -> Result<(DMat, Vec<u8>)> {
    // as released (NVFP4 / FP8): the kernels read the blob itself; a 4-byte placeholder for the table
    if cube_vault::nvf4::is_nvf4(b) || cube_vault::fp8::is_f8(b) {
        let nv = cube_vault::nvf4::is_nvf4(b);
        let (rows, cols) = if nv {
            let m = cube_vault::nvf4::Nvf4::parse(b)?;
            (m.rows, m.cols)
        } else {
            let m = cube_vault::fp8::F8::parse(b)?;
            (m.rows, m.cols)
        };
        return Ok((DMat { es: dev, off: 0, sm: 0, tab: 0, rows: rows as i32, cols: cols as i32, r: if nv { R_NVF } else { R_F8 } }, vec![0u8; 4]));
    }
    let rows = u32_at(b, 0) as usize;
    let cols = u32_at(b, 4) as usize;
    Ok(match codec {
        Codec::Huff4 => {
            let no4 = 4 * rows + 1;
            let p_off = 264usize;
            let p_es = p_off + 4 * no4;
            let es_len = u32_at(b, p_off + 4 * (no4 - 1)) as usize;
            let p_sm = p_es + es_len + 8;
            let mut len = [0u8; 256];
            len.copy_from_slice(&b[8..264]);
            let lut = cube_vault::huff4::build_lut(&len);
            (DMat { es: dev + p_es as u64, off: dev + p_off as u64, sm: dev + p_sm as u64, tab: 0, rows: rows as i32, cols: cols as i32, r: 0 }, lut.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        Codec::Rans4 => {
            let r = b[9] as usize;
            ensure!(b[8] == 12 && r >= 1, "unsupported rans4 parameters (the GPU engine needs M = 2^12)");
            let nblk = rows.div_ceil(r);
            let p_off = 524usize;
            let p_cs = p_off + 4 * (4 * nblk + 1);
            let cs_len = u32_at(b, p_off + 4 * (4 * nblk)) as usize;
            let p_sm = p_cs + cs_len + 8;
            let mut freq = [0u32; 256];
            for s in 0..256 {
                freq[s] = u16::from_le_bytes([b[12 + 2 * s], b[13 + 2 * s]]) as u32;
            }
            ensure!(freq.iter().sum::<u32>() == 4096, "bad rans4 frequency table");
            let t = cube_engine::kernels::rans_tab(&freq);
            (DMat { es: dev + p_cs as u64, off: dev + p_off as u64, sm: dev + p_sm as u64, tab: 0, rows: rows as i32, cols: cols as i32, r: r as i32 }, t.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
    })
}

/// Upload one stream (layer / embedding / lm_head) and describe its matrices.
fn upload_stream(mem: &mut Mem, v: &Vault, si: usize, codec: Codec) -> Result<Vec<DMat>> {
    let host = v.read_stream(si)?;
    let subs = stream::sub_blobs(&host)?;
    let base = mem.upload(&host)?;
    let mut out = Vec::new();
    for (i, b) in subs.iter().enumerate() {
        let o = stream::sub_offset(&host, i);
        let (mut d, tab) = mat_layout(b, base + o, codec).with_context(|| format!("stream {si}"))?;
        d.tab = mem.upload(&tab)?;
        out.push(d);
    }
    Ok(out)
}

/// A dense decoder in VRAM: all layers (+ embedding and lm_head) for GPU-resident mode, or the first `n` layers for split mode.
pub struct GpuDense {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    mem: Mem,
    pub m: ModelMeta,
    layers: Vec<Vec<DMat>>,
    emb: Option<DMat>,
    lm: Option<DMat>,
    res: u64,
    fnrm: u64,
    cs: u64,
    sn: u64,
    h: u64,
    xn: u64,
    q: u64,
    kb: u64,
    vb: u64,
    att: u64,
    g: u64,
    u: u64,
    lg: u64,
    kc: u64,
    vc: u64,
    scr: u64,
    ctx: usize,
    pub pos: usize,
    logits: Vec<f32>,
    all_logits: Vec<f32>,
    dump: Option<Vec<f32>>,
    abort: Arc<AtomicBool>,
    timing: Timing,
    /// rank-1 weight patches in VRAM: (layer, matrix, u, w, out_dim, in_dim), and the per-token dot products
    patches: Vec<(usize, usize, u64, u64, usize, usize)>,
    pdot: u64,
}

// all device state is owned by this struct and used from one thread at a time (the session's)
unsafe impl Send for GpuDense {}

/// Bytes of VRAM a dense model needs (weights + tables + KV + work buffers) for `layers` layers (None = whole model).
pub fn vram_needed(v: &Vault, ctx: usize, layers: Option<usize>) -> u64 {
    let m = v.meta();
    let nl = layers.unwrap_or(m.layers).min(m.layers);
    let mut b: u64 = (0..nl).map(|l| v.stream(l).padded).sum();
    if layers.is_none() {
        b += v.stream(m.embed_stream).padded;
        if m.lm_head_stream != m.embed_stream {
            b += v.stream(m.lm_head_stream).padded;
        }
        b += m.vocab as u64 * 4 * NBMAX as u64;
    }
    let tabs = (nl as u64 + 2) * 7 * 16384;
    let kvd = (m.kv_heads * m.head_dim) as u64;
    let kv = 2 * nl as u64 * ctx as u64 * kvd * 4;
    let bufs = 4 * NBMAX as u64 * (3 * m.hidden as u64 + 2 * (m.heads * m.head_dim) as u64 + 2 * kvd + 2 * m.inter as u64) + 4 * (m.heads * ctx) as u64;
    b + tabs + kv + bufs + (m.layers * m.layer_resident.len + m.hidden) as u64 * 4 + 2 * (ctx * m.head_dim / 2) as u64 * 4
}

macro_rules! args {
    ($($x:expr),* $(,)?) => {{
        let v: Vec<Box<dyn std::any::Any>> = vec![$(Box::new($x)),*];
        v
    }};
}

/// Launch `name` on the current context; arguments are u64 device pointers, i32 or f32 values (see `args!`).
fn launch_k(k: &Kernels, name: &str, grid: u32, block: u32, a: Vec<Box<dyn std::any::Any>>) -> Result<()> {
    let f = *k.f.get(name).context("kernel")?;
    // kernel parameters: pointers to each argument's value
    let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(a.len());
    let mut a = a;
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
    unsafe { cu::launch_kernel(f, (grid.max(1), 1, 1), (block, 1, 1), 0, std::ptr::null_mut(), &mut ptrs) }.map_err(|e| anyhow!("kernel {name}: {e:?}"))
}

/// Y (n x rows) (+)= X (n x cols) W^T + bias, n <= NBMAX
fn mvb_k(k: &Kernels, w: &DMat, x: u64, y: u64, bias: u64, acc: bool, n: usize) -> Result<()> {
    let nb = if n == 1 { 1 } else if n <= 4 { 4 } else { 16 };
    if w.r == R_NVF {
        launch_k(k, &format!("mvb_nvf{nb}"), (w.rows as u32).div_ceil(16), 64, args![w.es, w.rows, w.cols, x, y, bias, i32::from(acc), n as i32])
    } else if w.r == R_F8 {
        launch_k(k, &format!("mvb_f8_{nb}"), (w.rows as u32).div_ceil(16), 64, args![w.es, w.rows, w.cols, x, y, bias, i32::from(acc), n as i32])
    } else if w.r > 0 {
        let chains = 4 * ((w.rows + w.r - 1) / w.r) as u32;
        launch_k(k, &format!("mvb_rans{nb}"), chains.div_ceil(128), 128, args![w.es, w.off, w.sm, w.tab, w.rows, w.cols, w.r, x, y, bias, i32::from(acc), n as i32])
    } else {
        launch_k(k, &format!("mvb_huff{nb}"), (w.rows as u32).div_ceil(16), 64, args![w.es, w.off, w.sm, w.tab, w.rows, w.cols, x, y, bias, i32::from(acc), n as i32])
    }
}


/// The kernel that decodes matrix `d` into `dst` (natural layout, fp16 - inexact values counted in `bad` - or fp32 when
/// `f32o`): (name, grid, block, arguments). NVF4 / F8E4 fold their per-tensor / row scale into every weight.
pub(crate) fn unpack_launch(d: &DMat, dst: u64, f32o: i32, bad: u64) -> (&'static str, (u32, u32), u32, Vec<Box<dyn std::any::Any>>) {
    let n = d.rows as u64 * d.cols as u64;
    match d.r {
        R_NVF => ("unpack_nvf_n", ((n / 16).div_ceil(256) as u32, 1), 256, args![d.es, d.rows, d.cols, dst, f32o, bad]),
        R_F8 => ("unpack_f8_n", (n.div_ceil(256) as u32, 1), 256, args![d.es, d.rows, d.cols, dst, f32o, bad]),
        r if r > 0 => {
            let chains = 4 * ((d.rows + d.r - 1) / d.r) as u32;
            ("unpack_rans_n", (chains.div_ceil(128), 1), 128, args![d.es, d.off, d.sm, d.tab, d.rows, d.cols, d.r, dst, f32o, bad])
        }
        _ => ("unpack_huff_n", ((d.rows as u32).div_ceil(16), 1), 64, args![d.es, d.off, d.sm, d.tab, d.rows, d.cols, dst, f32o, bad]),
    }
}

/// Whether expert sub-blobs `g` (gate_up) and `d` (down) are gpt-oss expert matrices the GPU kernels take: MXFP4 / MXF2
/// (as released) or NVFP4 (NVF4), both the same kind. Returns true for NVFP4.
pub(crate) fn gptoss_expert_kind(g: &[u8], d: &[u8]) -> Result<bool> {
    let nv = cube_vault::nvf4::is_nvf4(g);
    ensure!((nv && cube_vault::nvf4::is_nvf4(d)) || (g.starts_with(b"MXF") && d.starts_with(b"MXF")), "not a gpt-oss MXFP4 / NVFP4 expert stream");
    Ok(nv)
}

impl GpuDense {
    /// `layers`: None = the whole model (embedding, all layers, lm_head); Some(n) = only layers [0, n).
    pub fn open(v: &Vault, ctx: usize, layers: Option<usize>) -> Result<GpuDense> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        let m = v.meta().clone();
        ensure!(m.level.is_none(), "size-level vaults ({}) have no GPU kernels yet", m.level.as_deref().unwrap_or(""));
        ensure!(m.arch == Arch::Dense, "the GPU engine runs dense decoders (this vault is {:?})", m.arch);
        ensure!(m.head_dim % 2 == 0 && m.head_dim <= 256, "unsupported head_dim {}", m.head_dim);
        let nl = layers.unwrap_or(m.layers).min(m.layers);
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let mut ls = Vec::with_capacity(nl);
        for l in 0..nl {
            let mats = upload_stream(&mut mem, v, l, m.codec)?;
            ensure!(mats.len() == 7, "layer {l} has {} matrices, the GPU engine needs 7", mats.len());
            ls.push(mats);
        }
        let (emb, lm) = if layers.is_none() {
            let e = upload_stream(&mut mem, v, m.embed_stream, m.codec)?[0];
            let l = if m.lm_head_stream == m.embed_stream { e } else { upload_stream(&mut mem, v, m.lm_head_stream, m.codec)?[0] };
            (Some(e), Some(l))
        } else {
            (None, None)
        };
        let res = mem.upload(v.resident())?;
        let fnrm = res + (m.layers * m.layer_resident.len * 4) as u64;
        let (cs, sn) = rope_tables(&m, &v.manifest.rope_inv, ctx)?;
        let csd = mem.upload(&cs)?;
        let snd = mem.upload(&sn)?;
        let (hid, qd, kvd) = (m.hidden, m.heads * m.head_dim, m.kv_heads * m.head_dim);
        let f = |n: usize| n * 4;
        let h = mem.alloc(f(NBMAX * hid))?;
        let xn = mem.alloc(f(NBMAX * hid))?;
        let q = mem.alloc(f(NBMAX * qd))?;
        let kb = mem.alloc(f(NBMAX * kvd))?;
        let vb = mem.alloc(f(NBMAX * kvd))?;
        let att = mem.alloc(f(NBMAX * qd))?;
        let gg = mem.alloc(f(NBMAX * m.inter))?;
        let u = mem.alloc(f(NBMAX * m.inter))?;
        let lg = if layers.is_none() { mem.alloc(f(NBMAX * m.vocab))? } else { 0 };
        let kc = mem.alloc(f(nl * ctx * kvd))?;
        let vc = mem.alloc(f(nl * ctx * kvd))?;
        let scr = mem.alloc(f(m.heads * ctx))?;
        Ok(GpuDense {
            gpu: g,
            k,
            mem,
            logits: vec![0.0; m.vocab],
            all_logits: Vec::new(),
            layers: ls,
            emb,
            lm,
            res,
            fnrm,
            cs: csd,
            sn: snd,
            h,
            xn,
            q,
            kb,
            vb,
            att,
            g: gg,
            u,
            lg,
            kc,
            vc,
            scr,
            ctx,
            pos: 0,
            dump: None,
            abort: Arc::new(AtomicBool::new(false)),
            timing: Timing::default(),
            patches: Vec::new(),
            pdot: 0,
            m,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.mem.bytes
    }
    pub fn device_name(&self) -> String {
        self.gpu.name.clone()
    }

    fn launch(&self, name: &str, grid: u32, block: u32, a: Vec<Box<dyn std::any::Any>>) -> Result<()> {
        launch_k(&self.k, name, grid, block, a)
    }

    /// Y (n x rows) (+)= X (n x cols) W^T + bias
    fn mvb(&self, w: &DMat, x: u64, y: u64, bias: u64, acc: bool, n: usize) -> Result<()> {
        mvb_k(&self.k, w, x, y, bias, acc, n)
    }

    /// Apply rank-1 weight patches (the same file as the CPU engine) in the layers this GPU runs.
    pub fn attach_patches(&mut self, p: &cube_engine::patch::Patches) -> Result<()> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        if self.pdot == 0 && !p.is_empty() {
            self.pdot = self.mem.alloc(4 * NBMAX)?;
        }
        for x in &p.list {
            let u = self.mem.upload(&x.u)?;
            let w = self.mem.upload(&x.w)?;
            self.patches.push((x.l, x.k, u, w, x.u.len(), x.w.len()));
        }
        Ok(())
    }

    /// Y -= u (w . X) for the patches of (l, k); Y may be the residual H (o / down accumulate into it)
    fn patch(&self, l: usize, k: usize, x: u64, y: u64, n: usize) -> Result<()> {
        for &(_, _, u, w, od, id) in self.patches.iter().filter(|p| p.0 == l && p.1 == k) {
            self.launch("patch_dot", n as u32, 256, args![w, x, self.pdot, id as i32])?;
            self.launch("patch_axpy", ((n * od) as u32).div_ceil(256), 256, args![u, self.pdot, y, od as i32, n as i32])?;
        }
        Ok(())
    }

    fn rl(&self, l: usize, o: Option<usize>) -> u64 {
        o.map_or(0, |o| self.res + ((l * self.m.layer_resident.len + o) * 4) as u64)
    }

    /// n tokens (n <= 16) at positions pos0.. through layer l; H holds n rows
    fn layer(&self, l: usize, pos0: usize, n: usize) -> Result<()> {
        let m = &self.m;
        let (hid, nh, nkv, hd) = (m.hidden, m.heads, m.kv_heads, m.head_dim);
        let (qd, kvd, inter, half) = (nh * hd, nkv * hd, m.inter, hd / 2);
        let eps = m.rms_eps as f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let lr = &m.layer_resident;
        let s = &self.layers[l];
        self.launch("rms", n as u32, 256, args![self.h, self.rl(l, Some(lr.ln_in)), self.xn, hid as i32, eps])?;
        self.mvb(&s[0], self.xn, self.q, self.rl(l, lr.bq), false, n)?;
        self.mvb(&s[1], self.xn, self.kb, self.rl(l, lr.bk), false, n)?;
        self.mvb(&s[2], self.xn, self.vb, self.rl(l, lr.bv), false, n)?;
        if !self.patches.is_empty() {
            self.patch(l, 0, self.xn, self.q, n)?;
            self.patch(l, 1, self.xn, self.kb, n)?;
            self.patch(l, 2, self.xn, self.vb, n)?;
        }
        if lr.q_norm.is_some() {
            self.launch("rms", (n * nh) as u32, 128, args![self.q, self.rl(l, lr.q_norm), self.q, hd as i32, eps])?;
        }
        if lr.k_norm.is_some() {
            self.launch("rms", (n * nkv) as u32, 128, args![self.kb, self.rl(l, lr.k_norm), self.kb, hd as i32, eps])?;
        }
        let lkv = (l * self.ctx * kvd * 4) as u64;
        for t in 0..n {
            let p = pos0 + t;
            let slot = ((l * self.ctx + p) * kvd * 4) as u64;
            self.launch(
                "rope",
                (nh + nkv) as u32,
                64,
                args![self.q + (t * qd * 4) as u64, self.kb + (t * kvd * 4) as u64, self.vb + (t * kvd * 4) as u64, self.kc + slot, self.vc + slot, self.cs + (p * half * 4) as u64, self.sn + (p * half * 4) as u64, nh as i32, hd as i32],
            )?;
        }
        for t in 0..n {
            let p = pos0 + t;
            self.launch("attn", nh as u32, 128, args![self.q + (t * qd * 4) as u64, self.kc + lkv, self.vc + lkv, self.att + (t * qd * 4) as u64, self.scr, nh as i32, nkv as i32, hd as i32, (p + 1) as i32, scale])?;
        }
        self.mvb(&s[3], self.att, self.h, self.rl(l, lr.bo), true, n)?;
        self.patch(l, 3, self.att, self.h, n)?;
        self.launch("rms", n as u32, 256, args![self.h, self.rl(l, Some(lr.ln_post)), self.xn, hid as i32, eps])?;
        self.mvb(&s[4], self.xn, self.g, self.rl(l, lr.bg), false, n)?;
        self.mvb(&s[5], self.xn, self.u, self.rl(l, lr.bu), false, n)?;
        self.patch(l, 4, self.xn, self.g, n)?;
        self.patch(l, 5, self.xn, self.u, n)?;
        self.launch("silu_mul", ((n * inter) as u32).div_ceil(256), 256, args![self.g, self.u, (n * inter) as i32])?;
        self.mvb(&s[6], self.g, self.h, self.rl(l, lr.bd), true, n)?;
        self.patch(l, 6, self.g, self.h, n)
    }

    fn sync(&self) -> Result<()> {
        cu::ctx::synchronize().map_err(|e| anyhow!("GPU error: {e:?}"))
    }

    fn last_hidden(&self, n: usize) -> Result<Vec<f32>> {
        let hid = self.m.hidden;
        let mut v = vec![0f32; hid];
        unsafe { cu::memcpy_dtoh_sync(&mut v, self.h + ((n - 1) * hid * 4) as u64) }.map_err(|e| anyhow!("{e:?}"))?;
        Ok(v)
    }
}

impl Backend for GpuDense {
    fn forward(&mut self, tok: &[u32], logits: u8, dump: bool) -> Result<()> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let (emb, lm) = (self.emb.context("layer-prefix GPU model has no embedding")?, self.lm.unwrap());
        ensure!(self.pos + tok.len() <= self.ctx, "context full ({} + {} > {})", self.pos, tok.len(), self.ctx);
        let t0 = Instant::now();
        let (hid, vocab) = (self.m.hidden, self.m.vocab);
        let mut dumps = if dump { Some(Vec::new()) } else { None };
        if logits == 2 {
            self.all_logits.clear();
        }
        let mut i = 0;
        while i < tok.len() {
            let n = (tok.len() - i).min(NBMAX);
            for t in 0..n {
                let out = self.h + (t * hid * 4) as u64;
                let x = tok[i + t] as i32;
                ensure!((x as usize) < emb.rows as usize, "token id {x} out of range");
                if emb.r == R_NVF {
                    self.launch("embed_nvf", 1, 128, args![emb.es, emb.cols, x, out])?;
                } else if emb.r == R_F8 {
                    self.launch("embed_f8", 1, 128, args![emb.es, emb.cols, x, out])?;
                } else if emb.r > 0 {
                    self.launch("embed_rans", 1, 4, args![emb.es, emb.off, emb.sm, emb.tab, emb.cols, emb.r, x, out])?;
                } else {
                    self.launch("embed_huff", 1, 4, args![emb.es, emb.off, emb.sm, emb.tab, emb.cols, x, out])?;
                }
            }
            let last_chunk = i + n == tok.len();
            for l in 0..self.layers.len() {
                self.layer(l, self.pos, n)?;
                if last_chunk {
                    if let Some(d) = dumps.as_mut() {
                        d.extend(self.last_hidden(n)?);
                    }
                }
            }
            self.pos += n;
            if logits == 2 {
                self.launch("rms", n as u32, 256, args![self.h, self.fnrm, self.xn, hid as i32, self.m.rms_eps as f32])?;
                self.mvb(&lm, self.xn, self.lg, 0, false, n)?;
                let mut v = vec![0f32; n * vocab];
                unsafe { cu::memcpy_dtoh_sync(&mut v, self.lg) }.map_err(|e| anyhow!("{e:?}"))?;
                self.all_logits.extend(v);
            } else if logits == 1 && last_chunk {
                self.launch("rms", 1, 256, args![self.h + ((n - 1) * hid * 4) as u64, self.fnrm, self.xn, hid as i32, self.m.rms_eps as f32])?;
                self.mvb(&lm, self.xn, self.lg, 0, false, 1)?;
                unsafe { cu::memcpy_dtoh_sync(&mut self.logits, self.lg) }.map_err(|e| anyhow!("{e:?}"))?;
            }
            i += n;
        }
        if logits == 2 {
            let n = tok.len();
            self.logits.copy_from_slice(&self.all_logits[(n - 1) * vocab..n * vocab]);
        }
        self.sync()?;
        self.dump = dumps;
        self.timing = Timing { comp_ms: t0.elapsed().as_secs_f64() * 1e3, ..Default::default() };
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn all_logits(&self) -> &[f32] {
        &self.all_logits
    }
    fn dump_hidden(&self) -> Option<&[f32]> {
        self.dump.as_deref()
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn set_pos(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "setpos {p} beyond position {}", self.pos);
        self.pos = p;
        Ok(())
    }
    fn reset(&mut self) {
        self.pos = 0;
    }
    fn kv_tag(&self) -> Option<String> {
        (self.emb.is_some() && self.patches.is_empty()).then(|| format!("CKV1|f32|gpu-dense:{}", self.gpu.name))
    }
    fn save_kv(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        ensure!(Backend::kv_tag(self).is_some(), "this GPU model's KV cache cannot be saved");
        let n = tokens.len();
        ensure!(n <= self.pos, "save_kv: {n} tokens but the cache holds {}", self.pos);
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let kvd = self.m.kv_heads * self.m.head_dim;
        let mut buf = vec![0f32; n * kvd];
        cube_engine::model::write_kv_file(path, tokens, self.m.layers, kvd, false, &mut |l, w| {
            for base in [self.kc, self.vc] {
                unsafe { cu::memcpy_dtoh_sync(&mut buf, base + (l * self.ctx * kvd * 4) as u64) }.map_err(|e| anyhow!("{e:?}"))?;
                w.write_all(cube_engine::model::as_bytes(&buf))?;
            }
            Ok(())
        })
    }
    fn load_kv(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        ensure!(Backend::kv_tag(self).is_some(), "this GPU model's KV cache cannot be loaded");
        let n = tokens.len();
        ensure!(n < self.ctx, "cached prompt of {n} tokens does not fit the context {}", self.ctx);
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let kvd = self.m.kv_heads * self.m.head_dim;
        let mut buf = vec![0f32; n * kvd];
        self.pos = 0;
        let (kc, vc, ctx) = (self.kc, self.vc, self.ctx);
        cube_engine::model::read_kv_file(path, tokens, self.m.layers, kvd, false, &mut |l, r| {
            for base in [kc, vc] {
                r.read_exact(cube_engine::model::as_bytes_mut(&mut buf))?;
                unsafe { cu::memcpy_htod_sync(base + (l * ctx * kvd * 4) as u64, &buf) }.map_err(|e| anyhow!("{e:?}"))?;
            }
            Ok(())
        })?;
        self.pos = n;
        Ok(())
    }
    fn ctx(&self) -> usize {
        self.ctx
    }
    fn batch(&self) -> usize {
        NBMAX * 8
    }
    fn abort_flag(&self) -> Arc<AtomicBool> {
        self.abort.clone()
    }
    fn timing(&self) -> Timing {
        self.timing.clone()
    }
    fn pinned_bytes(&self) -> u64 {
        self.mem.bytes
    }
    fn meta(&self) -> &ModelMeta {
        &self.m
    }
}

impl LayerPrefix for GpuDense {
    fn layers(&self) -> usize {
        self.layers.len()
    }
    fn run(&mut self, h: &mut [f32], n: usize, pos0: usize, dump: Option<&mut Vec<f32>>) -> Result<()> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let hid = self.m.hidden;
        ensure!(pos0 + n <= self.ctx, "position {} exceeds ctx {}", pos0 + n, self.ctx);
        let mut dump = dump;
        let mut i = 0;
        while i < n {
            let m = (n - i).min(NBMAX);
            unsafe { cu::memcpy_htod_sync(self.h, &h[i * hid..(i + m) * hid]) }.map_err(|e| anyhow!("{e:?}"))?;
            let last = i + m == n;
            for l in 0..self.layers.len() {
                self.layer(l, pos0 + i, m)?;
                if last {
                    if let Some(d) = dump.as_mut() {
                        d.extend(self.last_hidden(m)?);
                    }
                }
            }
            unsafe { cu::memcpy_dtoh_sync(&mut h[i * hid..(i + m) * hid], self.h) }.map_err(|e| anyhow!("{e:?}"))?;
            i += m;
        }
        self.sync()
    }
}

// ---------------------------------------------------------------- gpt-oss experts in VRAM

/// gpt-oss experts held in VRAM (MXF4/MXF2 or NVF4 blobs exactly as in the vault) and computed there; the tier under the
/// RAM cache.
pub struct GpuExperts {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    mem: Mem,
    pool: u64,
    stride: u64,
    slots: Vec<Option<usize>>,
    /// per slot: the experts are NVFP4 (else MXFP4 / MXF2)
    nv: Vec<bool>,
    /// per slot: device addresses of gate_up MXF, gate_up bias, down MXF, down bias
    offs: Vec<[u64; 4]>,
    /// key -> (slot, last use)
    map: std::collections::HashMap<usize, (usize, u64)>,
    protected: Vec<usize>,
    clock: u64,
    hid: usize,
    inter: usize,
    lim: f32,
    al: f32,
    mmax: usize,
    xb: u64,
    gub: u64,
    ab: u64,
    db: u64,
}

unsafe impl Send for GpuExperts {}

impl GpuExperts {
    /// Slots for as many experts as fit in `budget` bytes of VRAM.
    pub fn open(v: &Vault, budget: u64) -> Result<GpuExperts> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        let m = v.meta();
        ensure!(m.arch == Arch::Gptoss, "the VRAM expert tier is for gpt-oss vaults");
        let mo = m.moe.as_ref().context("no MoE metadata")?;
        let go = m.gptoss.as_ref().context("no gpt-oss metadata")?;
        ensure!(!go.bf16_experts, "the VRAM expert tier runs MXFP4 / NVFP4 gpt-oss experts; this vault's experts are bf16");
        let nx = mo.n_experts_total(m.layers);
        let xsz = (0..nx).map(|i| v.stream(mo.expert_stream0 + i).padded).max().unwrap_or(0);
        let stride = (xsz + 255) & !255;
        let mmax = 128usize;
        let work = (4 * mmax * (2 * m.hidden + 3 * mo.inter)) as u64;
        ensure!(budget > work + stride, "not enough VRAM for even one expert");
        let n = (((budget - work) / stride) as usize).min(nx);
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let pool = mem.alloc((n as u64 * stride) as usize)?;
        let xb = mem.alloc(4 * mmax * m.hidden)?;
        let gub = mem.alloc(4 * mmax * 2 * mo.inter)?;
        let ab = mem.alloc(4 * mmax * mo.inter)?;
        let db = mem.alloc(4 * mmax * m.hidden)?;
        Ok(GpuExperts {
            gpu: g,
            k,
            mem,
            pool,
            stride,
            slots: vec![None; n],
            nv: vec![false; n],
            offs: vec![[0; 4]; n],
            map: std::collections::HashMap::new(),
            protected: Vec::new(),
            clock: 0,
            hid: m.hidden,
            inter: mo.inter,
            lim: go.swiglu_limit as f32,
            al: go.swiglu_alpha as f32,
            mmax,
            xb,
            gub,
            ab,
            db,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.mem.bytes
    }

    pub fn describe_short(&self) -> String {
        format!("{} experts, {:.1} GB", self.slots.len(), self.mem.bytes as f64 / 1e9)
    }

    fn launch(&self, name: &str, grid: u32, block: u32, a: Vec<Box<dyn std::any::Any>>) -> Result<()> {
        launch_k(&self.k, name, grid, block, a)
    }
}

impl cube_engine::store::ExpertDevice for GpuExperts {
    fn contains(&self, key: usize) -> bool {
        self.map.contains_key(&key)
    }
    fn protect(&mut self, keys: &[usize]) {
        self.clock += 1;
        for k in keys {
            if let Some(x) = self.map.get_mut(k) {
                x.1 = self.clock;
            }
        }
        self.protected = keys.to_vec();
    }
    fn insert_scored(&mut self, key: usize, blob: &[u8], score: &dyn Fn(usize) -> f32) -> Result<bool> {
        if self.map.contains_key(&key) || blob.len() as u64 > self.stride || self.slots.is_empty() {
            return Ok(false);
        }
        let subs = cube_vault::stream::sub_blobs(blob)?;
        ensure!(subs.len() == 4, "not a gpt-oss expert stream");
        let nv = gptoss_expert_kind(subs[0], subs[2])?;
        ensure!(subs[1].starts_with(b"F32 ") && subs[3].starts_with(b"F32 "), "gpt-oss expert without F32 biases");
        let so = |i: usize| cube_vault::stream::sub_offset(blob, i);
        let slot = match self.slots.iter().position(|s| s.is_none()) {
            Some(i) => i,
            None => {
                let Some(vk) = cube_engine::store::pick_victim(&self.map, &self.protected, |v| v.1, score) else { return Ok(false) };
                if score(vk) > score(key) {
                    return Ok(false);
                }
                let vs = self.map[&vk].0;
                self.map.remove(&vk);
                vs
            }
        };
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        unsafe { cu::memcpy_htod_sync(self.pool + slot as u64 * self.stride, blob) }.map_err(|e| anyhow!("{e:?}"))?;
        let base = self.pool + slot as u64 * self.stride;
        self.offs[slot] = [base + so(0), base + so(1) + 8, base + so(2), base + so(3) + 8];
        self.nv[slot] = nv;
        self.slots[slot] = Some(key);
        self.map.insert(key, (slot, self.clock));
        Ok(true)
    }
    fn run(&mut self, key: usize, xs: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
        let (slot, _) = *self.map.get(&key).context("expert not in VRAM")?;
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let [gu, bgu, dn, bd] = self.offs[slot];
        let mv = if self.nv[slot] { "nvf_mv" } else { "mxf4" };
        let (hid, inter) = (self.hid, self.inter);
        let mut t = 0;
        while t < m {
            let n = (m - t).min(self.mmax);
            unsafe { cu::memcpy_htod_sync(self.xb, &xs[t * hid..(t + n) * hid]) }.map_err(|e| anyhow!("{e:?}"))?;
            let rows_gu = 2 * inter;
            self.launch(mv, (rows_gu as u32).div_ceil(8), 256, args![gu, rows_gu as i32, hid as i32, self.xb, self.gub, n as i32])?;
            self.launch("act_gptoss", ((n * inter) as u32).div_ceil(256), 256, args![self.gub, bgu, self.ab, n as i32, inter as i32, self.lim, self.al])?;
            self.launch(mv, (hid as u32).div_ceil(8), 256, args![dn, hid as i32, inter as i32, self.ab, self.db, n as i32])?;
            self.launch("add_bias", ((n * hid) as u32).div_ceil(256), 256, args![self.db, bd, n as i32, hid as i32])?;
            unsafe { cu::memcpy_dtoh_sync(&mut out[t * hid..(t + n) * hid], self.db) }.map_err(|e| anyhow!("{e:?}"))?;
            t += n;
        }
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.slots.len()
    }
    fn describe(&self) -> String {
        format!("{} expert slots in VRAM ({:.0} MB) on {}", self.slots.len(), self.mem.bytes as f64 / 1e6, self.gpu.name)
    }
}

// ---------------------------------------------------------------- Qwen3-MoE experts in VRAM

/// Qwen3-MoE experts (gate, up, down: huffman4 / rans4 bf16 as in the vault) held in VRAM and computed there with the dense
/// engine's kernels; the tier under the RAM cache. Slot: the expert stream, then its three decode tables.
pub struct GpuQwenExperts {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    mem: Mem,
    codec: Codec,
    pool: u64,
    stride: u64,
    tabs_at: u64,
    slots: Vec<Option<usize>>,
    mats: Vec<[DMat; 3]>,
    map: std::collections::HashMap<usize, (usize, u64)>,
    protected: Vec<usize>,
    clock: u64,
    hid: usize,
    inter: usize,
    xb: u64,
    gb: u64,
    ub: u64,
    db: u64,
}

unsafe impl Send for GpuQwenExperts {}

impl GpuQwenExperts {
    pub fn open(v: &Vault, budget: u64) -> Result<GpuQwenExperts> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        let m = v.meta();
        ensure!(m.arch == Arch::QwenMoe || m.arch == Arch::Qwen4Moe, "GpuQwenExperts is for Qwen3-MoE / Qwen4-MoE vaults");
        let mo = m.moe.as_ref().context("no MoE metadata")?;
        let nx = mo.n_experts_total(m.layers);
        let xsz = (0..nx).map(|i| v.stream(mo.expert_stream0 + i).padded).max().unwrap_or(0);
        let tabs_at = (xsz + 255) & !255;
        let stride = tabs_at + 3 * TAB_MAX;
        let work = (4 * NBMAX * (2 * m.hidden + 2 * mo.inter)) as u64;
        ensure!(budget > work + stride, "not enough VRAM for even one expert");
        let n = (((budget - work) / stride) as usize).min(nx);
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let pool = mem.alloc((n as u64 * stride) as usize)?;
        let xb = mem.alloc(4 * NBMAX * m.hidden)?;
        let gb = mem.alloc(4 * NBMAX * mo.inter)?;
        let ub = mem.alloc(4 * NBMAX * mo.inter)?;
        let db = mem.alloc(4 * NBMAX * m.hidden)?;
        let z = DMat { es: 0, off: 0, sm: 0, tab: 0, rows: 0, cols: 0, r: 0 };
        Ok(GpuQwenExperts {
            gpu: g,
            k,
            mem,
            codec: m.codec,
            pool,
            stride,
            tabs_at,
            slots: vec![None; n],
            mats: vec![[z; 3]; n],
            map: std::collections::HashMap::new(),
            protected: Vec::new(),
            clock: 0,
            hid: m.hidden,
            inter: mo.inter,
            xb,
            gb,
            ub,
            db,
        })
    }

    pub fn describe_short(&self) -> String {
        format!("{} experts, {:.1} GB", self.slots.len(), self.mem.bytes as f64 / 1e9)
    }
}

impl cube_engine::store::ExpertDevice for GpuQwenExperts {
    fn contains(&self, key: usize) -> bool {
        self.map.contains_key(&key)
    }
    fn protect(&mut self, keys: &[usize]) {
        self.clock += 1;
        for k in keys {
            if let Some(x) = self.map.get_mut(k) {
                x.1 = self.clock;
            }
        }
        self.protected = keys.to_vec();
    }
    fn insert_scored(&mut self, key: usize, blob: &[u8], score: &dyn Fn(usize) -> f32) -> Result<bool> {
        if self.map.contains_key(&key) || blob.len() as u64 > self.tabs_at || self.slots.is_empty() {
            return Ok(false);
        }
        let subs = cube_vault::stream::sub_blobs(blob)?;
        ensure!(subs.len() == 3, "a Qwen3-MoE expert stream has 3 matrices, this one {}", subs.len());
        let slot = match self.slots.iter().position(|s| s.is_none()) {
            Some(i) => i,
            None => {
                let Some(vk) = cube_engine::store::pick_victim(&self.map, &self.protected, |v| v.1, score) else { return Ok(false) };
                if score(vk) > score(key) {
                    return Ok(false);
                }
                let vs = self.map[&vk].0;
                self.map.remove(&vk);
                self.slots[vs] = None;
                vs
            }
        };
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let base = self.pool + slot as u64 * self.stride;
        unsafe { cu::memcpy_htod_sync(base, blob) }.map_err(|e| anyhow!("{e:?}"))?;
        for (i, b) in subs.iter().enumerate() {
            let (mut d, tab) = mat_layout(b, base + cube_vault::stream::sub_offset(blob, i), self.codec)?;
            d.tab = base + self.tabs_at + i as u64 * TAB_MAX;
            unsafe { cu::memcpy_htod_sync(d.tab, &tab[..]) }.map_err(|e| anyhow!("{e:?}"))?;
            self.mats[slot][i] = d;
        }
        self.slots[slot] = Some(key);
        self.map.insert(key, (slot, self.clock));
        Ok(true)
    }
    fn run(&mut self, key: usize, xs: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
        let (slot, _) = *self.map.get(&key).context("expert not in VRAM")?;
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let [gm, um, dm] = self.mats[slot];
        let (hid, inter) = (self.hid, self.inter);
        let mut t = 0;
        while t < m {
            let n = (m - t).min(NBMAX);
            unsafe { cu::memcpy_htod_sync(self.xb, &xs[t * hid..(t + n) * hid]) }.map_err(|e| anyhow!("{e:?}"))?;
            mvb_k(&self.k, &gm, self.xb, self.gb, 0, false, n)?;
            mvb_k(&self.k, &um, self.xb, self.ub, 0, false, n)?;
            launch_k(&self.k, "silu_mul", ((n * inter) as u32).div_ceil(256), 256, args![self.gb, self.ub, (n * inter) as i32])?;
            mvb_k(&self.k, &dm, self.gb, self.db, 0, false, n)?;
            unsafe { cu::memcpy_dtoh_sync(&mut out[t * hid..(t + n) * hid], self.db) }.map_err(|e| anyhow!("{e:?}"))?;
            t += n;
        }
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.slots.len()
    }
    fn describe(&self) -> String {
        format!("{} expert slots in VRAM ({:.0} MB) on {}", self.slots.len(), self.mem.bytes as f64 / 1e6, self.gpu.name)
    }
}

// ---------------------------------------------------------------- output layer in VRAM

/// The output layer (lm_head, compressed as in the vault) in VRAM: logits for CPU-side hidden states.
pub struct GpuHead {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    mem: Mem,
    w: DMat,
    hid: usize,
    vocab: usize,
    xb: u64,
    yb: u64,
}

unsafe impl Send for GpuHead {}

impl GpuHead {
    /// VRAM this needs: the lm_head stream, its decode table and NBMAX rows of input and logits.
    pub fn vram_needed(v: &Vault) -> u64 {
        let m = v.meta();
        v.stream(m.lm_head_stream).padded + 16384 + 4 * NBMAX as u64 * (m.hidden + m.vocab) as u64
    }

    pub fn open(v: &Vault) -> Result<GpuHead> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        let m = v.meta();
        ensure!(m.level.is_none(), "size-level output layer ({}): no GPU kernel yet", m.level.as_deref().unwrap_or(""));
        let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
        let w = *upload_stream(&mut mem, v, m.lm_head_stream, m.codec)?.first().context("lm_head stream has no matrix")?;
        ensure!(w.rows as usize == m.vocab && w.cols as usize == m.hidden, "lm_head is {}x{}, expected {}x{}", w.rows, w.cols, m.vocab, m.hidden);
        let xb = mem.alloc(4 * NBMAX * m.hidden)?;
        let yb = mem.alloc(4 * NBMAX * m.vocab)?;
        Ok(GpuHead { gpu: g, k, mem, w, hid: m.hidden, vocab: m.vocab, xb, yb })
    }
}

impl cube_engine::backend::HeadDevice for GpuHead {
    fn logits(&mut self, xn: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let (hid, vocab) = (self.hid, self.vocab);
        let mut t = 0;
        while t < n {
            let c = (n - t).min(NBMAX);
            unsafe { cu::memcpy_htod_sync(self.xb, &xn[t * hid..(t + c) * hid]) }.map_err(|e| anyhow!("{e:?}"))?;
            mvb_k(&self.k, &self.w, self.xb, self.yb, 0, false, c)?;
            unsafe { cu::memcpy_dtoh_sync(&mut out[t * vocab..(t + c) * vocab], self.yb) }.map_err(|e| anyhow!("{e:?}"))?;
            t += c;
        }
        Ok(())
    }
    fn describe(&self) -> String {
        format!("output layer in VRAM ({:.0} MB) on {}", self.mem.bytes as f64 / 1e6, self.gpu.name)
    }
}

/// gpt-oss / Qwen3-MoE on the GPU next to the CPU engine: the output layer (unless `head` is false), then as many expert slots as
/// fit in what is left of free VRAM minus `reserve`. Returns a description.
pub fn attach_moe_tiers(e: &mut cube_engine::Engine, head: bool, reserve: u64, budget: Option<u64>) -> Result<String> {
    let g = gpu().context("no CUDA device")?;
    let mut parts = Vec::new();
    if head {
        let free = vram().map_or(0u64, |v| v.0 as u64);
        if GpuHead::vram_needed(&e.vault) + reserve < free {
            match GpuHead::open(&e.vault) {
                Ok(h) => {
                    parts.push(format!("output layer ({:.0} MB)", h.mem.bytes as f64 / 1e6));
                    e.attach_head(Box::new(h))?;
                }
                Err(err) => parts.push(format!("output layer on the CPU ({err:#})")),
            }
        }
    }
    let free = vram().map_or(0u64, |v| v.0 as u64);
    let b = budget.unwrap_or(free.saturating_sub(reserve));
    if e.m.level.is_some() {
        parts.push("no expert tier (size-level experts have no GPU kernels yet: RAM cache only)".into());
    } else if e.m.arch == Arch::QwenMoe {
        let d = GpuQwenExperts::open(&e.vault, b)?;
        parts.push(d.describe_short());
        e.attach_expert_device(Box::new(d));
    } else if e.m.gptoss.as_ref().map_or(false, |g| g.bf16_experts) {
        parts.push("no expert tier (bf16 gpt-oss experts: RAM cache only)".into());
    } else {
        let d = GpuExperts::open(&e.vault, b)?;
        parts.push(d.describe_short());
        e.attach_expert_device(Box::new(d));
    }
    Ok(format!("{} in VRAM on {}", parts.join(" + "), g.name))
}

/// Qwen4-MoE (`Qwen4Engine`): the output layer (unless `head` is false), then expert slots in what is left of free VRAM
/// minus `reserve` (experts are stored as in the vault, [gate, up, down] like Qwen3-MoE, and computed there).
pub fn attach_qwen4_tiers(e: &mut cube_engine::Qwen4Engine, head: bool, reserve: u64, budget: Option<u64>) -> Result<String> {
    let g = gpu().context("no CUDA device")?;
    // MLX affine vaults (MLXA blobs): the VRAM kernels decode huff4 / rans4 only, so everything stays on the CPU
    if e.vault.meta().tensors.iter().any(|t| t.store == "mlxa") {
        return Ok(format!("MLX affine vault: no VRAM tiers yet on {} (CPU kernels, RAM expert cache)", g.name));
    }
    let mut parts = Vec::new();
    if head {
        let free = vram().map_or(0u64, |v| v.0 as u64);
        if GpuHead::vram_needed(&e.vault) + reserve < free {
            match GpuHead::open(&e.vault) {
                Ok(h) => {
                    parts.push(format!("output layer ({:.0} MB)", h.mem.bytes as f64 / 1e6));
                    e.attach_head(Box::new(h))?;
                }
                Err(err) => parts.push(format!("output layer on the CPU ({err:#})")),
            }
        }
    }
    let free = vram().map_or(0u64, |v| v.0 as u64);
    let b = budget.unwrap_or(free.saturating_sub(reserve));
    let d = GpuQwenExperts::open(&e.vault, b)?;
    parts.push(d.describe_short());
    e.attach_expert_device(Box::new(d));
    Ok(format!("{} in VRAM on {}", parts.join(" + "), g.name))
}

struct GpuLocker(Arc<Gpu>);

impl cube_engine::abuf::PageLock for GpuLocker {
    fn lock(&self, p: *mut u8, n: usize) -> bool {
        // CU_MEMHOSTREGISTER_PORTABLE: usable from every context
        self.0.ctx.bind_to_thread().is_ok() && unsafe { cudarc::driver::sys::cuMemHostRegister_v2(p as *mut std::ffi::c_void, n, 1) } == cudarc::driver::sys::CUresult::CUDA_SUCCESS
    }
    fn unlock(&self, p: *mut u8) {
        if self.0.ctx.bind_to_thread().is_ok() {
            unsafe {
                let _ = cudarc::driver::sys::cuMemHostUnregister(p as *mut std::ffi::c_void);
            }
        }
    }
}

/// Page-lock the engine's large host buffers from now on (layer streams, read buffers), so the matrix offload's copies
/// to VRAM are direct DMA. Call before the engine opens (its RAM-resident layers are allocated then). Once per process.
pub fn install_page_lock() -> bool {
    match gpu() {
        Some(g) => cube_engine::abuf::install_page_lock(Box::new(GpuLocker(g))),
        None => false,
    }
}

/// Dense layers' matrix products on the GPU while the layers stream through RAM (`LayerOffload`): each layer's compressed
/// stream is copied to VRAM as it arrives and decoded there by the same kernels as the GPU-resident engine (up to 16
/// tokens per weight decode); norms, RoPE, attention over the KV cache (tree masks included) stay on the CPU. VRAM: the
/// largest layer stream + activation buffers, so it runs next to a GPU draft. Each token's result does not depend on how
/// many tokens share a launch, so tree passes and plain decoding agree bit for bit on this path.
pub struct GpuOffload {
    gpu: Arc<Gpu>,
    k: Arc<Kernels>,
    codec: Codec,
    stage: u64,
    stage_cap: usize,
    tabs: [u64; 7],
    mats: Vec<DMat>,
    xb: u64,
    yb: u64,
    buf_cap: usize,
    /// attention: K, V slabs, queries, outputs, slot lists (growable)
    att: [(u64, usize); 6],
    /// one decoded matrix (bf16) for prompts (`DENSE_MIN` tokens or more)
    wdense: u64,
    wdense_cap: usize,
    pub dense_calls: usize,
    pub bytes_up: u64,
    pub ms_up: f64,
    pub ms_mv: f64,
    pub ms_att: f64,
    pub att_calls: usize,
    /// VRAM-resident layers: their streams and tables stay in VRAM (`hold`), the engine never reads them
    held: std::collections::HashMap<usize, Vec<DMat>>,
    hmem: Mem,
    pub held_loads: usize,
}

// the device buffers are owned by this struct and used from one thread at a time (the session's)
unsafe impl Send for GpuOffload {}

impl GpuOffload {
    pub fn open(v: &Vault) -> Result<GpuOffload> {
        let g = gpu().context("no CUDA device")?;
        g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        let k = kernels(&g)?;
        let m = v.meta();
        ensure!(m.level.is_none(), "size-level vaults ({}) have no GPU kernels yet", m.level.as_deref().unwrap_or(""));
        ensure!(m.arch == Arch::Dense, "GPU matrix offload runs dense models (this vault is {:?})", m.arch);
        // page-locked host memory measured no faster here (gpubench: 5.9-6.2 GB/s locked, 6.6 pageable - the link sets
        // it), so the offload does not lock RAM; install_page_lock stays available
        let mut o = GpuOffload { gpu: g, k, codec: m.codec, stage: 0, stage_cap: 0, tabs: [0; 7], mats: Vec::new(), xb: 0, yb: 0, buf_cap: 0, att: [(0, 0); 6], wdense: 0, wdense_cap: 0, dense_calls: 0, bytes_up: 0, ms_up: 0.0, ms_mv: 0.0, ms_att: 0.0, att_calls: 0, held: std::collections::HashMap::new(), hmem: Mem { ptrs: Vec::new(), bytes: 0 }, held_loads: 0 };
        for t in o.tabs.iter_mut() {
            *t = unsafe { cu::malloc_sync(TAB_MAX as usize) }.map_err(|e| anyhow!("{e:?}"))?;
        }
        let biggest = (0..m.layers).map(|l| v.stream(l).padded as usize).max().unwrap_or(0);
        o.ensure_stage(biggest)?;
        o.ensure_bufs(128 * m.inter.max(m.hidden).max(m.heads * m.head_dim))?;
        // the largest matrix as bf16, for prompts; without the VRAM, prompts use the fused kernel (same bits, slower)
        if m.codec == Codec::Huff4 {
            let big = 2 * m.hidden.max(m.heads * m.head_dim) * m.inter.max(m.hidden).max(m.heads * m.head_dim);
            if let Ok(p) = unsafe { cu::malloc_sync(big) } {
                o.wdense = p;
                o.wdense_cap = big;
            }
        }
        Ok(o)
    }

    /// Keep `layers` resident in VRAM (compressed, as stored, with their decode tables): the same kernels then read
    /// them from there, so the products are bit-identical, and the engine skips their disk reads. Stops at the first
    /// layer that does not fit. Returns the bytes held.
    pub fn hold(&mut self, v: &Vault, layers: &[usize]) -> Result<u64> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        for &l in layers {
            if self.held.contains_key(&l) {
                continue;
            }
            let (before, b0) = (self.hmem.ptrs.len(), self.hmem.bytes);
            match upload_stream(&mut self.hmem, v, l, self.codec) {
                Ok(ms) if ms.len() == 7 => {
                    self.held.insert(l, ms);
                }
                Ok(ms) => bail!("layer {l} has {} matrices, the offload needs 7", ms.len()),
                Err(e) => {
                    // free what this layer got and stop: the rest stream as before
                    for p in self.hmem.ptrs.drain(before..) {
                        unsafe {
                            let _ = cu::free_sync(p);
                        }
                    }
                    self.hmem.bytes = b0;
                    if self.held.is_empty() {
                        return Err(e);
                    }
                    break;
                }
            }
        }
        Ok(self.hmem.bytes)
    }

    /// Layers to hold in `budget` bytes of VRAM: from the last layer down (a layer costs its stream plus its tables).
    pub fn hold_plan(v: &Vault, budget: u64) -> Vec<usize> {
        let m = v.meta();
        let mut used = 0u64;
        let mut out = Vec::new();
        for l in (0..m.layers).rev() {
            let c = v.stream(l).padded + 7 * TAB_MAX;
            if used + c > budget {
                break;
            }
            used += c;
            out.push(l);
        }
        out
    }

    /// VRAM the attention buffers grow to (power-of-two sizes, as `att_buf` allocates) at `ctx` and `batch` tokens per
    /// pass: kept free so attention stays on the GPU when layers fill VRAM
    pub fn attention_reserve(v: &Vault, ctx: usize, batch: usize) -> u64 {
        let m = v.meta();
        let p2 = |b: usize| b.max(4).next_power_of_two() as u64;
        let (qd, kvd) = (m.heads * m.head_dim, m.kv_heads * m.head_dim);
        2 * p2(ctx * kvd * 4) + 2 * p2(batch * qd * 4) + p2(batch * ctx * 4) + p2(batch * 4 + 4)
    }

    /// VRAM held by resident layers
    pub fn held_bytes(&self) -> u64 {
        self.hmem.bytes
    }

    /// VRAM this offload needs for a vault (the largest layer stream, tables, and buffers for 64 tokens)
    pub fn vram_needed(v: &Vault) -> u64 {
        let m = v.meta();
        let biggest = (0..m.layers).map(|l| v.stream(l).padded).max().unwrap_or(0);
        biggest + 7 * TAB_MAX + 2 * 4 * 128 * m.inter.max(m.hidden).max(m.heads * m.head_dim) as u64
    }

    fn ensure_stage(&mut self, n: usize) -> Result<()> {
        if n > self.stage_cap {
            if self.stage != 0 {
                unsafe { cu::free_sync(self.stage) }.map_err(|e| anyhow!("{e:?}"))?;
                self.stage = 0;
            }
            self.stage = unsafe { cu::malloc_sync(n.max(4)) }.map_err(|e| anyhow!("VRAM for a {:.0} MB layer: {e:?}", n as f64 / 1e6))?;
            self.stage_cap = n;
        }
        Ok(())
    }

    fn ensure_bufs(&mut self, floats: usize) -> Result<()> {
        if floats > self.buf_cap {
            for p in [&mut self.xb, &mut self.yb] {
                if *p != 0 {
                    unsafe { cu::free_sync(*p) }.map_err(|e| anyhow!("{e:?}"))?;
                    *p = 0;
                }
                *p = unsafe { cu::malloc_sync(4 * floats) }.map_err(|e| anyhow!("VRAM for {floats} floats: {e:?}"))?;
            }
            self.buf_cap = floats;
        }
        Ok(())
    }
}

impl GpuOffload {
    /// device buffer `i` of the attention set with at least `bytes`
    fn att_buf(&mut self, i: usize, bytes: usize) -> Result<u64> {
        let (p, cap) = self.att[i];
        if bytes <= cap && p != 0 {
            return Ok(p);
        }
        if p != 0 {
            unsafe { cu::free_sync(p) }.map_err(|e| anyhow!("{e:?}"))?;
        }
        let want = bytes.max(4).next_power_of_two();
        let q = unsafe { cu::malloc_sync(want) }.map_err(|e| anyhow!("VRAM for attention ({:.0} MB): {e:?}", want as f64 / 1e6))?;
        self.att[i] = (q, want);
        Ok(q)
    }
}

impl Drop for GpuOffload {
    fn drop(&mut self) {
        let _ = self.gpu.ctx.bind_to_thread();
        for p in [self.stage, self.xb, self.yb, self.wdense].into_iter().chain(self.tabs).chain(self.att.iter().map(|x| x.0)) {
            if p != 0 {
                unsafe {
                    let _ = cu::free_sync(p);
                }
            }
        }
    }
}

impl cube_engine::backend::LayerOffload for GpuOffload {
    fn load(&mut self, layer: usize, s: &[u8]) -> Result<()> {
        self.gpu.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
        if let Some(ms) = self.held.get(&layer) {
            ensure!(s.is_empty(), "layer {layer} is resident in VRAM but the engine read it");
            self.mats.clear();
            self.mats.extend_from_slice(ms);
            self.held_loads += 1;
            return Ok(());
        }
        ensure!(!s.is_empty(), "layer {layer}: empty stream and not resident in VRAM");
        let t0 = Instant::now();
        self.ensure_stage(s.len())?;
        unsafe { cu::memcpy_htod_sync(self.stage, s) }.map_err(|e| anyhow!("{e:?}"))?;
        let subs = stream::sub_blobs(s)?;
        ensure!(subs.len() == 7, "a dense layer has {} matrices, the offload needs 7", subs.len());
        self.mats.clear();
        for (i, b) in subs.iter().enumerate() {
            let (mut d, tab) = mat_layout(b, self.stage + stream::sub_offset(s, i), self.codec)?;
            unsafe { cu::memcpy_htod_sync(self.tabs[i], &tab) }.map_err(|e| anyhow!("{e:?}"))?;
            d.tab = self.tabs[i];
            self.mats.push(d);
        }
        self.bytes_up += s.len() as u64;
        self.ms_up += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn mv(&mut self, i: usize, x: &[f32], y: &mut [f32], n: usize) -> Result<()> {
        let t0 = Instant::now();
        let w = self.mats.get(i).copied().context("matrix offload: no layer loaded")?;
        let (rows, cols) = (w.rows as usize, w.cols as usize);
        ensure!(x.len() >= n * cols && y.len() >= n * rows, "matrix offload: buffers too small");
        // prompts: decode the matrix once into bf16 and run every token over it (bit-identical to the fused kernel)
        let dense = n >= DENSE_MIN && w.r == 0 && cols % 4 == 0 && self.wdense != 0 && rows * cols * 2 <= self.wdense_cap;
        if dense {
            launch_k(&self.k, "unpack_huff", (w.rows as u32).div_ceil(16), 64, args![w.es, w.off, w.sm, w.tab, w.rows, w.cols, self.wdense])?;
            self.dense_calls += 1;
        }
        // tokens in chunks that fit the activation buffers
        let per = (self.buf_cap / rows.max(cols)).max(1);
        let mut t0c = 0;
        while t0c < n {
            let m = (n - t0c).min(per);
            unsafe { cu::memcpy_htod_sync(self.xb, &x[t0c * cols..(t0c + m) * cols]) }.map_err(|e| anyhow!("{e:?}"))?;
            let mut t = 0;
            while t < m {
                // tile32r64: measured on the 14B's 5120 x 17408 matrix (gpubench): 65.9 ms for 512 tokens vs 135.4 ms
                // mvb_dense32, 163.0 ms fused - bit-identical to all of them
                if dense && cols % 16 == 0 {
                    let c = (m - t).min(32);
                    launch_k(&self.k, "tile32r64", (w.rows as u32).div_ceil(64), 256, args![self.wdense, w.rows, w.cols, self.xb + (4 * t * cols) as u64, self.yb + (4 * t * rows) as u64, c as i32])?;
                    t += c;
                } else if dense {
                    let c = (m - t).min(32);
                    launch_k(&self.k, "mvb_dense32", (w.rows as u32).div_ceil(16), 64, args![self.wdense, w.rows, w.cols, self.xb + (4 * t * cols) as u64, self.yb + (4 * t * rows) as u64, 0u64, 0i32, c as i32])?;
                    t += c;
                } else {
                    let c = (m - t).min(NBMAX);
                    mvb_k(&self.k, &w, self.xb + (4 * t * cols) as u64, self.yb + (4 * t * rows) as u64, 0, false, c)?;
                    t += c;
                }
            }
            unsafe { cu::memcpy_dtoh_sync(&mut y[t0c * rows..(t0c + m) * rows], self.yb) }.map_err(|e| anyhow!("{e:?}"))?;
            t0c += m;
        }
        self.ms_mv += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn attn(&mut self, q: &[f32], k: &[f32], v: &[f32], keys: &[u32], koff: &[u32], out: &mut [f32], nh: usize, nkv: usize, hd: usize, scale: f32) -> Result<bool> {
        let n = koff.len() - 1;
        if hd > 256 || nh % nkv != 0 || (0..n).any(|t| (koff[t + 1] - koff[t]) as usize > ATT_MAXK) {
            return Ok(false);
        }
        let t0 = Instant::now();
        let f = std::mem::size_of::<f32>();
        // without the VRAM for these buffers the engine computes the attention (Ok(false))
        let bufs = (|| -> Result<[u64; 6]> {
            Ok([self.att_buf(0, k.len() * f)?, self.att_buf(1, v.len() * f)?, self.att_buf(2, q.len() * f)?, self.att_buf(3, n * nh * hd * f)?, self.att_buf(4, keys.len() * 4)?, self.att_buf(5, koff.len() * 4)?])
        })();
        let Ok([kb, vb, qb, ob, lb, fb]) = bufs else { return Ok(false) };
        unsafe {
            cu::memcpy_htod_sync(kb, k).map_err(|e| anyhow!("{e:?}"))?;
            cu::memcpy_htod_sync(vb, v).map_err(|e| anyhow!("{e:?}"))?;
            cu::memcpy_htod_sync(qb, &q[..n * nh * hd]).map_err(|e| anyhow!("{e:?}"))?;
            cu::memcpy_htod_sync(lb, keys).map_err(|e| anyhow!("{e:?}"))?;
            cu::memcpy_htod_sync(fb, koff).map_err(|e| anyhow!("{e:?}"))?;
        }
        launch_k(&self.k, "attn_list", (n * nh) as u32, 128, args![qb, kb, vb, lb, fb, ob, nh as i32, nkv as i32, hd as i32, scale])?;
        unsafe { cu::memcpy_dtoh_sync(&mut out[..n * nh * hd], ob) }.map_err(|e| anyhow!("{e:?}"))?;
        self.ms_att += t0.elapsed().as_secs_f64() * 1e3;
        self.att_calls += 1;
        Ok(true)
    }

    fn tag(&self) -> String {
        format!("gpu:{}", self.gpu.name)
    }

    fn held(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.held.keys().copied().collect();
        v.sort();
        v
    }

    fn describe(&self) -> String {
        format!(
            "{}: {} layers resident in VRAM ({:.2} GB, {} loads), {:.1} GB uploaded in {:.1} s ({:.1} GB page-locked), products {:.1} s ({} decoded once for prompts{}), attention {:.1} s ({} layer calls)",
            self.gpu.name,
            self.held.len(),
            self.hmem.bytes as f64 / 1e9,
            self.held_loads,
            self.bytes_up as f64 / 1e9,
            self.ms_up / 1e3,
            cube_engine::abuf::locked_bytes() as f64 / 1e9,
            self.ms_mv / 1e3,
            self.dense_calls,
            if self.wdense == 0 { ", no VRAM for that" } else { "" },
            self.ms_att / 1e3,
            self.att_calls
        )
    }
}


/// `cube gpubench`: one layer's largest huffman4 matrix and `n` tokens through every prompt kernel - time per call
/// (synchronized) and whether its output is bit-identical to the fused kernel; and host-to-VRAM copy speed from
/// pageable and from page-locked memory.
pub fn kernel_bench(v: &Vault, layer: usize, n: usize) -> Result<String> {
    use std::fmt::Write as _;
    let g = gpu().context("no CUDA device")?;
    g.ctx.bind_to_thread().map_err(|e| anyhow!("{e:?}"))?;
    let k = kernels(&g)?;
    let m = v.meta();
    ensure!(m.codec == Codec::Huff4 && m.arch == Arch::Dense && m.level.is_none(), "gpubench needs a lossless dense huffman4 vault");
    let mut mem = Mem { ptrs: Vec::new(), bytes: 0 };
    let mats = upload_stream(&mut mem, v, layer, m.codec)?;
    let w = *mats.iter().max_by_key(|d| d.rows as i64 * d.cols as i64).unwrap();
    let (rows, cols) = (w.rows as usize, w.cols as usize);
    let mut out = String::new();
    writeln!(out, "layer {layer}: {rows} x {cols} matrix, {n} tokens")?;
    let mut rng = 12345u64;
    let x: Vec<f32> = (0..n * cols).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; ((rng >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect();
    let xb = mem.upload(&x)?;
    let yb = mem.alloc(4 * n * rows)?;
    let wd = mem.alloc(2 * rows * cols)?;
    let sync = || unsafe { cudarc::driver::sys::cuCtxSynchronize() };
    let get = |p: u64| -> Result<Vec<f32>> {
        let mut h = vec![0f32; n * rows];
        unsafe { cu::memcpy_dtoh_sync(&mut h, p) }.map_err(|e| anyhow!("{e:?}"))?;
        Ok(h)
    };
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        f()?;
        sync();
        let t0 = Instant::now();
        for _ in 0..3 {
            f()?;
        }
        sync();
        Ok(t0.elapsed().as_secs_f64() * 1e3 / 3.0)
    };
    let fused_ms = time(&mut || {
        let mut t = 0;
        while t < n {
            let c = (n - t).min(NBMAX);
            mvb_k(&k, &w, xb + (4 * t * cols) as u64, yb + (4 * t * rows) as u64, 0, false, c)?;
            t += c;
        }
        Ok(())
    })?;
    let reference = get(yb)?;
    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;
    writeln!(out, "  fused mvb_huff16 (decode per 16 tokens): {fused_ms:8.2} ms  {:6.0} GFLOP/s", flops / fused_ms / 1e6)?;
    let unpack_ms = time(&mut || launch_k(&k, "unpack_huff", (w.rows as u32).div_ceil(16), 64, args![w.es, w.off, w.sm, w.tab, w.rows, w.cols, wd]))?;
    writeln!(out, "  unpack_huff (once per matrix):           {unpack_ms:8.2} ms")?;
    let variants: [(&str, usize, u32); 6] = [("mvb_dense32", 32, 0), ("mvb_tile", 64, 32), ("tile64r32", 64, 32), ("tile64r64", 64, 64), ("tile32r64", 32, 64), ("tile16r64", 16, 64)];
    for (name, per, rb) in variants {
        if rb > 0 && cols % 16 != 0 {
            continue;
        }
        unsafe { cu::memset_d8_sync(yb, 0, 4 * n * rows) }.map_err(|e| anyhow!("{e:?}"))?;
        let ms = time(&mut || {
            let mut t = 0;
            while t < n {
                let c = (n - t).min(per);
                let (xo, yo) = (xb + (4 * t * cols) as u64, yb + (4 * t * rows) as u64);
                if rb == 0 {
                    launch_k(&k, name, (w.rows as u32).div_ceil(16), 64, args![wd, w.rows, w.cols, xo, yo, 0u64, 0i32, c as i32])?;
                } else {
                    launch_k(&k, name, (w.rows as u32).div_ceil(rb), rb * 4, args![wd, w.rows, w.cols, xo, yo, c as i32])?;
                }
                t += c;
            }
            Ok(())
        })?;
        let same = get(yb)?.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits());
        writeln!(out, "  {name:<12} ({per:>2} tokens per launch):     {ms:8.2} ms  {:6.0} GFLOP/s  {}", flops / ms / 1e6, if same { "bit-identical" } else { "DIFFERS" })?;
    }
    // copies to VRAM: 256 MB from pageable and page-locked host memory
    let nb = 256usize << 20;
    let dst = mem.alloc(nb)?;
    let pageable = vec![1u8; nb];
    let t0 = Instant::now();
    for _ in 0..3 {
        unsafe { cu::memcpy_htod_sync(dst, &pageable) }.map_err(|e| anyhow!("{e:?}"))?;
    }
    let pg = 3.0 * nb as f64 / t0.elapsed().as_secs_f64() / 1e9;
    let mut locked = cube_engine::abuf::AlignedBuf::zeroed(nb);
    let reg = unsafe { cudarc::driver::sys::cuMemHostRegister_v2(locked.as_mut_ptr() as *mut c_void, nb, 1) } == cudarc::driver::sys::CUresult::CUDA_SUCCESS;
    let t0 = Instant::now();
    for _ in 0..3 {
        unsafe { cu::memcpy_htod_sync(dst, &locked[..]) }.map_err(|e| anyhow!("{e:?}"))?;
    }
    let lk = 3.0 * nb as f64 / t0.elapsed().as_secs_f64() / 1e9;
    if reg {
        unsafe {
            let _ = cudarc::driver::sys::cuMemHostUnregister(locked.as_mut_ptr() as *mut c_void);
        }
    }
    writeln!(out, "  copy to VRAM: pageable {pg:.1} GB/s, page-locked {lk:.1} GB/s{}", if reg { "" } else { " (lock failed)" })?;
    Ok(out)
}

mod kvdev;
pub use kvdev::{attach_kv_dev, GpuKv};
mod rebuild;
pub use rebuild::{rebuild, rebuild_kernel_check, RebuildOpts, RebuildReport};
mod lm;
pub use lm::{attach_lm, GpuLm};
mod pcie;
pub use pcie::pcie_test;
