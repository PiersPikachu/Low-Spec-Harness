//! The forward pass: dense decoders (Qwen2/3, Llama), Qwen3-MoE and gpt-oss, reading weights straight from a vault.

use crate::kernels::{self, f16_to_f32, f32_to_f16, Mat};
use crate::store::{ExpertCache, StreamStore};
use anyhow::{bail, ensure, Context, Result};
use cube_vault::huff4::{build_lut, LMAX};
use cube_vault::meta::{Arch, ModelMeta};
use cube_vault::{mxf, stream, Codec, Rope, Vault};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

mod ledger;
pub use ledger::LEDGER_BATCH;

#[derive(Clone, Debug)]
pub struct Options {
    pub ctx: usize,
    /// prompt tokens per weight pass
    pub batch: usize,
    /// RAM for pinned streams (MB); experts use what is left of it for their cache
    pub resident_mb: f64,
    /// RAM for the expert cache (MB) on MoE models (0 = from resident_mb)
    pub expert_cache_mb: f64,
    /// store K and V as fp16
    pub kv16: bool,
    /// positions a sliding-window ring keeps beyond the window (allows rolling back this far)
    pub kv_margin: usize,
    pub threads: usize,
    /// MoE decode: read the top `prefetch` experts per token predicted for the next layer while this layer computes (0 = off)
    pub prefetch: usize,
    /// threads per streamed read (each reads every `io_threads`-th piece)
    pub io_threads: usize,
    /// piece size of streamed reads (MB)
    pub io_chunk_mb: usize,
    /// layer streams read ahead of the one computing (1 = one-ahead, as before 6e)
    pub io_ahead: usize,
    /// how layer streams are read: Auto = unbuffered (direct) when the per-token streamed bytes do not fit the RAM the
    /// OS file cache could use, buffered otherwise; expert streams are always buffered (small, random, cache-friendly)
    pub io_mode: IoMode,
    /// run a size-level vault whose precision gate failed (otherwise refused)
    pub allow_failed_gate: bool,
    /// measure how well each layer's experts could be guessed before its router runs (Qwen4; nothing is read ahead)
    pub route_probe: bool,
    /// expert misses of one layer read at once, issued in file order (0 = 8; 1 = one after another)
    pub expert_read_threads: usize,
    /// Qwen4: wait for an expert layer's disk reads before computing anything (as before the overlap; for A/B benches)
    pub no_expert_overlap: bool,
    /// MoE: read the experts held by this NVMe expert file (`hot::build`) from it instead of the vault
    pub hot_dir: Option<std::path::PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IoMode {
    #[default]
    Auto,
    Direct,
    Buffered,
}

impl Default for Options {
    fn default() -> Self {
        Options { ctx: 2048, batch: 32, resident_mb: 0.0, expert_cache_mb: 0.0, kv16: false, kv_margin: 1024, threads: 0, prefetch: 0, io_threads: 4, io_chunk_mb: 8, io_ahead: 2, io_mode: IoMode::Auto, allow_failed_gate: false, route_probe: false, expert_read_threads: 0, no_expert_overlap: false, hot_dir: None }
    }
}

enum Kv {
    F32 { k: Vec<f32>, v: Vec<f32> },
    F16 { k: Vec<u16>, v: Vec<u16> },
}
struct KvLayer {
    cap: usize,
    kv: Kv,
}

/// Row-by-row access to the embedding without loading it (one row is read per token).
pub(crate) struct Embed {
    /// Some((bits, absolute offset of the QNT1 blob)): the embedding is a size-level matrix
    quant: Option<(u32, u64)>,
    /// Some((bits, group size, absolute offset of the MLXA blob)): MLX affine codes as released
    mlx: Option<(u32, usize, u64)>,
    /// Some((the NVF4 blob's header, its absolute offset)): NVFP4 codes as released
    nvf: Option<([u8; 32], u64)>,
    codec: Codec,
    rows: usize,
    cols: usize,
    /// absolute file offsets
    es0: u64,
    sm0: u64,
    off: Vec<u32>,
    lut: Vec<u16>,
    // rans4
    r: usize,
    freq: [u32; 256],
}

#[derive(Default, Clone, Debug)]
pub struct Timing {
    pub wait_ms: f64,
    pub read_ms: f64,
    pub comp_ms: f64,
    pub lm_ms: f64,
    pub attn_ms: f64,
    pub bytes_read: u64,
}

/// The GPU layer-major rebuild (cube-gpu `rebuild`), registered by a binary that links cube-gpu: (engine, tokens,
/// precise) -> a one-line report. Used by serve `REBUILD`.
pub static REBUILD_HOOK: std::sync::OnceLock<fn(&mut Engine, &[u32], bool) -> Result<String>> = std::sync::OnceLock::new();

pub struct Engine {
    /// set from any thread to abort a running prefill / generation at the next chunk or token (the call returns an error)
    pub abort: Arc<std::sync::atomic::AtomicBool>,
    pub vault: Vault,
    pub m: ModelMeta,
    pub opt: Options,
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    kv: Vec<KvLayer>,
    has_ring: bool,
    pub pos: usize,
    store: StreamStore,
    experts: Option<ExpertCache>,
    embed: Embed,
    pub logits: Vec<f32>,
    /// logits of every position of the last forward with `all_logits` (n x vocab)
    pub all_logits: Vec<f32>,
    /// last-token hidden state after every layer of the last forward (for verification)
    pub dump_hidden: Option<Vec<f32>>,
    pub timing: Timing,
    /// layers [0, n) run by another device (split mode)
    pub prefix: Option<Box<dyn crate::backend::LayerPrefix>>,
    /// the output layer runs on another device
    pub head: Option<Box<dyn crate::backend::HeadDevice>>,
    /// dense layers' matrix products on another device (`attach_offload`)
    offload: Option<Box<dyn crate::backend::LayerOffload>>,
    /// rank-1 weight patches (--patch)
    pub patches: Option<std::sync::Arc<crate::patch::Patches>>,
    /// set during `forward_tree`: per token (depth below the first token, parent index in the batch)
    tree: Option<Vec<(usize, Option<usize>)>>,
    /// KEEL KV-codec measurement (keel.rs; off unless CUBE_KEEL or the serve KEEL command sets it)
    pub keel: Option<crate::keel::Keel>,
    /// H folded into W_v, b_v and W_o (`set_fold_h`): V lives in the Hadamard domain, per layer (W_v', b_v', W_o') in f32
    fold: Option<std::sync::Arc<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>>>,
    /// the folded matrices carry H (false: the control - the same f32 matrices and arithmetic without H)
    fold_h: bool,
    /// Some: every layer's input-normed rows and attention outputs (the last <= 8 rows of each forward) are kept here,
    /// for `fold_layer_check`
    pub fold_cap: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    /// full-attention layers' KV mirrored on another device (`attach_kv_device`)
    kvdev: Option<Box<dyn crate::backend::KvDevice>>,
    /// decode attention there: 0 off (this engine), 1 every row exact (f16), 2 KEEL codes + exact sinks and hot window
    kvmode: u8,
    /// prompts (n > 1, nothing KEEL-coded) attend there too
    kv_prefill: bool,
    /// decode steps that wanted the device and fell back to this engine
    kv_fallbacks: u64,
    /// per layer, the rotated query of the last token of the last forward (KEEL SCORE)
    last_q: Vec<Vec<f32>>,
    /// when Some (one Vec per layer): gpt-oss expert choices of every token forwarded, top-k ids in selection order
    pub route_log: Option<Vec<Vec<u16>>>,
    /// gpt-oss on the device's row-independent kernels for every forward (prefill and decode): the cache lives there
    lm: Option<Box<dyn crate::backend::LmDevice>>,
    /// the output layer's stream, kept after its first read on the `lm` path
    lm_head_cache: Option<Vec<u8>>,
    /// host time on the `lm` path since the last `lm_stats`: embedding, device forward, final norm + output layer (ms),
    /// and the forwards / tokens counted
    lm_t: [f64; 3],
    lm_n: [u64; 2],
    /// conversation ledger: restore points (sliding rings and KEEL's exact hot rows as they were at chosen positions)
    ring_marks: Vec<ledger::Mark>,
    /// sliding rings hold valid rows only from this position on (a ledger restore wrote just the window)
    ring_floor: usize,
}

impl Engine {
    /// Open a vault. A size-level vault whose precision gate FAILED (`cube gate --write`) is refused: its output is
    /// further from the lossless model than its level allows. `open_ungated` skips that check (the gate itself, tests).
    pub fn open(vault: Vault, opt: Options) -> Result<Engine> {
        if let Some(p) = vault.meta().precision.as_ref().filter(|p| !p.passed && !opt.allow_failed_gate) {
            anyhow::bail!(
                "this {} vault failed its precision gate (mean KL {:.4} nats, limit {}; top token agrees {:.1}%, limit {:.0}%): use a higher level, or run it anyway with --allow-failed-gate",
                vault.meta().level.as_deref().unwrap_or("size-level"), p.mean_kl, p.limit_kl, 100.0 * p.top1, 100.0 * p.limit_top1
            );
        }
        Self::open_ungated(vault, opt)
    }

    pub fn open_ungated(vault: Vault, opt: Options) -> Result<Engine> {
        let m = vault.meta().clone();
        ensure!(m.arch != Arch::Qwen4Moe && m.arch != Arch::Graph, "{:?} vaults run on their own engine (cube_engine::open_cpu)", m.arch);
        ensure!(m.layer_resident.len > 0, "vault has no layer layout");
        ensure!(m.heads % m.kv_heads == 0, "heads {} not a multiple of kv_heads {}", m.heads, m.kv_heads);
        let (hd, kvd) = (m.head_dim, m.kv_heads * m.head_dim);
        ensure!(!opt.kv16 || kvd % 8 == 0, "fp16 KV needs kv_heads * head_dim divisible by 8");
        let half = hd / 2;
        let ctx = opt.ctx;
        let (cos, sin) = rope_tables(&m, &vault.manifest.rope_inv, ctx)?;
        // KV
        let mut kv = Vec::with_capacity(m.layers);
        let mut has_ring = false;
        for l in 0..m.layers {
            let sliding = m.gptoss.as_ref().map_or(false, |g| g.sliding_window > 0 && g.layer_sliding.get(l).copied() == Some(1));
            let sw = m.gptoss.as_ref().map_or(0, |g| g.sliding_window);
            let cap = if sliding && sw + opt.kv_margin < ctx { sw + opt.kv_margin } else { ctx };
            has_ring |= cap < ctx;
            kv.push(KvLayer {
                cap,
                kv: if opt.kv16 {
                    Kv::F16 { k: vec![0; cap * kvd], v: vec![0; cap * kvd] }
                } else {
                    Kv::F32 { k: vec![0.0; cap * kvd], v: vec![0.0; cap * kvd] }
                },
            });
        }
        let kv_bytes: f64 = kv.iter().map(|l| 2.0 * (l.cap * kvd) as f64 * if opt.kv16 { 2.0 } else { 4.0 }).sum();
        // pinned streams are read direct (they live in our RAM: a cached copy would be a second one)
        let io = crate::store::Io::for_vault(&vault, &opt, opt.io_mode != IoMode::Buffered)?;
        let mut store = StreamStore::new(&vault, &m, opt.resident_mb * 1e6, kv_bytes, io.clone())?;
        store.choose_streaming(&m, opt.io_mode);
        let experts = if let Some(mo) = &m.moe {
            let budget = if opt.expert_cache_mb > 0.0 { opt.expert_cache_mb * 1e6 } else { (opt.resident_mb * 1e6 - store.pinned_bytes() as f64).max(0.0) };
            Some(ExpertCache::new(&vault, mo, m.layers, budget, io.buffered_only()).with_read_threads(opt.expert_read_threads).with_hot(opt.hot_dir.as_deref(), &vault, &m)?.with_warm_io(io.clone()))
        } else {
            None
        };
        let embed = Embed::open(&vault, &m)?;
        let m_layers = m.layers;
        Ok(Engine {
            abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            logits: vec![0.0; m.vocab],
            vault,
            m,
            opt,
            half,
            cos,
            sin,
            kv,
            has_ring,
            pos: 0,
            store,
            experts,
            embed,
            all_logits: Vec::new(),
            dump_hidden: None,
            timing: Timing::default(),
            prefix: None,
            head: None,
            offload: None,
            patches: None,
            tree: None,
            keel: crate::keel::KeelCfg::from_env().map(|c| crate::keel::Keel::new(c, m_layers)),
            fold: None,
            fold_h: false,
            fold_cap: None,
            kvdev: None,
            kvmode: 0,
            kv_prefill: true,
            kv_fallbacks: 0,
            last_q: vec![Vec::new(); m_layers],
            route_log: None,
            lm: None,
            ring_marks: Vec::new(),
            ring_floor: 0,
            lm_head_cache: None,
            lm_t: [0.0; 3],
            lm_n: [0; 2],
        })
    }

    /// Fold the orthonormal Walsh-Hadamard transform H (keel::fwht, per head) into the value and output projections:
    /// W_v' = H W_v, b_v' = H b_v (per KV head), W_o' = W_o diag(H) (per query head). The cache then holds V' = H V, the
    /// attention output is H att, and W_o' takes it back: the same model (f32 weights, folded in f64), with no transform
    /// left at KEEL coding or decode (codes identical: y = H (v - mu) either way). Off: the vault's matrices again.
    /// Empty cache only (rows written unfolded would mix domains); not with an offload device, a device forward or patches.
    pub fn set_fold_h(&mut self, on: bool) -> Result<String> {
        self.set_fold(if on { 1 } else { 0 })
    }

    /// 0: off; 1: H folded (`set_fold_h`); 2: the control - W_v, b_v, W_o as the same f32 matrices through the same f32
    /// matvec, without H (separates the fold from the change of matvec arithmetic)
    pub fn set_fold(&mut self, mode: u8) -> Result<String> {
        let with_h = mode == 1;
        if mode == 0 {
            self.fold = None;
            self.fold_h = false;
            if let Some(d) = self.kvdev.as_mut() {
                d.set_fold(false);
            }
            return Ok("fold off".into());
        }
        ensure!(self.pos == 0, "fold H on an empty cache only");
        ensure!(self.offload.is_none() && self.lm.is_none() && self.patches.is_none() && self.prefix.is_none(), "fold H: not with an offload device, a device forward, a prefix or patches");
        let m = self.m.clone();
        let (hid, hd, nh, nkv) = (m.hidden, m.head_dim, m.heads, m.kv_heads);
        ensure!(hd.is_power_of_two(), "fold H needs a power-of-two head dim");
        let (qd, kvd) = (nh * hd, nkv * hd);
        let t0 = Instant::now();
        // the orthonormal H of keel::fwht (Sylvester order, 1/sqrt(n)) in f64
        let fwht64 = |x: &mut [f64]| {
            let n = x.len();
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
            let s = 1.0 / (n as f64).sqrt();
            x.iter_mut().for_each(|a| *a *= s);
        };
        let fwht64 = |x: &mut [f64]| {
            if with_h {
                fwht64(x);
            }
        };
        let mut layers = Vec::with_capacity(m.layers);
        for l in 0..m.layers {
            let blob = self.vault.read_stream(l)?;
            let subs = stream::sub_blobs(&blob)?;
            let wv = crate::kernels::mat_of(m.codec, subs[2])?.dense_f32().context("fold H: bf16 huffman4 / rans4 matrices only")?;
            let wo = crate::kernels::mat_of(m.codec, subs[3])?.dense_f32().context("fold H: bf16 huffman4 / rans4 matrices only")?;
            ensure!(wv.len() == kvd * hid && wo.len() == hid * qd, "fold H: layer {l} matrix shapes");
            let rl = self.vault.layer_resident(l);
            let bv: Vec<f32> = m.layer_resident.bv.map_or(vec![0f32; kvd], |o| rl[o..o + kvd].to_vec());
            // W_v' columns per KV head: H over each column's 64 rows
            let mut wv2 = vec![0f32; kvd * hid];
            wv2.par_chunks_mut(hd * hid).enumerate().for_each(|(h, blk)| {
                let mut col = vec![0f64; hd];
                for c in 0..hid {
                    for i in 0..hd {
                        col[i] = wv[(h * hd + i) * hid + c] as f64;
                    }
                    fwht64(&mut col);
                    for i in 0..hd {
                        blk[i * hid + c] = col[i] as f32;
                    }
                }
            });
            let mut bv2 = vec![0f32; kvd];
            for h in 0..nkv {
                let mut x: Vec<f64> = bv[h * hd..(h + 1) * hd].iter().map(|&a| a as f64).collect();
                fwht64(&mut x);
                for i in 0..hd {
                    bv2[h * hd + i] = x[i] as f32;
                }
            }
            // W_o' rows: H over each query head's 64 columns (H symmetric)
            let mut wo2 = vec![0f32; hid * qd];
            wo2.par_chunks_mut(qd).enumerate().for_each(|(r, row)| {
                let mut x = vec![0f64; hd];
                for hh in 0..nh {
                    for i in 0..hd {
                        x[i] = wo[r * qd + hh * hd + i] as f64;
                    }
                    fwht64(&mut x);
                    for i in 0..hd {
                        row[hh * hd + i] = x[i] as f32;
                    }
                }
            });
            layers.push((wv2, bv2, wo2));
        }
        self.fold = Some(std::sync::Arc::new(layers));
        self.fold_h = with_h;
        if let Some(d) = self.kvdev.as_mut() {
            d.set_fold(with_h);
        }
        let mb = m.layers * (kvd * hid + kvd + hid * qd) * 4;
        Ok(format!(
            "{}: W_v', b_v', W_o' for {} layers in f32 ({:.0} MB), {:.1} s",
            if with_h { "fold H on" } else { "control (the same f32 matrices and matvec, no H)" },
            m.layers,
            mb as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        ))
    }

    /// The fold checked one layer at a time on captured inputs (`fold_cap` of an unfolded forward: per layer, input-normed
    /// rows x and attention outputs att), against f64 references of the vault's matrices: v' = W_v' x + b_v' vs
    /// H (W_v x + b_v), and W_o' (H att) vs W_o att. The control rows: the vault's matrices through the same f32 matvec.
    /// Per layer: [fold V, fold O, control V, control O] relative errors ||got - ref|| / ||ref||. Needs fold H on.
    pub fn fold_layer_check(&self, caps: &[(Vec<f32>, Vec<f32>)]) -> Result<Vec<[f64; 4]>> {
        let f = self.fold.as_ref().filter(|_| self.fold_h).context("fold_layer_check: fold H is off")?;
        let m = &self.m;
        let (hid, hd, nh, nkv) = (m.hidden, m.head_dim, m.heads, m.kv_heads);
        let (qd, kvd) = (nh * hd, nkv * hd);
        ensure!(caps.len() == m.layers, "fold_layer_check: {} captured layers, the model has {}", caps.len(), m.layers);
        let h64 = |x: &mut [f64]| {
            let n = x.len();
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
            let s = 1.0 / (n as f64).sqrt();
            x.iter_mut().for_each(|a| *a *= s);
        };
        let mv64 = |w: &[f32], rows: usize, cols: usize, x: &[f32], n: usize| -> Vec<f64> {
            let mut y = vec![0f64; n * rows];
            y.par_chunks_mut(rows).enumerate().for_each(|(t, yt)| {
                for r in 0..rows {
                    yt[r] = (0..cols).map(|c| w[r * cols + c] as f64 * x[t * cols + c] as f64).sum();
                }
            });
            y
        };
        let rel = |got: &[f32], r: &[f64]| -> f64 {
            let (mut d2, mut n2) = (0f64, 0f64);
            for (g, x) in got.iter().zip(r) {
                d2 += (*g as f64 - x) * (*g as f64 - x);
                n2 += x * x;
            }
            (d2 / n2.max(1e-300)).sqrt()
        };
        let mut out = Vec::with_capacity(m.layers);
        for (l, (xs, att)) in caps.iter().enumerate() {
            let n = xs.len() / hid;
            let blob = self.vault.read_stream(l)?;
            let subs = stream::sub_blobs(&blob)?;
            let wv = crate::kernels::mat_of(m.codec, subs[2])?.dense_f32().context("bf16 matrices only")?;
            let wo = crate::kernels::mat_of(m.codec, subs[3])?.dense_f32().context("bf16 matrices only")?;
            let rl = self.vault.layer_resident(l);
            let bv: Vec<f32> = m.layer_resident.bv.map_or(vec![0f32; kvd], |o| rl[o..o + kvd].to_vec());
            // references (f64): H (W_v x + b_v) and W_o att
            let mut vref = mv64(&wv, kvd, hid, xs, n);
            for t in 0..n {
                for i in 0..kvd {
                    vref[t * kvd + i] += bv[i] as f64;
                }
            }
            let vplain = vref.clone();
            for c in vref.chunks_mut(hd) {
                h64(c);
            }
            let oref = mv64(&wo, hid, qd, att, n);
            // the folded path as the engine runs it: f32 matvec, f32 bias add
            let mut vf = vec![0f32; n * kvd];
            mv_f32(&f[l].0, kvd, hid, xs, &mut vf, n);
            add_bias(&mut vf, n, kvd, Some(&f[l].1[..]));
            let mut atth: Vec<f32> = Vec::with_capacity(att.len());
            for c in att.chunks(hd) {
                let mut x: Vec<f64> = c.iter().map(|&a| a as f64).collect();
                h64(&mut x);
                atth.extend(x.iter().map(|&a| a as f32));
            }
            let mut of = vec![0f32; n * hid];
            mv_f32(&f[l].2, hid, qd, &atth, &mut of, n);
            // the control: the vault's matrices through the same f32 matvec
            let mut vc = vec![0f32; n * kvd];
            mv_f32(&wv, kvd, hid, xs, &mut vc, n);
            add_bias(&mut vc, n, kvd, Some(&bv[..]));
            let mut oc = vec![0f32; n * hid];
            mv_f32(&wo, hid, qd, att, &mut oc, n);
            out.push([rel(&vf, &vref), rel(&of, &oref), rel(&vc, &vplain), rel(&oc, &oref)]);
        }
        Ok(out)
    }

    /// Mirror the full-attention layers' KV on `d` (from position 0: attach before the first forward). Decode attention
    /// moves there with the serve command `KVDEV F16` / `KVDEV KEEL`; prompts attend there at once.
    pub fn attach_kv_device(&mut self, d: Box<dyn crate::backend::KvDevice>) {
        self.kvdev = Some(d);
        self.pos = 0;
    }
    /// RoPE tables (cos, sin: position x half) and half
    pub fn rope_tables(&self) -> (&[f32], &[f32], usize) {
        (&self.cos, &self.sin, self.half)
    }
    /// layers whose KV holds every position (not a sliding ring): the ones KEEL codes and a KV device mirrors
    pub fn full_layers(&self) -> Vec<usize> {
        (0..self.m.layers).filter(|&l| !self.is_sliding(l) && self.kv[l].cap >= self.opt.ctx).collect()
    }
    fn is_sliding(&self, l: usize) -> bool {
        self.m.gptoss.as_ref().map_or(false, |g| g.sliding_window > 0 && g.layer_sliding.get(l).copied() == Some(1))
    }

    // ---------------------------------------------------------------- layer-major rebuild (cube-gpu rebuild.rs)
    /// Embedding rows of `toks` into `out` (n x hidden), read by `threads` threads.
    pub fn embed_rows(&self, toks: &[u32], out: &mut [f32], threads: usize) -> Result<()> {
        let hid = self.m.hidden;
        ensure!(out.len() >= toks.len() * hid, "embed_rows: output smaller than the tokens");
        if toks.is_empty() {
            return Ok(());
        }
        let (emb, v) = (&self.embed, &self.vault);
        let chunk = toks.len().div_ceil(threads.max(1)).max(1);
        let res: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = toks
                .chunks(chunk)
                .zip(out.chunks_mut(chunk * hid))
                .map(|(tk, o)| {
                    s.spawn(move || -> Result<()> {
                        for (i, &x) in tk.iter().enumerate() {
                            emb.row(v, x as usize, &mut o[i * hid..(i + 1) * hid])?;
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("embedding thread panicked")))).collect()
        });
        for r in res {
            r?;
        }
        Ok(())
    }
    /// layer `l` attends over a sliding window (gpt-oss)
    pub fn is_sliding_layer(&self, l: usize) -> bool {
        self.is_sliding(l)
    }
    /// KV rows layer `l` keeps (a ring of this many for sliding layers when shorter than the context)
    pub fn kv_capacity(&self, l: usize) -> usize {
        if self.lm.is_some() {
            return self.opt.ctx;
        }
        self.kv[l].cap
    }
    /// Write fp16 K/V rows of layer `l` for positions p0.. (n x kv_heads x head_dim each) into the cache - ring slots for
    /// a sliding ring - and mirror full-attention rows on the KV device.
    pub fn put_kv_rows(&mut self, l: usize, p0: usize, k: &[u16], v: &[u16]) -> Result<()> {
        if let Some(d) = self.lm.as_mut() {
            return d.put_rows16(l, p0, k, v);
        }
        let kvd = self.m.kv_heads * self.m.head_dim;
        let n = k.len() / kvd;
        ensure!(v.len() == k.len() && n * kvd == k.len(), "put_kv_rows: K and V rows differ");
        ensure!(p0 + n <= self.opt.ctx, "put_kv_rows: past the context");
        let cap = self.kv[l].cap;
        let ring = cap < self.opt.ctx;
        ensure!(n <= cap, "put_kv_rows: {n} rows into a ring of {cap}");
        for i in 0..n {
            let p = p0 + i;
            let slot = (if ring { p % cap } else { p }) * kvd;
            let (kr, vr) = (&k[i * kvd..(i + 1) * kvd], &v[i * kvd..(i + 1) * kvd]);
            match &mut self.kv[l].kv {
                Kv::F16 { k: kc, v: vc } => {
                    kc[slot..slot + kvd].copy_from_slice(kr);
                    vc[slot..slot + kvd].copy_from_slice(vr);
                }
                Kv::F32 { k: kc, v: vc } => {
                    for d in 0..kvd {
                        kc[slot + d] = f16_to_f32(kr[d]);
                        vc[slot + d] = f16_to_f32(vr[d]);
                    }
                }
            }
        }
        if !self.is_sliding(l) && !ring {
            if let Some(d) = self.kvdev.as_mut() {
                d.put_rows16(l, p0, kvd, k, v)?;
            }
        }
        Ok(())
    }
    /// Cached rows [lo, hi) of layer l as f32 (one device read on the `lm` path).
    pub fn kv_rows(&self, l: usize, lo: usize, hi: usize, k: &mut [f32], v: &mut [f32]) {
        let kvd = self.m.kv_heads * self.m.head_dim;
        if let Some(d) = self.lm.as_ref() {
            if d.kv_rows(l, lo, hi, k, v).is_err() {
                k[..(hi - lo) * kvd].fill(f32::NAN);
                v[..(hi - lo) * kvd].fill(f32::NAN);
            }
            return;
        }
        for p in lo..hi {
            self.kv_row(l, p, &mut k[(p - lo) * kvd..(p - lo + 1) * kvd], &mut v[(p - lo) * kvd..(p - lo + 1) * kvd]);
        }
    }
    /// One cached row (positions of a ring layer are taken modulo its size), as f32.
    pub fn kv_row(&self, l: usize, p: usize, k: &mut [f32], v: &mut [f32]) {
        let kvd = self.m.kv_heads * self.m.head_dim;
        if let Some(d) = self.lm.as_ref() {
            if d.kv_rows(l, p, p + 1, &mut k[..kvd], &mut v[..kvd]).is_err() {
                k[..kvd].fill(f32::NAN);
                v[..kvd].fill(f32::NAN);
            }
            return;
        }
        let cap = self.kv[l].cap;
        let slot = (if cap < self.opt.ctx { p % cap } else { p }) * kvd;
        match &self.kv[l].kv {
            Kv::F16 { k: kc, v: vc } => {
                for d in 0..kvd {
                    k[d] = f16_to_f32(kc[slot + d]);
                    v[d] = f16_to_f32(vc[slot + d]);
                }
            }
            Kv::F32 { k: kc, v: vc } => {
                k[..kvd].copy_from_slice(&kc[slot..slot + kvd]);
                v[..kvd].copy_from_slice(&vc[slot..slot + kvd]);
            }
        }
    }
    /// KEEL's frozen means of layer `l` over rows [lo, hi): pre-RoPE keys and values, as `KEEL AGE` computes them.
    pub fn keel_means(&self, l: usize, lo: usize, hi: usize) -> (Vec<f32>, Vec<f32>) {
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let kvd = nkv * hd;
        let rope = KeelRope { cos: &self.cos, sin: &self.sin, half: self.half };
        let (mut ka, mut va) = (vec![0f32; (hi - lo) * kvd], vec![0f32; (hi - lo) * kvd]);
        self.kv_rows(l, lo, hi, &mut ka, &mut va);
        let (mut mk, mut mv) = (vec![0f64; kvd], vec![0f64; kvd]);
        for p in lo..hi {
            let mut k = ka[(p - lo) * kvd..(p - lo + 1) * kvd].to_vec();
            let v = &va[(p - lo) * kvd..(p - lo + 1) * kvd];
            for h in 0..nkv {
                crate::keel::Rope::apply(&rope, p, &mut k[h * hd..(h + 1) * hd], true);
            }
            for d in 0..kvd {
                mk[d] += k[d] as f64;
                mv[d] += v[d] as f64;
            }
        }
        let c = (hi - lo).max(1) as f64;
        (mk.iter().map(|x| (x / c) as f32).collect(), mv.iter().map(|x| (x / c) as f32).collect())
    }
    /// KEEL level indices of rows [lo, hi) of layer `l` under `cfg` with frozen means `mu` (`keel_means`): keys, then
    /// values, kv_heads x head_dim per row, coded exactly as `KEEL AGE` codes them (pre- or post-RoPE keys; the whole
    /// mean, i.e. no top-k pair mask).
    pub fn keel_code_rows(&self, l: usize, lo: usize, hi: usize, cfg: &crate::keel::KeelCfg, mu: &(Vec<f32>, Vec<f32>)) -> (Vec<u8>, Vec<u8>) {
        use crate::keel::{code_into, code_into_t, Rope, Q};
        let vfold = cfg.vfold || self.fold_h;
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let kvd = nkv * hd;
        let rope = KeelRope { cos: &self.cos, sin: &self.sin, half: self.half };
        let (mk, mv) = mu;
        let (mut kc, mut vc) = (vec![0u8; (hi - lo) * kvd], vec![0u8; (hi - lo) * kvd]);
        let (mut ka, mut va) = (vec![0f32; (hi - lo) * kvd], vec![0f32; (hi - lo) * kvd]);
        self.kv_rows(l, lo, hi, &mut ka, &mut va);
        for p in lo..hi {
            let o = (p - lo) * kvd;
            let (mut k, mut v) = (ka[o..o + kvd].to_vec(), va[o..o + kvd].to_vec());
            for h in 0..nkv {
                let s = h * hd..(h + 1) * hd;
                if cfg.k != Q::Exact {
                    let x = &mut k[s.clone()];
                    if cfg.post {
                        let mut rmu = mk[s.clone()].to_vec();
                        rope.apply(p, &mut rmu, false);
                        x.iter_mut().zip(&rmu).for_each(|(a, m)| *a -= m);
                    } else {
                        rope.apply(p, x, true);
                        x.iter_mut().zip(&mk[s.clone()]).for_each(|(a, m)| *a -= m);
                    }
                    code_into(x, cfg.k, &mut kc[o + s.start..o + s.end]);
                }
                if cfg.v != Q::Exact {
                    let x = &mut v[s.clone()];
                    x.iter_mut().zip(&mv[s.clone()]).for_each(|(a, m)| *a -= m);
                    code_into_t(x, cfg.v, &mut vc[o + s.start..o + s.end], !vfold);
                }
            }
        }
        (kc, vc)
    }
    /// After a rebuild of `n` tokens wrote the cache: the last token's logits from its final hidden state (final norm +
    /// lm_head, as `forward` does), position n, and KEEL coding of the rows past its hot window when KEEL is on.
    /// The expert caches as a prompt read through them would have left them (`ExpertCache::warm`), from scores by key;
    /// None without an expert cache.
    pub fn warm_experts(&mut self, score: &[f32]) -> Option<Result<String>> {
        let c = self.experts.as_mut()?;
        Some(c.warm(score).map(|w| w.text()))
    }

    /// Scores for `warm_experts` from per-layer routing counts over `tokens` tokens (a GPU rebuild's): uses per token
    /// times 32, the frequency a use on every token reaches right after the cache's halving (every 32 tokens).
    pub fn expert_scores(&self, counts: &[Vec<u32>], tokens: usize) -> Option<Vec<f32>> {
        let t = tokens.max(1) as f32;
        let per: Vec<Vec<f32>> = counts.iter().map(|row| row.iter().map(|&n| 32.0 * n as f32 / t).collect()).collect();
        self.expert_scores_by_layer(&per)
    }

    /// Scores for `warm_experts` from per-layer, per-expert scores (dense layers skipped).
    pub fn expert_scores_by_layer(&self, per: &[Vec<f32>]) -> Option<Vec<f32>> {
        let c = self.experts.as_ref()?;
        let mut s = vec![0f32; c.freq().len()];
        for (l, row) in per.iter().enumerate() {
            if self.m.moe.as_ref().and_then(|mo| mo.slot(l)).is_none() {
                continue;
            }
            for (e, &x) in row.iter().enumerate() {
                let k = c.key(l, e);
                if k < s.len() {
                    s[k] = x;
                }
            }
        }
        Some(s)
    }

    /// (device experts, RAM experts, held by both, device experts ranked below a RAM expert): ExpertCache::placement
    pub fn expert_placement(&self) -> Option<(usize, usize, usize, usize)> {
        self.experts.as_ref().map(|c| c.placement())
    }

    /// the background RAM fill of the last warm-up (None: none)
    pub fn warm_status(&self) -> Option<String> {
        self.experts.as_ref().and_then(|c| c.warm_status())
    }

    /// wait for the background RAM fill and keep what it read
    pub fn warm_wait(&mut self) {
        if let Some(c) = self.experts.as_mut() {
            c.warm_wait();
        }
    }

    /// the expert cache's use frequencies (by key), for the ledger
    pub fn expert_freq(&self) -> Option<Vec<f32>> {
        self.experts.as_ref().map(|c| c.freq().to_vec())
    }

    pub fn finish_rebuild(&mut self, n: usize, h_last: &[f32]) -> Result<()> {
        let m = self.m.clone();
        ensure!(h_last.len() == m.hidden && n <= self.opt.ctx, "finish_rebuild: shapes");
        let mut xn = vec![0f32; m.hidden];
        kernels::rmsnorm(&mut xn, h_last, self.vault.final_norm(), m.rms_eps as f32);
        if let Some(hd) = self.head.as_mut() {
            hd.logits(&xn, 1, &mut self.logits)?;
        } else {
            let blob = self.vault.read_stream(m.lm_head_stream)?;
            let subs = stream::sub_blobs(&blob)?;
            let head = self.mat(subs[0])?;
            head.mv(&xn, &mut self.logits, 1);
        }
        self.pos = n;
        if self.keel.is_some() {
            self.keel_age(0);
        }
        Ok(())
    }

    /// KEEL: code the rows that leave the hot window before `n` new tokens run (full-attention layers only; sliding
    /// rings and layers held by another device are left exact).
    fn keel_age(&mut self, n: usize) {
        let vfold = self.fold_h;
        let Some(kl) = self.keel.as_mut() else { return };
        kl.cfg.vfold = vfold;
        if self.prefix.is_some() || self.tree.is_some() {
            return;
        }
        let upto = (self.pos + n).saturating_sub(kl.cfg.window).min(self.pos);
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let rope = KeelRope { cos: &self.cos, sin: &self.sin, half: self.half };
        let post = kl.cfg.post;
        let lv = match (kl.cfg.k, kl.cfg.v) {
            (crate::keel::Q::Levels(a), crate::keel::Q::Levels(b)) => Some((a, b)),
            _ => None,
        };
        let mut err: Option<anyhow::Error> = None;
        for l in 0..self.m.layers {
            let sliding = self.m.gptoss.as_ref().map_or(false, |g| g.sliding_window > 0 && g.layer_sliding.get(l).copied() == Some(1));
            if sliding || self.kv[l].cap < self.opt.ctx {
                continue;
            }
            let mut rows = KeelRows { kv: &mut self.kv[l].kv, kvd: nkv * hd };
            match (self.kvdev.as_mut(), lv) {
                (Some(d), Some((lk, lvv))) => {
                    let first = kl.mu(l).is_none();
                    let mut emit = |p: usize, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32]| {
                        if err.is_none() {
                            if let Err(e) = d.put_coded(l, p, lk, lvv, post, kc, ks, vc, vs) {
                                err = Some(e);
                            }
                        }
                    };
                    kl.age_emit(l, upto, nkv, hd, &mut rows, &rope, Some(&mut emit));
                    if first {
                        if let Some((mk, mv)) = kl.mu(l) {
                            if let Err(e) = d.set_mu(l, mk, mv) {
                                err.get_or_insert(e);
                            }
                        }
                    }
                }
                _ => kl.age(l, upto, nkv, hd, &mut rows, &rope),
            }
        }
        if let Some(e) = err {
            // the device copy of the codes is incomplete: decode attention stays here
            eprintln!("kv device: KEEL codes not mirrored ({e:#}); decode attention stays on the CPU");
            self.kvmode = 0;
        }
    }

    pub fn has_ring(&self) -> bool {
        self.has_ring
    }
    /// how streams are read (direct or buffered, threads x piece size)
    pub fn io_describe(&self) -> String {
        self.store.io().describe()
    }
    /// bytes of layer streams the offload device holds (never read from disk)
    pub fn device_bytes(&self) -> u64 {
        self.store.device_bytes()
    }
    pub fn pinned_bytes(&self) -> u64 {
        self.store.pinned_bytes()
    }
    pub fn expert_read_ms(&self) -> f64 {
        self.experts.as_ref().map_or(0.0, |e| e.read_ms)
    }
    pub fn expert_stats(&self) -> Option<(u64, u64, usize)> {
        self.experts.as_ref().map(|e| (e.hits, e.misses, e.capacity()))
    }

    /// Move the position back (keeps the KV cache up to `p`). Fails for a sliding ring rolled back past its margin.
    pub fn set_pos(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "setpos {p} beyond position {}", self.pos);
        ensure!(self.lm.is_some() || !self.has_ring || self.pos - p <= self.opt.kv_margin, "ring {p} (pos {}, rollback limit {})", self.pos, self.opt.kv_margin);
        let sw = self.m.gptoss.as_ref().map_or(0, |g| g.sliding_window);
        ensure!(!self.has_ring || self.ring_floor == 0 || p >= self.ring_floor + sw, "ring {p}: rows before {} were not restored", self.ring_floor);
        self.pos = p;
        if let Some(k) = self.keel.as_mut() {
            k.truncate(p);
        }
        if let Some(d) = self.kvdev.as_mut() {
            d.truncate(p);
        }
        Ok(())
    }

    /// Tree verification: run a tree of tokens in one weight pass. `parent[i]`: index of token i's parent in `tok`
    /// (None: it follows the cache directly; must be token 0 only). Token i sits at position pos + depth(i), in a scratch
    /// KV slot, and attends to the cache plus its ancestors. Logits for every token (`all_logits`). The position does
    /// not move: `commit_tree` keeps the accepted branch. Not for sliding-window rings or a GPU layer prefix.
    pub fn forward_tree(&mut self, tok: &[u32], parent: &[Option<usize>]) -> Result<()> {
        let n = tok.len();
        ensure!(parent.len() == n && n > 0 && parent[0].is_none(), "tree: token 0 is the root");
        ensure!(!self.has_ring && self.prefix.is_none(), "tree verification needs a full KV cache on the CPU engine");
        let mut tr: Vec<(usize, Option<usize>)> = Vec::with_capacity(n);
        for i in 0..n {
            let d = match parent[i] {
                None => {
                    ensure!(i == 0, "tree: token {i} has no parent");
                    0
                }
                Some(p) => {
                    ensure!(p < i, "tree: parent {p} of token {i} must come before it");
                    tr[p].0 + 1
                }
            };
            tr.push((d, parent[i]));
        }
        let pos0 = self.pos;
        if let Some(d) = self.kvdev.as_mut() {
            // tree slots and the committed branch are not mirrored: the device copy ends here (decode falls back)
            d.truncate(pos0);
        }
        self.tree = Some(tr);
        let r = self.forward(tok, 2, false);
        self.tree = None;
        self.pos = pos0;
        r
    }

    /// Keep the branch `path` (indices into the last `forward_tree` batch, root first, each the parent of the next):
    /// its KV entries move to consecutive slots after the current position, which advances by `path.len()`.
    pub fn commit_tree(&mut self, path: &[usize]) -> Result<()> {
        let pos0 = self.pos;
        ensure!(pos0 + path.len() <= self.opt.ctx, "tree commit beyond the context");
        let kvd = self.m.kv_heads * self.m.head_dim;
        for (j, &src) in path.iter().enumerate() {
            ensure!(src >= j, "tree path out of order");
            if src == j {
                continue;
            }
            let (s, d) = ((pos0 + src) * kvd, (pos0 + j) * kvd);
            for kvl in self.kv.iter_mut() {
                match &mut kvl.kv {
                    Kv::F32 { k, v } => {
                        k.copy_within(s..s + kvd, d);
                        v.copy_within(s..s + kvd, d);
                    }
                    Kv::F16 { k, v } => {
                        k.copy_within(s..s + kvd, d);
                        v.copy_within(s..s + kvd, d);
                    }
                }
            }
        }
        self.pos = pos0 + path.len();
        Ok(())
    }

    /// Run `tok` (n tokens) through the model at the current position. `logits`: 0 none, 1 last token, 2 every token.
    pub fn forward(&mut self, tok: &[u32], logits: u8, dump: bool) -> Result<()> {
        if self.lm.is_some() {
            return self.forward_lm(tok, logits);
        }
        let n = tok.len();
        let m = self.m.clone();
        let hid = m.hidden;
        ensure!(self.pos + n <= self.opt.ctx, "context full ({} + {n} > {})", self.pos, self.opt.ctx);
        self.keel_age(n);
        let mut h = vec![0f32; n * hid];
        for (t, &x) in tok.iter().enumerate() {
            self.embed.row(&self.vault, x as usize, &mut h[t * hid..(t + 1) * hid])?;
        }
        self.timing = Timing::default();
        let mut dumps = if dump { Some(Vec::with_capacity(m.layers * hid)) } else { None };
        let pos0 = self.pos;
        let l0 = match self.prefix.as_mut() {
            Some(p) => {
                let t0 = Instant::now();
                p.run(&mut h, n, pos0, dumps.as_mut())?;
                self.timing.comp_ms += t0.elapsed().as_secs_f64() * 1e3;
                p.layers().min(m.layers)
            }
            None => 0,
        };
        // the output layer's stream is read only when it runs here
        let ns = m.layers + usize::from(logits > 0 && self.head.is_none());
        let sid = |i: usize| if i < m.layers { i } else { m.lm_head_stream };
        let next_of = |i: usize, st: &StreamStore| -> Option<usize> {
            ((i + 1)..ns).map(sid).find(|&s| !st.is_pinned(s)).or_else(|| (l0..m.layers).find(|&s| !st.is_pinned(s)))
        };
        // the next `io_ahead` unpinned streams after schedule index i (lm_head has index m.layers)
        let ahead = self.opt.io_ahead.max(1);
        let upcoming = |i: usize, st: &StreamStore| -> Vec<usize> {
            let mut v = Vec::with_capacity(ahead);
            let mut idx = i;
            while v.len() < ahead {
                match next_of(idx, st) {
                    Some(s) if !v.contains(&s) => {
                        v.push(s);
                        idx = if s < m.layers { s } else { m.layers };
                    }
                    _ => break,
                }
            }
            v
        };
        for l in l0..m.layers {
            let t0 = Instant::now();
            let up = upcoming(l, &self.store);
            let (blob, bytes, rms) = self.store.get(l, &up)?;
            self.timing.wait_ms += t0.elapsed().as_secs_f64() * 1e3;
            self.timing.read_ms += rms;
            self.timing.bytes_read += bytes;
            let t1 = Instant::now();
            self.layer(l, &blob, &mut h, n, pos0)?;
            self.timing.comp_ms += t1.elapsed().as_secs_f64() * 1e3;
            if let Some(d) = dumps.as_mut() {
                d.extend_from_slice(&h[(n - 1) * hid..n * hid]);
            }
        }
        self.dump_hidden = dumps;
        if logits > 0 {
            let t0 = Instant::now();
            let up = upcoming(ns - 1, &self.store);
            let fnrm = self.vault.final_norm();
            let eps = m.rms_eps as f32;
            let nl = if logits == 2 { n } else { 1 };
            let mut xn = vec![0f32; nl * hid];
            for t in 0..nl {
                let src = n - nl + t;
                kernels::rmsnorm(&mut xn[t * hid..(t + 1) * hid], &h[src * hid..(src + 1) * hid], fnrm, eps);
            }
            let mut t1 = Instant::now();
            if let Some(hd) = self.head.as_mut() {
                if logits == 2 {
                    self.all_logits.resize(n * m.vocab, 0.0);
                    hd.logits(&xn, n, &mut self.all_logits)?;
                    self.logits.copy_from_slice(&self.all_logits[(n - 1) * m.vocab..]);
                } else {
                    hd.logits(&xn, 1, &mut self.logits)?;
                }
            } else {
                let (blob, bytes, rms) = self.store.get(m.lm_head_stream, &up)?;
                self.timing.wait_ms += t0.elapsed().as_secs_f64() * 1e3;
                self.timing.read_ms += rms;
                self.timing.bytes_read += bytes;
                t1 = Instant::now();
                let subs = stream::sub_blobs(&blob)?;
                let head = self.mat(subs[0])?;
                if logits == 2 {
                    self.all_logits.resize(n * m.vocab, 0.0);
                    head.mv(&xn, &mut self.all_logits, n);
                    self.logits.copy_from_slice(&self.all_logits[(n - 1) * m.vocab..]);
                } else {
                    head.mv(&xn, &mut self.logits, 1);
                }
            }
            self.timing.lm_ms = t1.elapsed().as_secs_f64() * 1e3;
            self.timing.comp_ms += self.timing.lm_ms;
        }
        self.pos += n;
        Ok(())
    }

    /// Every forward on the device's row-independent kernels (`LmDevice`): prefill, decode and rebuild become one
    /// computation. gpt-oss only; the cache then lives on the device (no KEEL, no KV device, no CPU rows).
    pub fn attach_lm(&mut self, d: Box<dyn crate::backend::LmDevice>) -> Result<()> {
        ensure!(self.m.arch == Arch::Gptoss, "the device forward runs gpt-oss only");
        ensure!(self.keel.is_none() && self.kvdev.is_none() && self.prefix.is_none(), "the device forward replaces KEEL, the KV device and a GPU prefix");
        ensure!(self.pos == 0, "attach the device forward to an empty engine");
        self.lm = Some(d);
        Ok(())
    }
    pub fn lm_attached(&self) -> bool {
        self.lm.is_some()
    }
    pub fn lm_selfcheck(&mut self) -> Option<String> {
        self.lm.as_mut().map(|d| d.selfcheck())
    }

    pub fn lm_stats(&mut self) -> Option<String> {
        let (t, n) = (self.lm_t, self.lm_n);
        self.lm_t = [0.0; 3];
        self.lm_n = [0; 2];
        let c = n[0].max(1) as f64;
        self.lm.as_mut().map(|d| {
            format!(
                "{}\n    host per forward ({} forwards, {} tokens): embedding {:.1} ms, device forward {:.1} ms, final norm + output layer {:.1} ms",
                d.stats(),
                n[0],
                n[1],
                t[0] / c,
                t[1] / c,
                t[2] / c
            )
        })
    }

    fn forward_lm(&mut self, tok: &[u32], logits: u8) -> Result<()> {
        let n = tok.len();
        let m = self.m.clone();
        let hid = m.hidden;
        ensure!(n > 0, "no tokens");
        ensure!(self.pos + n <= self.opt.ctx, "context full ({} + {n} > {})", self.pos, self.opt.ctx);
        let t0 = std::time::Instant::now();
        let mut emb = vec![0f32; n * hid];
        self.embed_rows(tok, &mut emb, self.opt.threads.max(4))?;
        let all = logits == 2;
        let t1 = std::time::Instant::now();
        let hs = self.lm.as_mut().unwrap().forward(&emb, self.pos, n, all)?;
        let t2 = std::time::Instant::now();
        self.lm_t[0] += (t1 - t0).as_secs_f64() * 1e3;
        self.lm_t[1] += (t2 - t1).as_secs_f64() * 1e3;
        self.lm_n[0] += 1;
        self.lm_n[1] += n as u64;
        self.pos += n;
        if logits == 0 {
            return Ok(());
        }
        let r = self.lm_head_logits(&hs, n, all);
        self.lm_t[2] += t2.elapsed().as_secs_f64() * 1e3;
        r
    }

    fn lm_head_logits(&mut self, hs: &[f32], n: usize, all: bool) -> Result<()> {
        let m = self.m.clone();
        let hid = m.hidden;
        let nl = if all { n } else { 1 };
        ensure!(hs.len() == nl * hid, "device forward returned {} values", hs.len());
        let (fnrm, eps) = (self.vault.final_norm(), m.rms_eps as f32);
        let mut xn = vec![0f32; nl * hid];
        for t in 0..nl {
            kernels::rmsnorm(&mut xn[t * hid..(t + 1) * hid], &hs[t * hid..(t + 1) * hid], fnrm, eps);
        }
        // the output layer on the device when it holds it
        if let Some(d) = self.lm.as_mut() {
            if all {
                self.all_logits.resize(n * m.vocab, 0.0);
                if d.logits(&xn, n, &mut self.all_logits)? {
                    self.logits.copy_from_slice(&self.all_logits[(n - 1) * m.vocab..]);
                    return Ok(());
                }
            } else if d.logits(&xn, 1, &mut self.logits)? {
                return Ok(());
            }
        }
        if let Some(hd) = self.head.as_mut() {
            if all {
                self.all_logits.resize(n * m.vocab, 0.0);
                hd.logits(&xn, n, &mut self.all_logits)?;
                self.logits.copy_from_slice(&self.all_logits[(n - 1) * m.vocab..]);
            } else {
                hd.logits(&xn, 1, &mut self.logits)?;
            }
        } else {
            if self.lm_head_cache.is_none() {
                self.lm_head_cache = Some(self.vault.read_stream(m.lm_head_stream)?);
            }
            let blob = self.lm_head_cache.take().unwrap();
            let r = (|| -> Result<()> {
                let subs = stream::sub_blobs(&blob)?;
                let head = self.mat(subs[0])?;
                if all {
                    self.all_logits.resize(n * m.vocab, 0.0);
                    head.mv(&xn, &mut self.all_logits, n);
                    self.logits.copy_from_slice(&self.all_logits[(n - 1) * m.vocab..]);
                } else {
                    head.mv(&xn, &mut self.logits, 1);
                }
                Ok(())
            })();
            self.lm_head_cache = Some(blob);
            r?;
        }
        Ok(())
    }

    fn mat<'a>(&self, blob: &'a [u8]) -> Result<Mat<'a>> {
        crate::kernels::mat_of(self.m.codec, blob)
    }

    /// Run every dense layer's matrix products through `o` (the GPU). Dense models only; not with a GPU prefix.
    pub fn attach_offload(&mut self, o: Box<dyn crate::backend::LayerOffload>) -> Result<()> {
        ensure!(self.m.arch == Arch::Dense, "matrix offload runs dense models only");
        ensure!(self.prefix.is_none(), "matrix offload and a GPU prefix do not mix");
        let held = o.held();
        ensure!(held.iter().all(|&l| l < self.m.layers), "offload holds a layer the model does not have");
        // held layers are never read here; their RAM pins go to other layers
        self.store.hold_on_device(&held)?;
        self.store.choose_streaming(&self.m, self.opt.io_mode);
        self.offload = Some(o);
        Ok(())
    }

    pub fn offload_describe(&self) -> Option<String> {
        self.offload.as_ref().map(|o| o.describe())
    }

    fn layer(&mut self, l: usize, blob: &[u8], h: &mut [f32], n: usize, pos0: usize) -> Result<()> {
        let mut off = self.offload.take();
        let r = match off.as_mut() {
            Some(o) => o.load(l, blob),
            None => Ok(()),
        }
        .and_then(|_| self.layer_with(l, blob, h, n, pos0, off.as_deref_mut()));
        self.offload = off;
        r
    }

    fn layer_with(&mut self, l: usize, blob: &[u8], h: &mut [f32], n: usize, pos0: usize, mut off: Option<&mut (dyn crate::backend::LayerOffload + 'static)>) -> Result<()> {
        let m = &self.m;
        let (hid, hd, nh, nkv) = (m.hidden, m.head_dim, m.heads, m.kv_heads);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let eps = m.rms_eps as f32;
        // an empty blob: the offload device holds this layer and computes every product from its own copy
        let subs = if blob.is_empty() && off.is_some() { Vec::new() } else { stream::sub_blobs(blob)? };
        let rl: Vec<f32> = self.vault.layer_resident(l).to_vec();
        let lr = &m.layer_resident;
        let sl = |o: Option<usize>, len: usize| o.map(|o| &rl[o..o + len]);
        let (lni, lnp) = (&rl[lr.ln_in..lr.ln_in + hid], &rl[lr.ln_post..lr.ln_post + hid]);
        let (qn, kn) = (sl(lr.q_norm, hd), sl(lr.k_norm, hd));
        let (bq, bk, bv, bo) = (sl(lr.bq, qd), sl(lr.bk, kvd), sl(lr.bv, kvd), sl(lr.bo, hid));
        let codec = m.codec;
        // matrix i: on the offload device when there is one (dense layers), else decoded here
        let mm = |off: &mut Option<&mut (dyn crate::backend::LayerOffload + 'static)>, i: usize, x: &[f32], y: &mut [f32]| -> Result<()> {
            match off.as_deref_mut() {
                Some(o) => o.mv(i, x, y, n),
                None => {
                    crate::kernels::mat_of(codec, subs[i])?.mv(x, y, n);
                    Ok(())
                }
            }
        };
        let mut xn = vec![0f32; n * hid];
        for t in 0..n {
            kernels::rmsnorm(&mut xn[t * hid..(t + 1) * hid], &h[t * hid..(t + 1) * hid], lni, eps);
        }
        let (mut q, mut k, mut v) = (vec![0f32; n * qd], vec![0f32; n * kvd], vec![0f32; n * kvd]);
        let pt = self.patches.clone();
        let fold = self.fold.clone();
        let ncap = n.min(8);
        let cap_xn: Option<Vec<f32>> = self.fold_cap.as_ref().map(|_| xn[(n - ncap) * hid..n * hid].to_vec());
        mm(&mut off, 0, &xn, &mut q)?;
        mm(&mut off, 1, &xn, &mut k)?;
        match &fold {
            // V' = W_v' x + b_v' (H folded in)
            Some(f) => mv_f32(&f[l].0, kvd, hid, &xn, &mut v, n),
            None => mm(&mut off, 2, &xn, &mut v)?,
        }
        if let Some(p) = &pt {
            p.apply(l, 0, &xn, &mut q, n);
            p.apply(l, 1, &xn, &mut k, n);
            p.apply(l, 2, &xn, &mut v, n);
        }
        add_bias(&mut q, n, qd, bq);
        add_bias(&mut k, n, kvd, bk);
        match &fold {
            Some(f) => add_bias(&mut v, n, kvd, Some(&f[l].1[..])),
            None => add_bias(&mut v, n, kvd, bv),
        }
        let ta = Instant::now();
        let mut att = vec![0f32; n * qd];
        let grp = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let gpt = m.gptoss.as_ref();
        let sliding = gpt.map_or(false, |g| g.sliding_window > 0 && g.layer_sliding.get(l).copied() == Some(1));
        let swin = gpt.map_or(0, |g| g.sliding_window);
        let sinks = lr.sinks.map(|o| &rl[o..o + nh]);
        let kvl = &mut self.kv[l];
        let cap = kvl.cap;
        let ring = cap < self.opt.ctx;
        let tree = self.tree.clone();
        // KV device: mirror this layer's rows; attend there (decode in KVDEV F16 / KEEL mode, prompts unless KEEL coded)
        let dev_rows = self.kvdev.is_some() && tree.is_none() && !sliding && !ring;
        let keel_view = self.keel.as_ref().and_then(|k| match (k.cfg.k, k.cfg.v) {
            (crate::keel::Q::Levels(a), crate::keel::Q::Levels(b)) => Some(crate::backend::KeelView { sinks: k.cfg.sinks, done: k.done(l), lk: a, lv: b, post: k.cfg.post }),
            _ => None,
        });
        let keel_coded = self.keel.as_ref().map_or(false, |k| k.done(l) > k.cfg.sinks);
        let dev_mode: u8 = if !dev_rows {
            0
        } else if n == 1 {
            match self.kvmode {
                1 if !keel_coded => 1,
                2 if self.keel.is_none() || keel_view.map_or(false, |v| v.lk <= 16 && v.lv <= 16) => 2,
                _ => 0,
            }
        } else if self.kv_prefill && !keel_coded {
            1
        } else if keel_coded && self.kvmode == 2 && keel_view.map_or(false, |v| v.lk <= 16 && v.lv <= 16) {
            // a prompt over KEEL-coded rows (a question after compression): the decode kernels, token by token
            2
        } else {
            0
        };
        if n == 1 && dev_rows && self.kvmode > 0 && dev_mode == 0 {
            self.kv_fallbacks += 1;
        }
        // attention of one token (rotated query `qt`) over the KV slots `keys` (offsets, increasing position), per head
        let attend = |qt: &[f32], keys: &[usize], kvref: &Kv| -> Vec<Vec<f32>> {
            (0..nh)
                .into_par_iter()
                .map(|hh| {
                    let qh = &qt[hh * hd..(hh + 1) * hd];
                    let kvh = hh / grp;
                    let mut sc = vec![0f32; keys.len()];
                    let mut mx = -1e30f32;
                    let snk = sinks.map_or(0.0, |s| s[hh]);
                    if sinks.is_some() && snk > mx {
                        mx = snk;
                    }
                    let idx = |i: usize| keys[i] + kvh * hd;
                    match kvref {
                        Kv::F32 { k: kc, .. } => {
                            for i in 0..keys.len() {
                                let kk = &kc[idx(i)..idx(i) + hd];
                                let mut s = 0f32;
                                for d in 0..hd {
                                    s += qh[d] * kk[d];
                                }
                                s *= scale;
                                sc[i] = s;
                                if s > mx {
                                    mx = s;
                                }
                            }
                        }
                        Kv::F16 { k: kc, .. } => {
                            for i in 0..keys.len() {
                                let kk = &kc[idx(i)..idx(i) + hd];
                                let mut a = [0f32; 8];
                                let mut d = 0;
                                while d < hd {
                                    for ln in 0..8 {
                                        a[ln] = qh[d + ln].mul_add(f16_to_f32(kk[d + ln]), a[ln]);
                                    }
                                    d += 8;
                                }
                                let s = (((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))) * scale;
                                sc[i] = s;
                                if s > mx {
                                    mx = s;
                                }
                            }
                        }
                    }
                    let mut sum = if sinks.is_some() { (snk - mx).exp() } else { 0.0 };
                    for s in sc.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0f32 / sum;
                    let mut o = vec![0f32; hd];
                    match kvref {
                        Kv::F32 { v: vc, .. } => {
                            for i in 0..keys.len() {
                                let vv = &vc[idx(i)..idx(i) + hd];
                                let w = sc[i] * inv;
                                for d in 0..hd {
                                    o[d] += w * vv[d];
                                }
                            }
                        }
                        Kv::F16 { v: vc, .. } => {
                            for i in 0..keys.len() {
                                let vv = &vc[idx(i)..idx(i) + hd];
                                let w = sc[i] * inv;
                                for d in 0..hd {
                                    o[d] = w.mul_add(f16_to_f32(vv[d]), o[d]);
                                }
                            }
                        }
                    }
                    o
                })
                .collect()
        };
        // with a matrix offload (GPU) every pass's attention runs there too, so plain decoding, prompts and tree passes stay
        // on one path; positions first (all K/V stored), then attention. Not with a ring or sinks (gpt-oss).
        let gpu_att = off.is_some() && !ring && sinks.is_none() && matches!(kvl.kv, Kv::F32 { .. }) && dev_mode == 0;
        let (mut gkeys, mut goff, mut tkeys): (Vec<u32>, Vec<u32>, Vec<Vec<usize>>) = (Vec::new(), vec![0u32], Vec::new());
        for t in 0..n {
            // tree verification: a token sits at position pos0 + its depth (RoPE) but in KV slot pos0 + t, and attends to
            // the cache before pos0 plus its own ancestors in the batch; otherwise position = slot = pos0 + t
            let p = pos0 + tree.as_ref().map_or(t, |tr| tr[t].0);
            let qt = &mut q[t * qd..(t + 1) * qd];
            let kt = &mut k[t * kvd..(t + 1) * kvd];
            if let Some(w) = qn {
                for hh in 0..nh {
                    kernels::rmsnorm_inplace(&mut qt[hh * hd..(hh + 1) * hd], w, eps);
                }
            }
            if let Some(w) = kn {
                for hh in 0..nkv {
                    kernels::rmsnorm_inplace(&mut kt[hh * hd..(hh + 1) * hd], w, eps);
                }
            }
            let cs = &self.cos[p * self.half..(p + 1) * self.half];
            let sn = &self.sin[p * self.half..(p + 1) * self.half];
            for hh in 0..nh {
                kernels::rope_head(&mut qt[hh * hd..(hh + 1) * hd], cs, sn);
            }
            for hh in 0..nkv {
                kernels::rope_head(&mut kt[hh * hd..(hh + 1) * hd], cs, sn);
            }
            let slot = match &tree {
                Some(_) => (pos0 + t) * kvd,
                None => (if ring { p % cap } else { p }) * kvd,
            };
            let vt = &v[t * kvd..(t + 1) * kvd];
            match &mut kvl.kv {
                Kv::F32 { k: kc, v: vc } => {
                    kc[slot..slot + kvd].copy_from_slice(kt);
                    vc[slot..slot + kvd].copy_from_slice(vt);
                }
                Kv::F16 { k: kc, v: vc } => {
                    for d in 0..kvd {
                        kc[slot + d] = f32_to_f16(kt[d]);
                        vc[slot + d] = f32_to_f16(vt[d]);
                    }
                }
            }
            if dev_rows {
                if let Some(d) = self.kvdev.as_mut() {
                    d.put(l, p, kt, vt)?;
                }
            }
            if dev_mode > 0 {
                continue;
            }
            let t0 = if sliding && p + 1 > swin { p + 1 - swin } else { 0 };
            // KV slots this token attends to, in increasing position order
            let keys: Vec<usize> = match &tree {
                Some(tr) => {
                    let mut anc = vec![t];
                    let mut c = t;
                    while let Some(pa) = tr[c].1 {
                        anc.push(pa);
                        c = pa;
                    }
                    anc.reverse();
                    (0..pos0).chain(anc.into_iter().map(|a| pos0 + a)).map(|s| s * kvd).collect()
                }
                None => (t0..=p).map(|tt| (if ring { tt % cap } else { tt }) * kvd).collect(),
            };
            if gpu_att {
                gkeys.extend(keys.iter().map(|&x| (x / kvd) as u32));
                goff.push(gkeys.len() as u32);
                tkeys.push(keys);
                continue;
            }
            let qt: &[f32] = qt;
            let out = attend(qt, &keys, &kvl.kv);
            for (hh, o) in out.into_iter().enumerate() {
                att[t * qd + hh * hd..t * qd + (hh + 1) * hd].copy_from_slice(&o);
            }
        }
        if dev_mode > 0 {
            let kv = if dev_mode == 2 { keel_view } else { None };
            let done = match self.kvdev.as_mut() {
                Some(d) => d.attn(l, &q, pos0, n, kv, sinks, scale, &mut att)?,
                None => false,
            };
            if !done {
                if n == 1 {
                    self.kv_fallbacks += 1;
                }
                // slot = position here (no ring, no tree)
                for t in 0..n {
                    let keys: Vec<usize> = (0..=pos0 + t).map(|s| s * kvd).collect();
                    let out = attend(&q[t * qd..(t + 1) * qd], &keys, &kvl.kv);
                    for (hh, o) in out.into_iter().enumerate() {
                        att[t * qd + hh * hd..t * qd + (hh + 1) * hd].copy_from_slice(&o);
                    }
                }
            }
        }
        if self.keel.is_some() && n > 0 {
            self.last_q[l] = q[(n - 1) * qd..n * qd].to_vec();
        }
        if gpu_att {
            let slots = pos0 + n;
            let done = match (&kvl.kv, off.as_deref_mut()) {
                (Kv::F32 { k: kc, v: vc }, Some(o)) => o.attn(&q, &kc[..slots * kvd], &vc[..slots * kvd], &gkeys, &goff, &mut att, nh, nkv, hd, scale)?,
                _ => false,
            };
            if !done {
                for (t, keys) in tkeys.iter().enumerate() {
                    let out = attend(&q[t * qd..(t + 1) * qd], keys, &kvl.kv);
                    for (hh, o) in out.into_iter().enumerate() {
                        att[t * qd + hh * hd..t * qd + (hh + 1) * hd].copy_from_slice(&o);
                    }
                }
            }
        }
        self.timing.attn_ms += ta.elapsed().as_secs_f64() * 1e3;
        if let (Some(c), Some(x)) = (self.fold_cap.as_mut(), cap_xn) {
            c.push((x, att[(n - ncap) * qd..n * qd].to_vec()));
        }
        let mut o = vec![0f32; n * hid];
        match &fold {
            // att is H att here: W_o' = W_o diag(H) takes it back
            Some(f) => mv_f32(&f[l].2, hid, qd, &att, &mut o, n),
            None => mm(&mut off, 3, &att, &mut o)?,
        }
        if let Some(p) = &pt {
            p.apply(l, 3, &att, &mut o, n);
        }
        add_bias(&mut o, n, hid, bo);
        for i in 0..n * hid {
            h[i] += o[i];
        }
        for t in 0..n {
            kernels::rmsnorm(&mut xn[t * hid..(t + 1) * hid], &h[t * hid..(t + 1) * hid], lnp, eps);
        }
        if self.opt.prefetch > 0 && m.moe.is_some() && n <= 4 && l + 1 < m.layers {
            let ids = self.predict_next(l, h, n);
            if let Some(ec) = self.experts.as_mut() {
                ec.prefetch(l + 1, &ids);
            }
        }
        // a mixed MoE model (dense_layers) runs its dense layers through the dense MLP below
        let sparse = m.moe.as_ref().map_or(false, |mo| mo.sparse(l));
        match m.arch {
            Arch::Qwen4Moe | Arch::Graph => unreachable!("Qwen4 and graph vaults are refused in open_ungated"),
            Arch::Gptoss => self.gptoss_moe(l, subs[4], &rl, &xn, h, n),
            Arch::QwenMoe if sparse => self.qwen_moe(l, subs[4], &xn, h, n),
            Arch::QwenMoe | Arch::Dense => {
                let inter = m.inter;
                let (bg, bu, bd) = (sl(lr.bg, inter), sl(lr.bu, inter), sl(lr.bd, hid));
                let (mut g, mut u) = (vec![0f32; n * inter], vec![0f32; n * inter]);
                mm(&mut off, 4, &xn, &mut g)?;
                mm(&mut off, 5, &xn, &mut u)?;
                if let Some(p) = &pt {
                    p.apply(l, 4, &xn, &mut g, n);
                    p.apply(l, 5, &xn, &mut u, n);
                }
                add_bias(&mut g, n, inter, bg);
                add_bias(&mut u, n, inter, bu);
                for i in 0..n * inter {
                    let x = g[i];
                    g[i] = x / (1.0f32 + (-x).exp()) * u[i];
                }
                mm(&mut off, 6, &g, &mut o)?;
                if let Some(p) = &pt {
                    p.apply(l, 6, &g, &mut o, n);
                }
                add_bias(&mut o, n, hid, bd);
                for i in 0..n * hid {
                    h[i] += o[i];
                }
                Ok(())
            }
        }
    }

    /// top-k by repeated first-maximum (the C engine's selection order and tie-breaking)
    fn topk(z: &[f32], k: usize) -> Vec<usize> {
        let mut sel: Vec<usize> = Vec::with_capacity(k);
        for _ in 0..k {
            let mut b: Option<usize> = None;
            for (e, &v) in z.iter().enumerate() {
                if sel.contains(&e) {
                    continue;
                }
                if b.map_or(true, |bb| v > z[bb]) {
                    b = Some(e);
                }
            }
            sel.push(b.unwrap());
        }
        sel
    }

    /// group (token, weight) rows by expert, ascending expert id
    fn plan(sel: &[Vec<usize>], wt: &[Vec<f32>], ne: usize) -> Vec<(usize, Vec<usize>, Vec<f32>)> {
        let mut out = Vec::new();
        for e in 0..ne {
            let (mut rows, mut ws) = (Vec::new(), Vec::new());
            for (t, s) in sel.iter().enumerate() {
                for (j, &x) in s.iter().enumerate() {
                    if x == e {
                        rows.push(t);
                        ws.push(wt[t][j]);
                    }
                }
            }
            if !rows.is_empty() {
                out.push((e, rows, ws));
            }
        }
        out
    }

    /// Predict layer l+1's experts from the residual after layer l's attention (layer l+1's post-attention norm and router;
    /// gpt-oss measured 82-84% of used experts): the top `prefetch` per token, to read while this layer computes.
    /// Only timing changes: the bytes are the vault's. Needs layer l+1 pinned (its router).
    fn predict_next(&self, l: usize, h: &[f32], n: usize) -> Vec<usize> {
        let m = &self.m;
        if !m.moe.as_ref().map_or(false, |mo| mo.sparse(l + 1)) {
            return vec![]; // layer l+1 is dense: no router, no experts
        }
        let Some(blob) = self.store.pinned_blob(l + 1) else { return vec![] };
        let Ok(subs) = stream::sub_blobs(&blob) else { return vec![] };
        let Some(router) = subs.get(4) else { return vec![] };
        let mo = m.moe.as_ref().unwrap();
        let (hid, ne) = (m.hidden, mo.experts);
        let rl1 = self.vault.layer_resident(l + 1);
        let lnp = &rl1[m.layer_resident.ln_post..][..hid];
        let mut xp = vec![0f32; n * hid];
        for t in 0..n {
            kernels::rmsnorm(&mut xp[t * hid..(t + 1) * hid], &h[t * hid..(t + 1) * hid], lnp, m.rms_eps as f32);
        }
        let mut z = vec![0f32; n * ne];
        let Ok(mat) = self.mat(router) else { return vec![] };
        mat.mv(&xp, &mut z, n);
        let rb = m.layer_resident.router_bias.map(|o| &rl1[o..o + ne]);
        let mut ids: Vec<usize> = Vec::new();
        for t in 0..n {
            let zt = &mut z[t * ne..(t + 1) * ne];
            if let Some(rb) = rb {
                for e in 0..ne {
                    zt[e] += rb[e];
                }
            }
            for e in Self::topk(zt, self.opt.prefetch.min(mo.top_k)) {
                if !ids.contains(&e) {
                    ids.push(e);
                }
            }
        }
        ids
    }

    /// (prefetches started, used by the layer they were predicted for)
    pub fn prefetch_stats(&self) -> Option<(u64, u64)> {
        self.experts.as_ref().map(|e| (e.pf_issued, e.pf_used))
    }

    fn qwen_moe(&mut self, l: usize, router: &[u8], xn: &[f32], h: &mut [f32], n: usize) -> Result<()> {
        let m = self.m.clone();
        let mo = m.moe.as_ref().unwrap();
        let (hid, ne, kk, inter) = (m.hidden, mo.experts, mo.top_k, mo.inter);
        let mut lgt = vec![0f32; n * ne];
        self.mat(router)?.mv(xn, &mut lgt, n);
        let mut sel = Vec::with_capacity(n);
        let mut wt = Vec::with_capacity(n);
        for t in 0..n {
            let z = &mut lgt[t * ne..(t + 1) * ne];
            let mut mx = z[0];
            for &v in z.iter().skip(1) {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0f32;
            for v in z.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            for v in z.iter_mut() {
                *v /= sum;
            }
            let s = Self::topk(z, kk);
            let mut w: Vec<f32> = s.iter().map(|&e| z[e]).collect();
            let mut ws = 0f32;
            for &x in &w {
                ws += x;
            }
            if mo.norm_topk {
                for x in w.iter_mut() {
                    *x /= ws;
                }
            }
            sel.push(s);
            wt.push(w);
        }
        let plan = Self::plan(&sel, &wt, ne);
        let ids: Vec<usize> = plan.iter().map(|p| p.0).collect();
        let blobs = self.experts.as_mut().unwrap().get_many(&self.vault, l, &ids, &mut self.timing)?;
        let mut o = vec![0f32; n * hid];
        let mut dall: Vec<Vec<f32>> = Vec::with_capacity(plan.len());
        for ((e, rows, _), blob) in plan.iter().zip(&blobs) {
            let mm = rows.len();
            let mut xs = vec![0f32; mm * hid];
            for (i, &r) in rows.iter().enumerate() {
                xs[i * hid..(i + 1) * hid].copy_from_slice(&xn[r * hid..(r + 1) * hid]);
            }
            let mut d = vec![0f32; mm * hid];
            match blob {
                Some(b) => qwen_expert(m.codec, b, &xs, mm, hid, inter, &mut d)?,
                None => {
                    // held in VRAM: computed on the GPU
                    let ec = self.experts.as_mut().unwrap();
                    let key = ec.key(l, *e);
                    ec.dev.as_mut().unwrap().run(key, &xs, mm, &mut d)?;
                }
            }
            dall.push(d);
        }
        for ((_, rows, ws), d) in plan.iter().zip(&dall) {
            for (i, &r) in rows.iter().enumerate() {
                let w = ws[i];
                for kx in 0..hid {
                    o[r * hid + kx] += w * d[i * hid + kx];
                }
            }
        }
        for i in 0..n * hid {
            h[i] += o[i];
        }
        Ok(())
    }

    fn gptoss_moe(&mut self, l: usize, router: &[u8], rl: &[f32], xn: &[f32], h: &mut [f32], n: usize) -> Result<()> {
        let m = self.m.clone();
        let mo = m.moe.as_ref().unwrap();
        let g = m.gptoss.as_ref().unwrap();
        let (hid, ne, kk, inter) = (m.hidden, mo.experts, mo.top_k, mo.inter);
        let (lim, al) = (g.swiglu_limit as f32, g.swiglu_alpha as f32);
        let rb = &rl[m.layer_resident.router_bias.context("gpt-oss vault without router bias")?..][..ne];
        let mut lgt = vec![0f32; n * ne];
        self.mat(router)?.mv(xn, &mut lgt, n);
        let mut sel = Vec::with_capacity(n);
        let mut wt = Vec::with_capacity(n);
        for t in 0..n {
            let z = &mut lgt[t * ne..(t + 1) * ne];
            for e in 0..ne {
                z[e] += rb[e];
            }
            let s = Self::topk(z, kk);
            let mx = z[s[0]];
            let mut w: Vec<f32> = s.iter().map(|&e| (z[e] - mx).exp()).collect();
            let mut sum = 0f32;
            for &x in &w {
                sum += x;
            }
            for x in w.iter_mut() {
                *x /= sum;
            }
            sel.push(s);
            wt.push(w);
        }
        if let Some(rl) = self.route_log.as_mut() {
            if let Some(v) = rl.get_mut(l) {
                for s in &sel {
                    v.extend(s.iter().map(|&e| e as u16));
                }
            }
        }
        let plan = Self::plan(&sel, &wt, ne);
        let ids: Vec<usize> = plan.iter().map(|p| p.0).collect();
        let blobs = self.experts.as_mut().unwrap().get_many(&self.vault, l, &ids, &mut self.timing)?;
        let mut dall: Vec<Vec<f32>> = Vec::with_capacity(plan.len());
        for ((e, rows, _), blob) in plan.iter().zip(&blobs) {
            let Some(blob) = blob else {
                // held in VRAM: computed on the GPU
                let ec = self.experts.as_mut().unwrap();
                let key = ec.key(l, *e);
                let mm = rows.len();
                let mut xs = vec![0f32; mm * hid];
                for (i, &r) in rows.iter().enumerate() {
                    xs[i * hid..(i + 1) * hid].copy_from_slice(&xn[r * hid..(r + 1) * hid]);
                }
                let mut d = vec![0f32; mm * hid];
                ec.dev.as_mut().unwrap().run(key, &xs, mm, &mut d)?;
                dall.push(d);
                continue;
            };
            let mm = rows.len();
            let mut xs = vec![0f32; mm * hid];
            for (i, &r) in rows.iter().enumerate() {
                xs[i * hid..(i + 1) * hid].copy_from_slice(&xn[r * hid..(r + 1) * hid]);
            }
            let mut d = vec![0f32; mm * hid];
            gptoss_expert(m.codec, blob, &xs, mm, hid, inter, lim, al, &mut d)?;
            dall.push(d);
        }
        let mut o = vec![0f32; n * hid];
        for ((_, rows, ws), d) in plan.iter().zip(&dall) {
            for (i, &r) in rows.iter().enumerate() {
                let w = ws[i];
                for kx in 0..hid {
                    o[r * hid + kx] += w * d[i * hid + kx];
                }
            }
        }
        for i in 0..n * hid {
            h[i] += o[i];
        }
        Ok(())
    }
}

/// One Qwen3-MoE expert on the CPU: `d` (m x hid) = down(silu(gate(xs)) * up(xs)).
pub fn qwen_expert(codec: Codec, blob: &[u8], xs: &[f32], mm: usize, hid: usize, inter: usize, d: &mut [f32]) -> Result<()> {
    fn mk(codec: Codec, b: &[u8]) -> Result<Mat<'_>> {
        crate::kernels::mat_of(codec, b)
    }
    let subs = stream::sub_blobs(blob)?;
    let (mut g, mut u) = (vec![0f32; mm * inter], vec![0f32; mm * inter]);
    mk(codec, subs[0])?.mv(xs, &mut g, mm);
    mk(codec, subs[1])?.mv(xs, &mut u, mm);
    for i in 0..mm * inter {
        let x = g[i];
        g[i] = x / (1.0f32 + (-x).exp()) * u[i];
    }
    debug_assert_eq!(d.len(), mm * hid);
    mk(codec, subs[2])?.mv(&g, d, mm);
    Ok(())
}

/// One gpt-oss expert on the CPU: `out` (m x hid) = down(clamped SwiGLU(gate_up(xs) + b_gu)) + b_down.
#[allow(clippy::too_many_arguments)]
/// The two matrices are MXFP4 (as released) or bf16 in `codec` (`Gptoss::bf16_experts`), told apart by the blob's magic.
pub fn gptoss_expert(codec: Codec, blob: &[u8], xs: &[f32], mm: usize, hid: usize, inter: usize, lim: f32, al: f32, d: &mut [f32]) -> Result<()> {
    fn mk(codec: Codec, b: &[u8]) -> Result<Mat<'_>> {
        crate::kernels::mat_of(codec, b)
    }
    let subs = stream::sub_blobs(blob)?;
    let bgu = mxf::f32_view(subs[1])?;
    let bd = mxf::f32_view(subs[3])?;
    let gu_m = mk(codec, subs[0])?;
    let mut gu = vec![0f32; mm * 2 * inter];
    gu_m.mv(xs, &mut gu, mm);
    let mut a = vec![0f32; mm * inter];
    for i in 0..mm {
        for j in 0..inter {
            let mut gt = gu[i * 2 * inter + 2 * j] + bgu[2 * j];
            let mut up = gu[i * 2 * inter + 2 * j + 1] + bgu[2 * j + 1];
            if gt > lim {
                gt = lim;
            }
            if up > lim {
                up = lim;
            }
            if up < -lim {
                up = -lim;
            }
            a[i * inter + j] = (up + 1.0f32) * (gt / (1.0f32 + (-al * gt).exp()));
        }
    }
    mk(codec, subs[2])?.mv(&a, d, mm);
    for i in 0..mm {
        for kx in 0..hid {
            d[i * hid + kx] += bd[kx];
        }
    }
    Ok(())
}

/// Stand-in device tier that holds experts in host memory and computes them with `gptoss_expert`: exercises the tiering
/// logic exactly as the VRAM tier would, on machines without a GPU (tests, `--dev-experts-cpu`).
pub struct HostExperts {
    pub map: std::collections::HashMap<usize, (Vec<u8>, u64)>,
    pub cap: usize,
    protected: Vec<usize>,
    clock: u64,
    hid: usize,
    inter: usize,
    lim: f32,
    al: f32,
    /// Some(codec): Qwen3-MoE experts; None: gpt-oss
    qwen: Option<Codec>,
    codec: Codec,
}

impl HostExperts {
    pub fn new(m: &ModelMeta, cap: usize) -> Result<HostExperts> {
        let mo = m.moe.as_ref().context("no MoE metadata")?;
        let (lim, al, qwen) = match &m.gptoss {
            Some(go) => (go.swiglu_limit as f32, go.swiglu_alpha as f32, None),
            None => (0.0, 0.0, Some(m.codec)),
        };
        Ok(HostExperts { map: Default::default(), cap, protected: vec![], clock: 0, hid: m.hidden, inter: mo.inter, lim, al, qwen, codec: m.codec })
    }
}

impl crate::store::ExpertDevice for HostExperts {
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
        if self.map.contains_key(&key) || self.cap == 0 {
            return Ok(false);
        }
        if self.map.len() >= self.cap {
            let Some(vk) = crate::store::pick_victim(&self.map, &self.protected, |v| v.1, score) else { return Ok(false) };
            if score(vk) > score(key) {
                return Ok(false);
            }
            self.map.remove(&vk);
        }
        self.map.insert(key, (blob.to_vec(), self.clock));
        Ok(true)
    }
    fn run(&mut self, key: usize, xs: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
        let b = &self.map.get(&key).context("expert not held")?.0;
        match self.qwen {
            Some(c) => qwen_expert(c, b, xs, m, self.hid, self.inter, out),
            None => gptoss_expert(self.codec, b, xs, m, self.hid, self.inter, self.lim, self.al, out),
        }
    }
    fn capacity(&self) -> usize {
        self.cap
    }
    fn describe(&self) -> String {
        format!("{} expert slots in host memory (test tier)", self.cap)
    }
}

/// Stand-in output-layer device: the lm_head stream in host memory, computed with the CPU kernels (tests, `--dev-head-cpu`).
pub struct HostHead {
    blob: Vec<u8>,
    codec: Codec,
}

impl HostHead {
    pub fn new(v: &Vault) -> Result<HostHead> {
        let m = v.meta();
        Ok(HostHead { blob: v.read_stream(m.lm_head_stream)?, codec: m.codec })
    }
}

impl crate::backend::HeadDevice for HostHead {
    fn logits(&mut self, xn: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let subs = stream::sub_blobs(&self.blob)?;
        crate::kernels::mat_of(self.codec, subs[0])?.mv(xn, out, n);
        Ok(())
    }
    fn describe(&self) -> String {
        "output layer in host memory (test device)".into()
    }
}

/// cos/sin tables (ctx x head_dim/2) for the model's rotary embedding, computed like the C engine.
pub fn rope_tables(m: &ModelMeta, rope_inv: &[f32], ctx: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let hd = m.head_dim;
    let half = hd / 2;
    let mut cos = vec![0f32; ctx * half];
    let mut sin = vec![0f32; ctx * half];
    for i in 0..half {
        match &m.rope {
            Rope::Table { scale } => {
                let rf = *rope_inv.get(i).context("rope table shorter than head_dim/2")?;
                let sc = *scale as f32;
                for p in 0..ctx {
                    let a = p as f32 * rf;
                    cos[p * half + i] = a.cos() * sc;
                    sin[p * half + i] = a.sin() * sc;
                }
            }
            rope => {
                let theta = match rope {
                    Rope::Default { theta } | Rope::Llama3 { theta, .. } => *theta,
                    _ => unreachable!(),
                };
                let mut fr = theta.powf(-2.0 * i as f64 / hd as f64);
                if let Rope::Llama3 { factor, low, high, orig, .. } = rope {
                    let wl = 2.0 * std::f64::consts::PI / fr;
                    let (lo, hi) = (orig / low, orig / high);
                    if wl > lo {
                        fr /= factor;
                    } else if wl >= hi {
                        let sm = (orig / wl - low) / (high - low);
                        fr = (1.0 - sm) * fr / factor + sm * fr;
                    }
                }
                for p in 0..ctx {
                    let a = p as f64 * fr;
                    cos[p * half + i] = a.cos() as f32;
                    sin[p * half + i] = a.sin() as f32;
                }
            }
        }
    }
    Ok((cos, sin))
}

fn add_bias(y: &mut [f32], n: usize, d: usize, b: Option<&[f32]>) {
    if let Some(b) = b {
        for t in 0..n {
            for i in 0..d {
                y[t * d + i] += b[i];
            }
        }
    }
}

impl Embed {
    pub(crate) fn open(v: &Vault, m: &ModelMeta) -> Result<Embed> {
        let s = *v.stream(m.embed_stream);
        let mut h8 = [0u8; 16];
        v.read_at(s.off, &mut h8)?;
        ensure!(u32::from_le_bytes(h8[0..4].try_into()?) == stream::MAGIC, "embedding stream: bad magic");
        let mut o = [0u8; 8];
        v.read_at(s.off + 8, &mut o)?;
        let sub = s.off + u64::from_le_bytes(o);
        let mut q = [0u8; 16];
        v.read_at(sub, &mut q)?;
        if &q[0..4] == cube_vault::quant::MAGIC {
            let rows = u32::from_le_bytes(q[8..12].try_into()?) as usize;
            let cols = u32::from_le_bytes(q[12..16].try_into()?) as usize;
            return Ok(Embed { quant: Some((q[4] as u32, sub)), mlx: None, nvf: None, codec: m.codec, rows, cols, es0: 0, sm0: 0, off: vec![], lut: vec![], r: 0, freq: [0; 256] });
        }
        if &q[0..4] == cube_vault::fp8::MAGIC {
            // FP8 as released: the 16-byte header (first half of `nvf`'s), told apart from NVF4 by its magic
            let mut h = [0u8; 32];
            h[..16].copy_from_slice(&q);
            let rows = u32::from_le_bytes(h[4..8].try_into()?) as usize;
            let cols = u32::from_le_bytes(h[8..12].try_into()?) as usize;
            return Ok(Embed { quant: None, mlx: None, nvf: Some((h, sub)), codec: m.codec, rows, cols, es0: 0, sm0: 0, off: vec![], lut: vec![], r: 0, freq: [0; 256] });
        }
        if &q[0..4] == cube_vault::nvf4::MAGIC {
            let mut h = [0u8; 32];
            v.read_at(sub, &mut h)?;
            let rows = u32::from_le_bytes(h[4..8].try_into()?) as usize;
            let cols = u32::from_le_bytes(h[8..12].try_into()?) as usize;
            return Ok(Embed { quant: None, mlx: None, nvf: Some((h, sub)), codec: m.codec, rows, cols, es0: 0, sm0: 0, off: vec![], lut: vec![], r: 0, freq: [0; 256] });
        }
        if &q[0..4] == cube_vault::mlxa::MAGIC {
            let rows = u32::from_le_bytes(q[8..12].try_into()?) as usize;
            let cols = u32::from_le_bytes(q[12..16].try_into()?) as usize;
            return Ok(Embed { quant: None, mlx: Some((q[4] as u32, 1usize << q[5], sub)), nvf: None, codec: m.codec, rows, cols, es0: 0, sm0: 0, off: vec![], lut: vec![], r: 0, freq: [0; 256] });
        }
        match m.codec {
            Codec::Huff4 => {
                let mut hdr = vec![0u8; 264];
                v.read_at(sub, &mut hdr)?;
                let rows = u32::from_le_bytes(hdr[0..4].try_into()?) as usize;
                let cols = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
                let no4 = 4 * rows + 1;
                let mut ob = vec![0u8; 4 * no4];
                v.read_at(sub + 264, &mut ob)?;
                let off: Vec<u32> = ob.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut len = [0u8; 256];
                len.copy_from_slice(&hdr[8..264]);
                let es0 = sub + 264 + 4 * no4 as u64;
                let sm0 = es0 + off[4 * rows] as u64 + 8;
                Ok(Embed { quant: None, mlx: None, nvf: None, codec: Codec::Huff4, rows, cols, es0, sm0, off, lut: build_lut(&len), r: 0, freq: [0; 256] })
            }
            Codec::Rans4 => {
                let mut hdr = vec![0u8; 524];
                v.read_at(sub, &mut hdr)?;
                let rows = u32::from_le_bytes(hdr[0..4].try_into()?) as usize;
                let cols = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
                ensure!(hdr[8] == 12 && hdr[9] >= 1, "embedding: unsupported rans4 parameters");
                let r = hdr[9] as usize;
                let nblk = rows.div_ceil(r);
                let no = 4 * nblk + 1;
                let mut ob = vec![0u8; 4 * no];
                v.read_at(sub + 524, &mut ob)?;
                let off: Vec<u32> = ob.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut freq = [0u32; 256];
                for s in 0..256 {
                    freq[s] = u16::from_le_bytes([hdr[12 + 2 * s], hdr[13 + 2 * s]]) as u32;
                }
                let es0 = sub + 524 + 4 * no as u64;
                let sm0 = es0 + off[4 * nblk] as u64 + 8;
                Ok(Embed { quant: None, mlx: None, nvf: None, codec: Codec::Rans4, rows, cols, es0, sm0, off, lut: vec![], r, freq })
            }
        }
    }

    pub(crate) fn row(&self, v: &Vault, tok: usize, out: &mut [f32]) -> Result<()> {
        if tok >= self.rows {
            bail!("token id {tok} out of range ({} rows)", self.rows);
        }
        let cols = self.cols;
        if let Some((h, sub)) = self.nvf.filter(|x| &x.0[0..4] == cube_vault::fp8::MAGIC) {
            let (co, cl, so, sl) = cube_vault::fp8::row_offsets(&h, tok);
            let (mut c, mut sc) = (vec![0u8; cl], vec![0u8; sl]);
            v.read_at(sub + co as u64, &mut c)?;
            v.read_at(sub + so as u64, &mut sc)?;
            cube_vault::fp8::dequant_parts(&h, &c, &sc, &mut out[..cols]);
            return Ok(());
        }
        if let Some((h, sub)) = self.nvf {
            let (co, cl, so, sl) = cube_vault::nvf4::row_offsets(&h, tok);
            let (mut c, mut sc) = (vec![0u8; cl], vec![0u8; sl]);
            v.read_at(sub + co as u64, &mut c)?;
            v.read_at(sub + so as u64, &mut sc)?;
            cube_vault::nvf4::dequant_parts(&h, &c, &sc, &mut out[..cols]);
            return Ok(());
        }
        if let Some((bits, gs, sub)) = self.mlx {
            let (co, cl, so, bo, sl) = cube_vault::mlxa::row_offsets(self.rows, cols, bits, gs, tok);
            let (mut c, mut sc, mut bi) = (vec![0u8; cl], vec![0u8; sl], vec![0u8; sl]);
            v.read_at(sub + co as u64, &mut c)?;
            v.read_at(sub + so as u64, &mut sc)?;
            v.read_at(sub + bo as u64, &mut bi)?;
            cube_vault::mlxa::dequant_parts(bits, gs, &c, &sc, &bi, &mut out[..cols]);
            return Ok(());
        }
        if let Some((bits, sub)) = self.quant {
            let (so, sl, co, cl) = cube_vault::quant::row_offsets(self.rows, cols, bits, tok);
            let (mut sc, mut cd) = (vec![0u8; sl], vec![0u8; cl]);
            v.read_at(sub + so as u64, &mut sc)?;
            v.read_at(sub + co as u64, &mut cd)?;
            let mut w = vec![0f32; cols.div_ceil(cube_vault::quant::GROUP) * cube_vault::quant::GROUP];
            cube_vault::quant::decode_row_parts(bits, &sc, &cd, &mut w);
            out[..cols].copy_from_slice(&w[..cols]);
            return Ok(());
        }
        let mut sm = vec![0u8; cols];
        v.read_at(self.sm0 + (tok * cols) as u64, &mut sm)?;
        let mut e = vec![0u8; cols];
        match self.codec {
            Codec::Huff4 => {
                let o = &self.off[4 * tok..4 * tok + 5];
                let a = o[0];
                let mut es = vec![0u8; (o[4] - a) as usize + 8];
                v.read_at(self.es0 + a as u64, &mut es)?;
                // single-symbol decode, the same as the C engine's embed_row
                let mut p = [0usize, (o[1] - a) as usize, (o[2] - a) as usize, (o[3] - a) as usize];
                let mut b = [0u64; 4];
                let mut c = [0u32; 4];
                for j in 0..cols {
                    let k = j & 3;
                    while c[k] < LMAX {
                        b[k] |= (es.get(p[k]).copied().unwrap_or(0) as u64) << c[k];
                        p[k] += 1;
                        c[k] += 8;
                    }
                    let ent = self.lut[(b[k] & ((1 << LMAX) - 1)) as usize];
                    let l = (ent >> 8) as u32;
                    b[k] >>= l;
                    c[k] -= l;
                    e[j] = ent as u8;
                }
            }
            Codec::Rans4 => {
                let (bk, i) = (tok / self.r, tok % self.r);
                let o = &self.off[4 * bk..4 * bk + 5];
                let a = o[0];
                let mut cs = vec![0u8; (o[4] - a) as usize + 8];
                v.read_at(self.es0 + a as u64, &mut cs)?;
                let mut cum = [0u32; 256];
                let mut acc = 0;
                for s in 0..256 {
                    cum[s] = acc;
                    acc += self.freq[s];
                }
                let mut s2s = vec![0u8; 4096];
                for s in 0..256 {
                    for q in 0..self.freq[s] {
                        s2s[(cum[s] + q) as usize] = s as u8;
                    }
                }
                let mut ee = vec![0u8; (i + 1) * cols];
                for k in 0..4 {
                    let mut p = (o[k] - a) as usize;
                    let mut x = u32::from_le_bytes(cs[p..p + 4].try_into()?) as u64;
                    p += 4;
                    for rr in 0..=i {
                        let mut j = k;
                        while j < cols {
                            let slot = x & 4095;
                            let s = s2s[slot as usize] as usize;
                            x = self.freq[s] as u64 * (x >> 12) + slot - cum[s] as u64;
                            while x < (1 << 23) {
                                x = (x << 8) | cs[p] as u64;
                                p += 1;
                            }
                            ee[rr * cols + j] = s as u8;
                            j += 4;
                        }
                    }
                }
                e.copy_from_slice(&ee[i * cols..(i + 1) * cols]);
            }
        }
        for j in 0..cols {
            out[j] = f32::from_bits((((sm[j] as u32) & 0x80) << 24) | ((e[j] as u32) << 23) | (((sm[j] as u32) & 0x7F) << 16));
        }
        Ok(())
    }
}

pub type Blob = Arc<crate::abuf::AlignedBuf>;

/// How a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Eos,
    Max,
    Stop,
    Ctx,
}
impl End {
    pub fn as_str(&self) -> &'static str {
        match self {
            End::Eos => "eos",
            End::Max => "max",
            End::Stop => "stop",
            End::Ctx => "ctx",
        }
    }
}

/// Timing of one generation (the fields of the serve protocol's `S` line).
#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub tok_s: f64,
    pub ms_tok: f64,
    pub p50_ms: f64,
    pub stall_pct: f64,
    pub read_mbps: f64,
    pub prefill_ms: f64,
    pub streamed_mb_tok: f64,
    pub resident_mb: f64,
    pub decode_tokens: usize,
    /// prompt tokens forwarded (after the KV cache's reused prefix); set by the session
    pub prefill_tokens: usize,
}

impl GenStats {
    pub fn line(&self) -> String {
        if self.decode_tokens == 0 {
            return format!("tok_s=0 ms_tok=0 stall_pct=0 read_MBps=0 prefill_ms={:.0}", self.prefill_ms);
        }
        format!(
            "tok_s={:.3} ms_tok={:.0} p50_ms={:.0} stall_pct={:.0} read_MBps={:.0} prefill_ms={:.0} streamed_MB_tok={:.0} resident_MB={:.0}",
            self.tok_s, self.ms_tok, self.p50_ms, self.stall_pct, self.read_mbps, self.prefill_ms, self.streamed_mb_tok, self.resident_mb
        )
    }
}

impl Engine {
    /// Prefill `prompt` at the current position (chunks of the batch size, logits for the last one).
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<()> {
        crate::backend::prefill(self, prompt)
    }

    /// The serve protocol's GEN, in process (see [`crate::backend::generate`]).
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        temp: f32,
        topp: f32,
        topk: i32,
        seed: u64,
        eos: &[u32],
        on_token: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<(Vec<u32>, End, GenStats)> {
        crate::backend::generate(self, prompt, max_new, temp, topp, topk, seed, eos, on_token)
    }

    /// Add a device tier under the RAM expert cache (gpt-oss experts in VRAM).
    pub fn attach_expert_device(&mut self, d: Box<dyn crate::store::ExpertDevice>) {
        if let Some(e) = self.experts.as_mut() {
            e.dev = Some(d);
        }
    }
    /// (RAM hits, device hits, misses, RAM slots, device slots)
    pub fn expert_tiers(&self) -> Option<(u64, u64, u64, usize, usize)> {
        self.experts.as_ref().map(|e| (e.hits - e.dev_hits, e.dev_hits, e.misses, e.capacity(), e.dev.as_ref().map_or(0, |d| d.capacity())))
    }

    /// Run layers `[0, n)` elsewhere (the GPU) from now on; their pinned streams are released.
    /// Apply rank-1 weight patches from now on (dense layers' q k v o gate up down).
    pub fn attach_patches(&mut self, p: std::sync::Arc<crate::patch::Patches>) {
        self.patches = if p.is_empty() { None } else { Some(p) };
    }

    /// Compute the output layer elsewhere (the GPU) from now on. Its pinned RAM goes to the expert cache (MoE models).
    pub fn attach_head(&mut self, d: Box<dyn crate::backend::HeadDevice>) -> Result<()> {
        let s = self.m.lm_head_stream;
        // a tied head is the embedding, still read here; otherwise its RAM pin goes to layers that did not fit first
        // (used every token), the rest to the experts
        if s != self.m.embed_stream {
            let before = self.store.pinned_bytes();
            self.store.hold_on_device(&[s])?;
            if let Some(ec) = self.experts.as_mut() {
                ec.resize(before as i64 - self.store.pinned_bytes() as i64);
            }
        }
        self.head = Some(d);
        Ok(())
    }

    pub fn attach_prefix(&mut self, p: Box<dyn crate::backend::LayerPrefix>) {
        for l in 0..p.layers().min(self.m.layers) {
            self.store.unpin(l);
        }
        self.prefix = Some(p);
    }
}

const KV_MAGIC: &[u8; 4] = b"CKV1";

impl Engine {
    /// KV values depend on the vault, the tokens and this: f32 / f16 cache, and where the products and attention ran
    pub fn kv_tag(&self) -> Option<String> {
        // KEEL: coded rows and the codec's frozen means are not in the saved file, so no saved prompt cache
        if self.has_ring || self.prefix.is_some() || self.m.moe.is_some() || self.keel.is_some() {
            return None;
        }
        let kv = match self.kv.first().map(|k| &k.kv) {
            Some(Kv::F16 { .. }) => "f16",
            _ => "f32",
        };
        let path = match &self.offload {
            Some(o) => format!("offload:{}", o.tag()),
            None => "cpu".into(),
        };
        let patch = self.patches.as_ref().map_or(String::new(), |p| format!("|patch:{}", p.source));
        Some(format!("CKV1|{kv}|{path}{patch}"))
    }

    /// File: see `write_kv_file`.
    pub fn save_kv(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        ensure!(self.kv_tag().is_some(), "this engine's KV cache cannot be saved (ring, prefix or MoE)");
        let n = tokens.len();
        ensure!(n <= self.pos, "save_kv: {n} tokens but the cache holds {}", self.pos);
        let kvd = self.m.kv_heads * self.m.head_dim;
        let f16 = matches!(self.kv.first().map(|k| &k.kv), Some(Kv::F16 { .. }));
        write_kv_file(path, tokens, self.m.layers, kvd, f16, &mut |l, w| {
            match &self.kv[l].kv {
                Kv::F32 { k, v } => {
                    w.write_all(as_bytes(&k[..n * kvd]))?;
                    w.write_all(as_bytes(&v[..n * kvd]))?;
                }
                Kv::F16 { k, v } => {
                    w.write_all(as_bytes(&k[..n * kvd]))?;
                    w.write_all(as_bytes(&v[..n * kvd]))?;
                }
            }
            Ok(())
        })
    }

    pub fn load_kv(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        ensure!(self.kv_tag().is_some(), "this engine's KV cache cannot be loaded (ring, prefix or MoE)");
        let n = tokens.len();
        let kvd = self.m.kv_heads * self.m.head_dim;
        ensure!(n < self.opt.ctx && self.kv.iter().all(|k| k.cap >= n), "cached prompt of {n} tokens does not fit the context {}", self.opt.ctx);
        let f16 = matches!(self.kv.first().map(|k| &k.kv), Some(Kv::F16 { .. }));
        self.pos = 0;
        let kv = &mut self.kv;
        read_kv_file(path, tokens, self.m.layers, kvd, f16, &mut |l, r| {
            match &mut kv[l].kv {
                Kv::F32 { k, v } => {
                    r.read_exact(as_bytes_mut(&mut k[..n * kvd]))?;
                    r.read_exact(as_bytes_mut(&mut v[..n * kvd]))?;
                }
                Kv::F16 { k, v } => {
                    r.read_exact(as_bytes_mut(&mut k[..n * kvd]))?;
                    r.read_exact(as_bytes_mut(&mut v[..n * kvd]))?;
                }
            }
            Ok(())
        })?;
        self.pos = n;
        Ok(())
    }
}

/// The raw bytes of a slice of plain numbers (f32, u16, u32).
pub fn as_bytes<T: Copy>(x: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }
}

pub fn as_bytes_mut<T: Copy>(x: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, std::mem::size_of_val(x)) }
}

/// A saved KV cache: magic, n_tokens, layers, kv dim, dtype (0 f32, 1 f16) as u32, the tokens (u32), then per layer
/// K and V of positions [0, n) as raw little-endian values (`layer` writes them). Written to a .tmp file, then renamed.
pub fn write_kv_file(path: &std::path::Path, tokens: &[u32], layers: usize, kvd: usize, f16: bool, layer: &mut dyn FnMut(usize, &mut dyn std::io::Write) -> Result<()>) -> Result<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    w.write_all(KV_MAGIC)?;
    for x in [tokens.len() as u32, layers as u32, kvd as u32, u32::from(f16)] {
        w.write_all(&x.to_le_bytes())?;
    }
    w.write_all(as_bytes(tokens))?;
    for l in 0..layers {
        layer(l, &mut w)?;
    }
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Read a file written by `write_kv_file` if it holds exactly `tokens` for this shape (`layer` reads each layer's K, V).
pub fn read_kv_file(path: &std::path::Path, tokens: &[u32], layers: usize, kvd: usize, f16: bool, layer: &mut dyn FnMut(usize, &mut dyn std::io::Read) -> Result<()>) -> Result<()> {
    use std::io::Read;
    let n = tokens.len();
    let mut r = std::io::BufReader::with_capacity(8 << 20, std::fs::File::open(path)?);
    let mut hd = [0u8; 20];
    r.read_exact(&mut hd)?;
    let u = |i: usize| u32::from_le_bytes(hd[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    ensure!(&hd[..4] == KV_MAGIC && u(0) == n && u(1) == layers && u(2) == kvd && u(3) == usize::from(f16), "prompt cache {} does not match this model", path.display());
    let mut tb = vec![0u32; n];
    r.read_exact(as_bytes_mut(&mut tb))?;
    ensure!(tb == tokens, "prompt cache {} holds other tokens", path.display());
    for l in 0..layers {
        layer(l, &mut r)?;
    }
    Ok(())
}

impl crate::backend::Backend for Engine {
    fn forward(&mut self, tok: &[u32], logits: u8, dump: bool) -> Result<()> {
        Engine::forward(self, tok, logits, dump)
    }
    fn forward_tree(&mut self, tok: &[u32], parent: &[Option<usize>]) -> Result<()> {
        Engine::forward_tree(self, tok, parent)
    }
    fn commit_tree(&mut self, path: &[usize]) -> Result<()> {
        Engine::commit_tree(self, path)
    }
    fn supports_tree(&self) -> bool {
        !self.has_ring && self.prefix.is_none()
    }
    fn kv_tag(&self) -> Option<String> {
        Engine::kv_tag(self)
    }
    fn save_kv(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        Engine::save_kv(self, path, tokens)
    }
    fn load_kv(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        Engine::load_kv(self, path, tokens)
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn all_logits(&self) -> &[f32] {
        &self.all_logits
    }
    fn dump_hidden(&self) -> Option<&[f32]> {
        self.dump_hidden.as_deref()
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn set_pos(&mut self, p: usize) -> Result<()> {
        Engine::set_pos(self, p)
    }
    fn reset(&mut self) {
        self.pos = 0;
        self.ring_floor = 0;
        if let Some(k) = self.keel.as_mut() {
            k.reset();
        }
        if let Some(d) = self.kvdev.as_mut() {
            d.reset();
        }
    }
    fn ctx(&self) -> usize {
        self.opt.ctx
    }
    fn keel(&mut self, cmd: &[&str]) -> Option<String> {
        if cmd.first() == Some(&"SCORE") {
            // per full-attention layer: sd of the attention-logit error scale*q.(k_coded - k_exact) over every head and
            // coded row since KEEL MARK, for the query of the last token of the last forward; and relative to sd(score)
            let Some(kl) = self.keel.as_ref() else { return Some("ERR keel off".into()) };
            let (nh, nkv, hd) = (self.m.heads, self.m.kv_heads, self.m.head_dim);
            let scale = 1.0 / (hd as f32).sqrt();
            let mut parts = Vec::new();
            for l in self.full_layers() {
                if self.last_q[l].len() != nh * hd {
                    continue;
                }
                let rows = KeelRowsRef { kv: &self.kv[l].kv, kvd: nkv * hd };
                let (se, ss, n) = kl.score_error(l, &self.last_q[l], nh, nkv, hd, scale, &rows);
                if n > 0 {
                    parts.push(format!("{l}:{:.5}:{:.5}", (se / n as f64).sqrt(), (se / ss.max(1e-30)).sqrt()));
                }
            }
            return Some(format!("OK score {}", parts.join(" ")));
        }
        if cmd.first() == Some(&"CENSUS") {
            // offset census of the exact keys of every full-attention layer over [sinks=4, pos): KEEL must be off
            let Some(path) = cmd.get(1) else { return Some("ERR keel CENSUS path".into()) };
            if self.keel.as_ref().map_or(false, |k| k.rows_coded > 0) {
                return Some("ERR keel CENSUS needs exact rows: KEEL OFF and RESET first".into());
            }
            let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
            let rope = KeelRope { cos: &self.cos, sin: &self.sin, half: self.half };
            let full = self.full_layers();
            let mut rows: Vec<(usize, KeelRows)> = Vec::new();
            for (l, kvl) in self.kv.iter_mut().enumerate() {
                if full.contains(&l) {
                    rows.push((l, KeelRows { kv: &mut kvl.kv, kvd: nkv * hd }));
                }
            }
            let layers: Vec<(usize, &dyn crate::keel::Rows)> = rows.iter().map(|(l, r)| (*l, r as &dyn crate::keel::Rows)).collect();
            return Some(crate::keel::census_csv(path, cmd.get(2).copied().unwrap_or("model"), 4, self.pos, nkv, hd, self.half, layers, &rope));
        }
        if cmd.first() == Some(&"AGE") {
            // code every row that is out of the hot window now (as the next forward would), mirroring the codes
            let Some(k) = self.keel.as_ref() else { return Some("ERR keel off".into()) };
            let before = k.rows_coded;
            let t0 = Instant::now();
            self.keel_age(0);
            let k = self.keel.as_ref().unwrap();
            return Some(format!("OK age {} rows in {:.2} s | {}", k.rows_coded - before, t0.elapsed().as_secs_f64(), k.stats()));
        }
        if cmd.first() == Some(&"SET") {
            // the places keel_age never codes: a GPU layer prefix (split mode) and the device forward
            if self.prefix.is_some() {
                return Some("ERR keel: not with GPU layers in front (split mode) - use mode cpu or auto without gpu_layers".into());
            }
            if self.lm.is_some() {
                return Some("ERR keel: not with the device forward (it keeps the exact cache on the GPU)".into());
            }
        }
        let (layers, pos, kvd) = (self.m.layers, self.pos, self.m.kv_heads * self.m.head_dim);
        let kv = &mut self.kv;
        Some(crate::keel::command(&mut self.keel, layers, pos, cmd, &mut |rows| {
            for (l, p, k, v) in rows {
                KeelRows { kv: &mut kv[l].kv, kvd }.set_row(p, &k, &v);
            }
        }))
    }
    fn ledger_tag(&self) -> Option<String> {
        Engine::ledger_tag(self)
    }
    fn ledger_keep_codes(&mut self) {
        Engine::ledger_keep_codes(self)
    }
    fn ledger_mark(&mut self, tokens: &[u32]) {
        Engine::ledger_mark(self, tokens)
    }
    fn save_ledger(&mut self, dir: &std::path::Path, tokens: &[u32]) -> Result<String> {
        Engine::save_ledger(self, dir, tokens)
    }
    fn load_ledger(&mut self, dir: &std::path::Path, prompt: &[u32], at_least: usize) -> Result<usize> {
        Engine::load_ledger(self, dir, prompt, at_least)
    }
    fn wants_ring_marks(&self) -> bool {
        Engine::wants_ring_marks(self)
    }
    fn ledger_warm(&mut self, dir: &std::path::Path) -> Option<Result<String>> {
        Engine::ledger_warm(self, dir)
    }
    fn warm_status(&self) -> Option<String> {
        Engine::warm_status(self)
    }
    fn rebuild(&mut self, toks: &[u32], precise: bool) -> Option<Result<String>> {
        let f = REBUILD_HOOK.get()?;
        crate::Backend::reset(self);
        Some(f(self, toks, precise))
    }
    fn kvdev(&mut self, cmd: &[&str]) -> Option<String> {
        let Some(d) = self.kvdev.as_ref() else { return Some("ERR no KV device (serve --kv-dev)".into()) };
        let r = match cmd {
            ["OFF"] => {
                self.kvmode = 0;
                "OK off".to_string()
            }
            ["F16"] => {
                self.kvmode = 1;
                "OK f16".to_string()
            }
            ["KEEL"] => {
                self.kvmode = 2;
                "OK keel".to_string()
            }
            ["PREFILL", "ON"] => {
                self.kv_prefill = true;
                "OK prefill on".to_string()
            }
            ["PREFILL", "OFF"] => {
                self.kv_prefill = false;
                "OK prefill off".to_string()
            }
            ["STATS"] => format!("V mode {} prefill {} fallbacks {} | {}", ["off", "f16", "keel"][self.kvmode as usize], self.kv_prefill, self.kv_fallbacks, d.describe()),
            _ => "ERR kvdev: OFF | F16 | KEEL | PREFILL ON|OFF | STATS".to_string(),
        };
        Some(r)
    }
    fn batch(&self) -> usize {
        self.opt.batch
    }
    fn abort_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.abort.clone()
    }
    fn timing(&self) -> Timing {
        self.timing.clone()
    }
    fn pinned_bytes(&self) -> u64 {
        self.store.pinned_bytes()
    }
    fn meta(&self) -> &ModelMeta {
        &self.m
    }
    fn expert_stats(&self) -> Option<(u64, u64, usize)> {
        Engine::expert_stats(self)
    }
    fn expert_tiers(&self) -> Option<(u64, u64, u64, usize, usize)> {
        Engine::expert_tiers(self)
    }
    fn expert_cache(&self) -> Option<(u64, usize)> {
        self.experts.as_ref().map(|e| (e.bytes().0, e.capacity()))
    }
    fn expert_use(&self) -> Option<crate::hot::Counts> {
        self.experts.as_ref().map(|e| crate::hot::Counts { uses: e.uses.clone(), reads: e.reads.clone() })
    }
    fn hot_stats(&self) -> Option<(usize, u64, u64)> {
        self.experts.as_ref().and_then(|e| e.hot_stats())
    }
}

/// KEEL row access to one layer's KV (slot = position: KEEL skips ring layers).
struct KeelRows<'a> {
    kv: &'a mut Kv,
    kvd: usize,
}

impl KeelRows<'_> {
    fn set_row(&mut self, p: usize, k: &[f32], v: &[f32]) {
        let o = p * self.kvd;
        match self.kv {
            Kv::F32 { k: kc, v: vc } => {
                kc[o..o + self.kvd].copy_from_slice(k);
                vc[o..o + self.kvd].copy_from_slice(v);
            }
            Kv::F16 { k: kc, v: vc } => {
                for d in 0..self.kvd {
                    kc[o + d] = f32_to_f16(k[d]);
                    vc[o + d] = f32_to_f16(v[d]);
                }
            }
        }
    }
}

impl crate::keel::Rows for KeelRows<'_> {
    fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]) {
        let o = p * self.kvd;
        match &*self.kv {
            Kv::F32 { k: kc, v: vc } => {
                k.copy_from_slice(&kc[o..o + self.kvd]);
                v.copy_from_slice(&vc[o..o + self.kvd]);
            }
            Kv::F16 { k: kc, v: vc } => {
                for d in 0..self.kvd {
                    k[d] = kernels::f16_to_f32(kc[o + d]);
                    v[d] = kernels::f16_to_f32(vc[o + d]);
                }
            }
        }
    }
    fn set(&mut self, p: usize, k: &[f32], v: &[f32]) {
        self.set_row(p, k, v);
    }
}

/// read-only KEEL view of one layer's KV rows (KEEL SCORE)
struct KeelRowsRef<'a> {
    kv: &'a Kv,
    kvd: usize,
}

impl crate::keel::Rows for KeelRowsRef<'_> {
    fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]) {
        let o = p * self.kvd;
        match self.kv {
            Kv::F32 { k: kc, v: vc } => {
                k.copy_from_slice(&kc[o..o + self.kvd]);
                v.copy_from_slice(&vc[o..o + self.kvd]);
            }
            Kv::F16 { k: kc, v: vc } => {
                for d in 0..self.kvd {
                    k[d] = kernels::f16_to_f32(kc[o + d]);
                    v[d] = kernels::f16_to_f32(vc[o + d]);
                }
            }
        }
    }
    fn set(&mut self, _p: usize, _k: &[f32], _v: &[f32]) {
        unreachable!("read-only rows")
    }
}

/// KEEL view of this engine's RoPE tables (cos/sin may carry a YaRN scale, so the inverse divides by cos^2 + sin^2).
struct KeelRope<'a> {
    cos: &'a [f32],
    sin: &'a [f32],
    half: usize,
}

impl crate::keel::Rope for KeelRope<'_> {
    fn half(&self) -> usize {
        self.half
    }
    fn apply(&self, p: usize, x: &mut [f32], inverse: bool) {
        let (cs, sn) = (&self.cos[p * self.half..(p + 1) * self.half], &self.sin[p * self.half..(p + 1) * self.half]);
        if !inverse {
            kernels::rope_head(x, cs, sn);
            return;
        }
        for i in 0..self.half {
            let (y0, y1, c, s) = (x[i], x[i + self.half], cs[i], sn[i]);
            let r2 = c * c + s * s;
            x[i] = (y0 * c + y1 * s) / r2;
            x[i + self.half] = (y1 * c - y0 * s) / r2;
        }
    }
}

#[cfg(test)]
mod keel_rope_tests {
    use super::KeelRope;
    use crate::keel::Rope;

    /// gpt-oss YaRN tables carry a scale on cos and sin: the KEEL inverse must still undo RoPE exactly.
    #[test]
    fn scaled_rope_round_trip() {
        let (half, ctx, sc) = (32usize, 300usize, 1.3466f32);
        let (mut cos, mut sin) = (vec![0f32; ctx * half], vec![0f32; ctx * half]);
        for p in 0..ctx {
            for i in 0..half {
                let a = p as f32 * 150000f32.powf(-2.0 * i as f32 / 64.0);
                cos[p * half + i] = a.cos() * sc;
                sin[p * half + i] = a.sin() * sc;
            }
        }
        let r = KeelRope { cos: &cos, sin: &sin, half };
        let x0: Vec<f32> = (0..64).map(|i| ((i * 29 % 13) as f32 - 6.0) * 0.21).collect();
        for p in [0usize, 1, 77, 299] {
            let mut x = x0.clone();
            r.apply(p, &mut x, false);
            r.apply(p, &mut x, true);
            for (a, b) in x.iter().zip(&x0) {
                assert!((a - b).abs() < 1e-5, "p {p}: {a} vs {b}");
            }
        }
    }
}

/// y[t][r] = W[r] . x[t] for f32 W (rows x cols), n vectors; f64 accumulation (the folded H matrices)
fn mv_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], n: usize) {
    let mut tmp = vec![0f32; rows * n];
    tmp.par_chunks_mut(n).enumerate().with_min_len(16).for_each(|(r, o)| {
        let wr = &w[r * cols..(r + 1) * cols];
        for t in 0..n {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut a = [0f64; 4];
            let mut c = 0;
            while c + 4 <= cols {
                for k in 0..4 {
                    a[k] += wr[c + k] as f64 * xt[c + k] as f64;
                }
                c += 4;
            }
            let mut s = (a[0] + a[1]) + (a[2] + a[3]);
            while c < cols {
                s += wr[c] as f64 * xt[c] as f64;
                c += 1;
            }
            o[t] = s as f32;
        }
    });
    for r in 0..rows {
        for t in 0..n {
            y[t * rows + r] = tmp[r * n + t];
        }
    }
}
