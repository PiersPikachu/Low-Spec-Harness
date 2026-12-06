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
            Some(ExpertCache::new(&vault, mo, m.layers, budget, io.buffered_only()).with_read_threads(opt.expert_read_threads).with_hot(opt.hot_dir.as_deref(), &vault, &m)?)
        } else {
            None
        };
        let embed = Embed::open(&vault, &m)?;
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
        })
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
        ensure!(!self.has_ring || self.pos - p <= self.opt.kv_margin, "ring {p} (pos {}, rollback limit {})", self.pos, self.opt.kv_margin);
        self.pos = p;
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
        let n = tok.len();
        let m = self.m.clone();
        let hid = m.hidden;
        ensure!(self.pos + n <= self.opt.ctx, "context full ({} + {n} > {})", self.pos, self.opt.ctx);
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
        mm(&mut off, 0, &xn, &mut q)?;
        mm(&mut off, 1, &xn, &mut k)?;
        mm(&mut off, 2, &xn, &mut v)?;
        if let Some(p) = &pt {
            p.apply(l, 0, &xn, &mut q, n);
            p.apply(l, 1, &xn, &mut k, n);
            p.apply(l, 2, &xn, &mut v, n);
        }
        add_bias(&mut q, n, qd, bq);
        add_bias(&mut k, n, kvd, bk);
        add_bias(&mut v, n, kvd, bv);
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
        let gpu_att = off.is_some() && !ring && sinks.is_none() && matches!(kvl.kv, Kv::F32 { .. });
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
        let mut o = vec![0f32; n * hid];
        mm(&mut off, 3, &att, &mut o)?;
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
            return Ok(Embed { quant: Some((q[4] as u32, sub)), codec: m.codec, rows, cols, es0: 0, sm0: 0, off: vec![], lut: vec![], r: 0, freq: [0; 256] });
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
                Ok(Embed { quant: None, codec: Codec::Huff4, rows, cols, es0, sm0, off, lut: build_lut(&len), r: 0, freq: [0; 256] })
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
                Ok(Embed { quant: None, codec: Codec::Rans4, rows, cols, es0, sm0, off, lut: vec![], r, freq })
            }
        }
    }

    pub(crate) fn row(&self, v: &Vault, tok: usize, out: &mut [f32]) -> Result<()> {
        if tok >= self.rows {
            bail!("token id {tok} out of range ({} rows)", self.rows);
        }
        let cols = self.cols;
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
        if self.has_ring || self.prefix.is_some() || self.m.moe.is_some() {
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
    }
    fn ctx(&self) -> usize {
        self.opt.ctx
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
