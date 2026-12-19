//! What a session needs from an engine (CPU, GPU-resident or split), and generation on top of it.

use crate::model::{End, GenStats, Timing};
use anyhow::{ensure, Result};
use cube_vault::meta::ModelMeta;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// The whole gpt-oss forward on a device with row-independent kernels (cube-gpu `GpuLm`): a row's arithmetic does not
/// depend on how the tokens are batched, so prefill, decode and a ledger rebuild write the same bits.
pub trait LmDevice: Send {
    /// rows `emb` (n x hidden: the embedding) at positions pos..pos+n; returns the final hidden states (before the final
    /// norm) of the last row, or of every row when `all`
    fn forward(&mut self, emb: &[f32], pos: usize, n: usize, all: bool) -> Result<Vec<f32>>;
    /// K and V of layer l at positions [lo, hi), as f32 (kv_heads x head_dim per row)
    fn kv_rows(&self, l: usize, lo: usize, hi: usize, k: &mut [f32], v: &mut [f32]) -> Result<()>;
    /// fp16 rows written straight into the device cache (a rebuild handing its rows over)
    fn put_rows16(&mut self, l: usize, p0: usize, k: &[u16], v: &[u16]) -> Result<()>;
    fn describe(&self) -> String;
    /// totals since the last call
    fn stats(&mut self) -> String;
    /// logits of `n` final-normed rows `xn` (n x hidden) into `out` (n x vocab) when the device holds the output layer
    fn logits(&mut self, _xn: &[f32], _n: usize, _out: &mut [f32]) -> Result<bool> {
        Ok(false)
    }
    /// device self-check (diagnostics), as text
    fn selfcheck(&mut self) -> String {
        String::new()
    }
}

pub trait Backend: Send {
    /// Run `tok` at the current position. `logits`: 0 none, 1 last token, 2 every token.
    fn forward(&mut self, tok: &[u32], logits: u8, dump: bool) -> Result<()>;
    fn logits(&self) -> &[f32];
    fn all_logits(&self) -> &[f32];
    fn dump_hidden(&self) -> Option<&[f32]> {
        None
    }
    fn pos(&self) -> usize;
    fn set_pos(&mut self, p: usize) -> Result<()>;
    fn reset(&mut self);
    fn ctx(&self) -> usize;
    fn batch(&self) -> usize;
    fn abort_flag(&self) -> Arc<AtomicBool>;
    fn timing(&self) -> Timing;
    fn pinned_bytes(&self) -> u64;
    fn meta(&self) -> &ModelMeta;
    /// Tree verification (see `Engine::forward_tree`); backends without it refuse.
    fn forward_tree(&mut self, _tok: &[u32], _parent: &[Option<usize>]) -> Result<()> {
        anyhow::bail!("this backend has no tree verification")
    }
    fn commit_tree(&mut self, _path: &[usize]) -> Result<()> {
        anyhow::bail!("this backend has no tree verification")
    }
    fn supports_tree(&self) -> bool {
        false
    }
    /// What the KV values depend on besides the vault and the tokens (the compute path): a saved prompt cache is only
    /// used by an engine with the same tag. None: this backend cannot save / load its KV cache.
    fn kv_tag(&self) -> Option<String> {
        None
    }
    /// Write the KV cache of positions [0, n) (with `tokens`, the ids at those positions) to `path`.
    fn save_kv(&self, _path: &std::path::Path, _tokens: &[u32]) -> Result<()> {
        anyhow::bail!("this backend cannot save its KV cache")
    }
    /// Replace the cache with the one in `path` if it holds exactly `tokens`; position = tokens.len().
    fn load_kv(&mut self, _path: &std::path::Path, _tokens: &[u32]) -> Result<()> {
        anyhow::bail!("this backend cannot load a KV cache")
    }
    /// The engine can save its state only at the end of a forward (recurrent layers): the session then runs the shared
    /// prompt prefix as forwards of its own, so a prompt cache can be saved at exactly its end.
    fn prefix_split(&self) -> bool {
        false
    }
    fn expert_stats(&self) -> Option<(u64, u64, usize)> {
        None
    }
    /// (RAM hits, device hits, misses, RAM slots, device slots)
    fn expert_tiers(&self) -> Option<(u64, u64, u64, usize, usize)> {
        None
    }
    /// RAM given to the expert cache (bytes) and the experts of the mean size that fit in it
    fn expert_cache(&self) -> Option<(u64, usize)> {
        None
    }
    /// bytes held for the KV cache, when the engine reports it (architecture-file engine)
    fn kv_held(&self) -> Option<u64> {
        None
    }
    /// per expert since load: uses and disk reads (MoE)
    fn expert_use(&self) -> Option<crate::hot::Counts> {
        None
    }
    /// the NVMe expert file: (experts it holds, misses read from it, of those not matching the vault's hash)
    fn hot_stats(&self) -> Option<(usize, u64, u64)> {
        None
    }
    /// measurement report of expert-route guesses (Qwen4 with `Options::route_probe`)
    fn route_probe(&self) -> Option<String> {
        None
    }
    /// KEEL KV-codec measurement (keel.rs): the serve `KEEL ...` command. None: this engine has no KEEL hook.
    fn keel(&mut self, _cmd: &[&str]) -> Option<String> {
        None
    }
    /// Decode attention on a KV device (`KvDevice`): the serve `KVDEV ...` command. None: this engine has none.
    fn kvdev(&mut self, _cmd: &[&str]) -> Option<String> {
        None
    }
    /// Replace the cache with a GPU layer-major rebuild of `toks` from position 0 (serve `REBUILD`). None: unsupported.
    fn rebuild(&mut self, _toks: &[u32], _precise: bool) -> Option<Result<String>> {
        None
    }
    /// Conversation ledger (model/ledger.rs): None = this backend cannot keep its cache in one.
    fn ledger_tag(&self) -> Option<String> {
        None
    }
    /// KEEL keeps its codes from now on, so the ledger stores coded rows compressed
    fn ledger_keep_codes(&mut self) {}
    /// remember the sliding rings now (cache position = tokens.len()) as a restore point
    fn ledger_mark(&mut self, _tokens: &[u32]) {}
    /// write positions [0, tokens.len()) to the ledger folder
    fn save_ledger(&mut self, _dir: &std::path::Path, _tokens: &[u32]) -> Result<String> {
        anyhow::bail!("this backend has no ledger")
    }
    /// restore the longest prefix of `prompt` the ledger holds if it is longer than `at_least`; the position restored
    /// (0: nothing, the cache untouched)
    fn load_ledger(&mut self, _dir: &std::path::Path, _prompt: &[u32], _at_least: usize) -> Result<usize> {
        Ok(0)
    }
    /// sliding rings: the session marks restore points at the end of each prompt
    fn wants_ring_marks(&self) -> bool {
        false
    }
    /// after a restore: fill the expert caches from the use frequencies the ledger saved (None: nothing saved / no experts)
    fn ledger_warm(&mut self, _dir: &std::path::Path) -> Option<Result<String>> {
        None
    }
    /// the background RAM fill after a warm-up: how far it got (None: none)
    fn warm_status(&self) -> Option<String> {
        None
    }
}

/// KEEL's coded range of one layer, as the engine's `Keel` has it: positions [sinks, done) are coded with `lk` / `lv`
/// Lloyd-Max levels (keel.rs), [0, sinks) and [done, pos] are exact.
#[derive(Clone, Copy, Debug)]
pub struct KeelView {
    pub sinks: usize,
    pub done: usize,
    pub lk: usize,
    pub lv: usize,
    /// keys coded after RoPE (KeelCfg::post)
    pub post: bool,
}

/// The full-attention layers' KV on another device, for decode attention there. The engine keeps its own cache as
/// before and mirrors every row it writes: exact rows (post-RoPE keys, as the CPU cache has them) with `put`, and the
/// KEEL codes of the rows that leave the hot window with `put_coded` / `set_mu` (no dequantized rows cross the bus).
pub trait KvDevice: Send {
    /// V rows arrive in the Hadamard domain (H folded into W_v / W_o): no inverse transform at decode
    fn set_fold(&mut self, _on: bool) {}
    /// exact row of layer `l` at position `p` (`k` post-RoPE)
    fn put(&mut self, l: usize, p: usize, k: &[f32], v: &[f32]) -> Result<()>;
    /// KEEL codes of row `p` of layer `l`: one level index per value (nkv x hd), one fp16-rounded scale per head
    #[allow(clippy::too_many_arguments)]
    fn put_coded(&mut self, l: usize, p: usize, lk: usize, lv: usize, post: bool, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32]) -> Result<()>;
    /// layer `l`'s frozen KEEL means (pre-RoPE keys, values; nkv x hd each)
    fn set_mu(&mut self, l: usize, mk: &[f32], mv: &[f32]) -> Result<()>;
    /// exact fp16 rows of layer `l` at positions p0.. (`kvd` values per row; a rebuilt prompt): by default row by row
    fn put_rows16(&mut self, l: usize, p0: usize, kvd: usize, k: &[u16], v: &[u16]) -> Result<()> {
        let (mut kf, mut vf) = (vec![0f32; kvd], vec![0f32; kvd]);
        for i in 0..k.len() / kvd {
            for d in 0..kvd {
                kf[d] = crate::kernels::f16_to_f32(k[i * kvd + d]);
                vf[d] = crate::kernels::f16_to_f32(v[i * kvd + d]);
            }
            self.put(l, p0 + i, &kf, &vf)?;
        }
        Ok(())
    }
    /// rows from `p` on are no longer valid (the position moved back)
    fn truncate(&mut self, p: usize);
    fn reset(&mut self);
    /// Attention of `n` consecutive tokens at positions p0.. (rotated queries `q`, n x heads x hd) over layer `l`:
    /// exact rows everywhere, or with `keel` its coded range from the codes. Ok(false): not here (the caller computes).
    #[allow(clippy::too_many_arguments)]
    fn attn(&mut self, l: usize, q: &[f32], p0: usize, n: usize, keel: Option<KeelView>, sinks: Option<&[f32]>, scale: f32, out: &mut [f32]) -> Result<bool>;
    fn describe(&self) -> String;
}

/// The output layer computed on another device: `out` (n x vocab) = lm_head(xn), `xn` already final-normed (n x hidden).
pub trait HeadDevice: Send {
    fn logits(&mut self, xn: &[f32], n: usize, out: &mut [f32]) -> Result<()>;
    fn describe(&self) -> String;
}

/// Layers `[0, layers())` of a model run on another device (split mode): hidden states in, hidden states out.
pub trait LayerPrefix: Send {
    fn layers(&self) -> usize;
    /// `h`: n x hidden at positions pos0..pos0+n; `dump`: append the last token's hidden state after each layer
    fn run(&mut self, h: &mut [f32], n: usize, pos0: usize, dump: Option<&mut Vec<f32>>) -> Result<()>;
}

/// Runs a dense layer's seven matrix products on another device (the GPU) while everything else (norms, RoPE, attention
/// over the KV cache, tree masks, patches, biases) stays on the CPU. `load` gets the layer's stream bytes (exactly the
/// vault's, as the CPU engine would decode them) before its products are asked for.
pub trait LayerOffload: Send {
    fn load(&mut self, layer: usize, stream: &[u8]) -> Result<()>;
    /// y (n x rows) = x (n x cols) W^T for matrix `i` (0-6: q k v o gate up down) of the loaded layer
    fn mv(&mut self, i: usize, x: &[f32], y: &mut [f32], n: usize) -> Result<()>;
    /// Attention of n tokens: `q` n x (nh*hd) rotated queries, `k`/`v` the layer's KV slots (slots x nkv*hd), token t's
    /// slots `keys[koff[t]..koff[t+1]]`; `out` n x (nh*hd). Ok(false): not done here (the engine computes it). A token's
    /// result must depend on its own query and slots only.
    #[allow(clippy::too_many_arguments)]
    fn attn(&mut self, _q: &[f32], _k: &[f32], _v: &[f32], _keys: &[u32], _koff: &[u32], _out: &mut [f32], _nh: usize, _nkv: usize, _hd: usize, _scale: f32) -> Result<bool> {
        Ok(false)
    }
    fn describe(&self) -> String;
    /// stable name of where the products run (part of a saved prompt cache's key)
    fn tag(&self) -> String;
    /// layers whose streams this device holds itself: the engine never reads them and calls `load` with an empty blob
    fn held(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// Prefill `prompt` at the current position (chunks of the batch size, logits for the last one).
pub fn prefill(b: &mut dyn Backend, prompt: &[u32]) -> Result<()> {
    let bs = b.batch().max(1);
    let abort = b.abort_flag();
    let mut i = 0;
    while i < prompt.len() {
        ensure!(!abort.load(Ordering::SeqCst), "aborted");
        let n = (prompt.len() - i).min(bs);
        let last = i + n == prompt.len();
        b.forward(&prompt[i..i + n], u8::from(last), false)?;
        i += n;
    }
    Ok(())
}

/// The serve protocol's GEN, in process: prefill, then sample up to `max_new` tokens. `on_token(tokens so far)` runs after
/// every token and returns true to stop. Same token sequence as `nvme_engine_u` for the same seed and logits.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    b: &mut dyn Backend,
    prompt: &[u32],
    max_new: usize,
    temp: f32,
    topp: f32,
    topk: i32,
    seed: u64,
    eos: &[u32],
    on_token: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, End, GenStats)> {
    let ctx = b.ctx();
    ensure!(b.pos() + prompt.len() + 1 <= ctx, "context full: position {} + {} prompt tokens > {ctx}", b.pos(), prompt.len());
    let abort = b.abort_flag();
    let mut rng = crate::sample::Rng::new(seed);
    let tp = Instant::now();
    prefill(b, prompt)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;
    let mut tok = crate::sample::sample(b.logits(), temp, topp, topk, &mut rng) as u32;
    let mut out: Vec<u32> = Vec::new();
    let mut tms: Vec<f64> = Vec::new();
    let (mut sw, mut sr, mut sb) = (0f64, 0f64, 0f64);
    let end;
    loop {
        ensure!(!abort.load(Ordering::SeqCst), "aborted");
        out.push(tok);
        let stop = on_token(&out);
        if eos.contains(&tok) {
            end = End::Eos;
            break;
        }
        if out.len() >= max_new {
            b.forward(&[tok], 0, false)?;
            end = End::Max;
            break;
        }
        if stop {
            b.forward(&[tok], 0, false)?;
            end = End::Stop;
            break;
        }
        if b.pos() + 1 >= ctx {
            end = End::Ctx;
            break;
        }
        let t1 = Instant::now();
        b.forward(&[tok], 1, false)?;
        tok = crate::sample::sample(b.logits(), temp, topp, topk, &mut rng) as u32;
        tms.push(t1.elapsed().as_secs_f64() * 1e3);
        let t = b.timing();
        sw += t.wait_ms;
        sr += t.read_ms;
        sb += t.bytes_read as f64;
    }
    let nd = tms.len();
    let mut st = GenStats { prefill_ms, decode_tokens: nd, resident_mb: b.pinned_bytes() as f64 / 1e6, ..Default::default() };
    if nd > 0 {
        let dec: f64 = tms.iter().sum();
        let mut s = tms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        st.tok_s = 1000.0 * nd as f64 / dec;
        st.ms_tok = dec / nd as f64;
        st.p50_ms = s[((nd - 1) as f64 * 0.5) as usize];
        st.stall_pct = if dec > 0.0 { 100.0 * sw / dec } else { 0.0 };
        st.read_mbps = if sr > 0.0 { sb / 1e3 / sr } else { 0.0 };
        st.streamed_mb_tok = sb / 1e6 / nd as f64;
    }
    Ok((out, end, st))
}

/// A stand-in for a device offload that computes on the CPU with the vault's own kernels: the same plumbing as the GPU
/// offload (the layer's stream copied at `load`, products asked by index), so the engine side can be checked without a
/// GPU - its output must be bit-identical to the plain CPU engine.
pub struct HostOffload {
    codec: cube_vault::Codec,
    blob: Vec<u8>,
    /// layers held here (the stand-in of VRAM-resident layers), and the one loaded if it is held
    hold: std::collections::HashMap<usize, Vec<u8>>,
    cur: Option<usize>,
    pub loads: usize,
    pub held_loads: usize,
    pub products: usize,
    pub attns: usize,
}

impl HostOffload {
    pub fn new(codec: cube_vault::Codec) -> HostOffload {
        HostOffload { codec, blob: Vec::new(), hold: Default::default(), cur: None, loads: 0, held_loads: 0, products: 0, attns: 0 }
    }
    /// keep these layers' streams here (read once now), like VRAM-resident layers
    pub fn hold(&mut self, v: &cube_vault::Vault, layers: &[usize]) -> Result<()> {
        for &l in layers {
            self.hold.insert(l, v.read_stream_checked(l)?);
        }
        Ok(())
    }
}

impl LayerOffload for HostOffload {
    fn load(&mut self, layer: usize, stream: &[u8]) -> Result<()> {
        self.loads += 1;
        if self.hold.contains_key(&layer) {
            ensure!(stream.is_empty(), "layer {layer} is held here but the engine read it");
            self.cur = Some(layer);
            self.held_loads += 1;
            return Ok(());
        }
        ensure!(!stream.is_empty(), "layer {layer}: empty stream");
        self.cur = None;
        self.blob.clear();
        self.blob.extend_from_slice(stream);
        Ok(())
    }
    fn held(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.hold.keys().copied().collect();
        v.sort();
        v
    }
    fn mv(&mut self, i: usize, x: &[f32], y: &mut [f32], n: usize) -> Result<()> {
        let blob = match self.cur {
            Some(l) => &self.hold[&l],
            None => &self.blob,
        };
        let subs = cube_vault::stream::sub_blobs(blob)?;
        ensure!(i < subs.len(), "matrix {i} of {}", subs.len());
        crate::kernels::mat_of(self.codec, subs[i])?.mv(x, y, n);
        self.products += 1;
        Ok(())
    }
    /// the engine's own f32 attention, in its order, from the flattened slot lists (checks the lists, not a device)
    fn attn(&mut self, q: &[f32], k: &[f32], v: &[f32], keys: &[u32], koff: &[u32], out: &mut [f32], nh: usize, nkv: usize, hd: usize, scale: f32) -> Result<bool> {
        let (qd, kvd, grp) = (nh * hd, nkv * hd, nh / nkv);
        for t in 0..koff.len() - 1 {
            let ks = &keys[koff[t] as usize..koff[t + 1] as usize];
            for hh in 0..nh {
                let qh = &q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                let kvh = hh / grp;
                let mut sc = vec![0f32; ks.len()];
                let mut mx = -1e30f32;
                for (i, &sl) in ks.iter().enumerate() {
                    let kk = &k[sl as usize * kvd + kvh * hd..sl as usize * kvd + (kvh + 1) * hd];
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
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0f32 / sum;
                let o = &mut out[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                o.fill(0.0);
                for (i, &sl) in ks.iter().enumerate() {
                    let vv = &v[sl as usize * kvd + kvh * hd..sl as usize * kvd + (kvh + 1) * hd];
                    let w = sc[i] * inv;
                    for d in 0..hd {
                        o[d] += w * vv[d];
                    }
                }
            }
        }
        self.attns += 1;
        Ok(true)
    }
    fn tag(&self) -> String {
        "host".into()
    }
    fn describe(&self) -> String {
        format!("host stand-in offload ({} layers held, {} layer loads of which {} held, {} products, {} attention calls)", self.hold.len(), self.loads, self.held_loads, self.products, self.attns)
    }
}
