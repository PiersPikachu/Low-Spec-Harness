//! Qwen4-MoE (text) on the CPU, streaming its weights from a vault: hyper-connections, Gated DeltaNet, QSA indexed
//! attention, the n-gram embedding (PLE) and experts with a shared expert. The maths is docs/QWEN4_MOE.md; the
//! reference it was checked against is tools/qwen4/ref_numpy.py (and transformers through its golden outputs).
//!
//! Layer streams go through the same `StreamStore` as the other engines (pinning, read-ahead), experts through the
//! same `ExpertCache`. DeltaNet layers keep a fixed-size recurrent state, so moving the position back restores the
//! latest state snapshot at or before it and runs the tokens after it again (snapshots are taken after prompts).

use crate::kernels::{self, Mat};
use crate::model::{qwen_expert, Embed, Options, Timing};
use crate::store::{ExpertCache, StreamStore};
use anyhow::{ensure, Context, Result};
use cube_vault::meta::{ModelMeta, Ple, Qwen4};
use cube_vault::{huff4::Huff4, stream, Rope, Vault};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// matrices of one layer stream, by sub-blob index
struct LayerIx {
    attn_hc: Hc,
    mlp_hc: Hc,
    mix: Mix,
    router: usize,
    sh_gate: usize,
    sh_up: usize,
    sh_down: usize,
    sh_scale: usize,
    ple: Option<PleIx>,
}

struct Hc {
    down: usize,
    up: usize,
    inject: usize,
    norm: (usize, usize),
}

enum Mix {
    Lin { qkv: usize, z: usize, b: usize, a: usize, out: usize, conv: (usize, usize), a_log: (usize, usize), dt_bias: (usize, usize), norm: (usize, usize) },
    Qsa { q: usize, k: usize, v: usize, o: usize, iqk: usize, qn: (usize, usize), kn: (usize, usize), iqn: (usize, usize), ikn: (usize, usize) },
}

struct PleIx {
    p: Ple,
    key: usize,
    value: usize,
    conv: (usize, usize),
    norm_conv: (usize, usize),
    norm_key: (usize, usize),
    norm_query: (usize, usize),
}

/// per-layer state
#[derive(Clone)]
enum St {
    /// last K-1 conv inputs (oldest first), recurrent state nv x dk x dv
    Lin { conv: Vec<Vec<f32>>, s: Vec<f32> },
    /// keys / values (ctx x nkv*hd), raw indexer keys (ctx x idim), compressed group keys (ctx/R x idim), normed + rotated
    Qsa { k: Vec<f32>, v: Vec<f32>, ik: Vec<f32>, gk: Vec<f32> },
}

/// PLE state: the previous n-1 token ids and the last (K-1)*n conv inputs (oldest first)
#[derive(Clone, Default)]
struct PleSt {
    ids: Vec<u32>,
    hist: Vec<Vec<f32>>,
}

#[derive(Clone)]
struct Snap {
    pos: usize,
    lin: Vec<Option<(Vec<Vec<f32>>, Vec<f32>)>>,
    ple: Vec<PleSt>,
}

pub struct Qwen4Engine {
    pub abort: Arc<std::sync::atomic::AtomicBool>,
    pub vault: Vault,
    pub m: ModelMeta,
    q: Qwen4,
    pub opt: Options,
    store: StreamStore,
    experts: ExpertCache,
    embed: Embed,
    lx: Vec<LayerIx>,
    st: Vec<St>,
    ple_st: Vec<PleSt>,
    /// stream headers of the n-gram tables (sub-blob offsets), read once
    tab_hdr: HashMap<usize, Vec<u64>>,
    mixer_norm: (usize, usize),
    /// the final hyper-connection mixer stream (two small matrices), read once
    mixer: Vec<u8>,
    inv: Vec<f32>,
    eos: u32,
    /// DeltaNet output gate: sigmoid (released model) or silu
    gate_sigmoid: bool,
    pub pos: usize,
    toks: Vec<u32>,
    snaps: Vec<Snap>,
    pub logits: Vec<f32>,
    pub all_logits: Vec<f32>,
    pub timing: Timing,
    /// output layer on another device (VRAM): logits from the mixed hidden state
    pub head: Option<Box<dyn crate::backend::HeadDevice>>,
    /// measurement only (`Options::route_probe`): how well each layer's experts could be guessed before its router runs
    probe: Option<RouteProbe>,
    /// KEEL KV-codec measurement on the QSA layers' K/V (keel.rs); the indexer keys stay exact
    pub keel: Option<crate::keel::Keel>,
    /// per layer, the rotated query of the last token of the last forward (KEEL SCORE)
    last_q: Vec<Vec<f32>>,
}

/// Measurement only: nothing is read ahead from these guesses. For each decode token and MoE layer l >= 1, three
/// guesses of layer l's experts, scored against the experts its router then picks:
/// - early: layer l's router on the state after layer l-1's attention, before layer l-1's experts (the most time to
///   read ahead: all of layer l-1's expert reads and compute)
/// - late: layer l's router on the state after layer l-1, skipping layer l's attention (time: that attention only)
/// - repeat: the experts layer l used for the previous token
/// - control: layer l's router on its own input (no time to read ahead): must be 100%, checks the scoring
#[derive(Default)]
struct RouteProbe {
    early: Option<Vec<f32>>,
    late: Option<Vec<f32>>,
    /// the experts each layer used for the newest token
    prev: Vec<Option<Vec<usize>>>,
    /// guesses (expert ids, best first) for the layer running now: early, late, repeat
    guess: [Option<Vec<usize>>; 4],
    /// the experts the router picked in the layer running now (newest token)
    truth: Option<Vec<usize>>,
    /// per guess: samples, all top_k right, sum of right ones, all top_k within the guess's best 16 / 32
    n: [u64; 4],
    exact: [u64; 4],
    right: [u64; 4],
    in16: [u64; 4],
    in32: [u64; 4],
    top_k: usize,
}

impl RouteProbe {
    fn score(&mut self) {
        let Some(t) = self.truth.clone() else { return };
        for g in 0..4 {
            let Some(gs) = &self.guess[g] else { continue };
            let within = |w: usize| t.iter().filter(|e| gs[..w.min(gs.len())].contains(e)).count();
            let r = within(self.top_k);
            self.n[g] += 1;
            self.right[g] += r as u64;
            self.exact[g] += (r == t.len()) as u64;
            self.in16[g] += (within(16) == t.len()) as u64;
            self.in32[g] += (within(32) == t.len()) as u64;
        }
    }

    fn report(&self) -> String {
        let names = ["early (before the previous layer's experts)", "late (after the previous layer)", "repeat (the previous token's)", "control (this layer's own input, no time to read ahead)"];
        let k = self.top_k.max(1);
        let parts: Vec<String> = (0..4)
            .map(|g| {
                let n = self.n[g].max(1) as f64;
                let mut x = format!(
                    "{}: all {k} right in {:.1}% of {} layer-tokens, {:.2} of {k} right on average",
                    names[g],
                    100.0 * self.exact[g] as f64 / n,
                    self.n[g],
                    self.right[g] as f64 / n
                );
                if g != 2 {
                    x += &format!(", all {k} within its best 16: {:.1}%, best 32: {:.1}%", 100.0 * self.in16[g] as f64 / n, 100.0 * self.in32[g] as f64 / n);
                }
                x
            })
            .collect();
        format!("route guesses (measured, nothing read ahead): {}", parts.join("; "))
    }
}

const SNAPS: usize = 4;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Qwen4 RMSNorm: x / sqrt(mean(x^2) + eps) * (one + w), per group of `w.len()` values when `x` is longer.
/// `one` is 1 for weights stored as `w` (bf16 release) and 0 for weights stored folded as `1 + w` (mlx-lm).
fn rms1p(x: &mut [f32], w: &[f32], eps: f32, one: f32) {
    for g in x.chunks_mut(w.len()) {
        let ss: f32 = g.iter().map(|v| v * v).sum::<f32>() / g.len() as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        for (v, wi) in g.iter_mut().zip(w) {
            *v = *v * inv * (one + wi);
        }
    }
}

/// rotate_half RoPE on the first 2*inv.len() dims
fn rope(x: &mut [f32], pos: usize, inv: &[f32]) {
    let half = inv.len();
    for i in 0..half {
        let f = pos as f32 * inv[i];
        let (s, c) = f.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

impl Qwen4Engine {
    /// KEEL: code the QSA rows that leave the hot window before `n` new tokens run.
    fn keel_age(&mut self, n: usize) {
        let Some(kl) = self.keel.as_mut() else { return };
        let upto = (self.pos + n).saturating_sub(kl.cfg.window).min(self.pos);
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let rope = Q4Rope { inv: &self.inv };
        for (l, st) in self.st.iter_mut().enumerate() {
            if let St::Qsa { k, v, .. } = st {
                let mut rows = Q4Rows { k, v, kvd: nkv * hd };
                kl.age(l, upto, nkv, hd, &mut rows, &rope);
            }
        }
    }

    /// the constant `rms1p` adds to a stored norm weight: 1 for `w`, 0 for weights stored folded as `1 + w`
    fn norm_one(&self) -> f32 {
        if self.q.norm_folded {
            0.0
        } else {
            1.0
        }
    }

    pub fn open(vault: Vault, opt: Options) -> Result<Qwen4Engine> {
        let m = vault.meta().clone();
        let q = m.qwen4.clone().context("not a Qwen4-MoE vault")?;
        let mo = m.moe.clone().context("Qwen4 vault without experts")?;
        ensure!(m.tensors.len() > 0, "vault has no tensor table");
        let mut sub: HashMap<&str, (usize, usize)> = HashMap::new();
        let mut res: HashMap<&str, (usize, usize)> = HashMap::new();
        for t in &m.tensors {
            match (t.stream, t.sub, t.resident) {
                (Some(s), Some(k), _) if s < m.layers || s == q.mixer_stream => {
                    sub.insert(t.name.as_str(), (s, k));
                }
                (_, _, Some(r)) => {
                    res.insert(t.name.as_str(), r);
                }
                _ => {}
            }
        }
        let p = &q.prefix;
        let mut lx = Vec::with_capacity(m.layers);
        for l in 0..m.layers {
            let n = |r: &str| format!("{p}layers.{l}.{r}");
            let s = |r: &str| -> Result<usize> {
                let (st, k) = *sub.get(n(r).as_str()).with_context(|| format!("matrix {} missing", n(r)))?;
                ensure!(st == l, "{} is not in layer stream {l}", n(r));
                Ok(k)
            };
            let rv = |r: &str| -> Result<(usize, usize)> { res.get(n(r).as_str()).copied().with_context(|| format!("vector {} missing", n(r))) };
            let hc = |h: &str| -> Result<Hc> {
                Ok(Hc {
                    down: s(&format!("{h}.input_mix_weight_down.weight"))?,
                    up: s(&format!("{h}.input_mix_weight_up.weight"))?,
                    inject: s(&format!("{h}.block_inject_weight.weight"))?,
                    norm: rv(&format!("{h}.hc_norm.weight"))?,
                })
            };
            let mix = if q.layer_kinds[l] == 0 {
                Mix::Lin {
                    qkv: s("linear_attn.in_proj_qkv.weight")?,
                    z: s("linear_attn.in_proj_z.weight")?,
                    b: s("linear_attn.in_proj_b.weight")?,
                    a: s("linear_attn.in_proj_a.weight")?,
                    out: s("linear_attn.out_proj.weight")?,
                    conv: rv("linear_attn.conv1d.weight")?,
                    a_log: rv("linear_attn.A_log")?,
                    dt_bias: rv("linear_attn.dt_bias")?,
                    norm: rv("linear_attn.norm.weight")?,
                }
            } else {
                Mix::Qsa {
                    q: s("self_attn.q_proj.weight")?,
                    k: s("self_attn.k_proj.weight")?,
                    v: s("self_attn.v_proj.weight")?,
                    o: s("self_attn.o_proj.weight")?,
                    iqk: s("self_attn.indexer.index_qk_proj.weight")?,
                    qn: rv("self_attn.q_norm.weight")?,
                    kn: rv("self_attn.k_norm.weight")?,
                    iqn: rv("self_attn.indexer.q_layernorm.weight")?,
                    ikn: rv("self_attn.indexer.k_layernorm.weight")?,
                }
            };
            let ple = match q.ple.iter().find(|x| x.layer == l) {
                Some(pl) => Some(PleIx {
                    p: pl.clone(),
                    key: s("ple.key_proj.weight")?,
                    value: s("ple.value_proj.weight")?,
                    conv: rv("ple.conv1d.weight")?,
                    norm_conv: rv("ple.norm_conv.weight")?,
                    norm_key: rv("ple.norm_key.weight")?,
                    norm_query: rv("ple.norm_query.weight")?,
                }),
                None => None,
            };
            lx.push(LayerIx {
                attn_hc: hc("attn_hyper_connection")?,
                mlp_hc: hc("mlp_hyper_connection")?,
                mix,
                router: s("mlp.gate.weight")?,
                sh_gate: s("mlp.shared_expert.gate_proj.weight")?,
                sh_up: s("mlp.shared_expert.up_proj.weight")?,
                sh_down: s("mlp.shared_expert.down_proj.weight")?,
                sh_scale: s("mlp.shared_expert_gate.weight")?,
                ple,
            });
        }
        let mixer_norm = *res.get(format!("{p}hyper_connection_mixer.hc_norm.weight").as_str()).context("hyper_connection_mixer.hc_norm missing")?;
        let theta = match m.rope {
            Rope::Default { theta } => theta,
            _ => anyhow::bail!("Qwen4: default rope only"),
        };
        let rot = q.rot_dim;
        let inv: Vec<f32> = (0..rot / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / rot as f64)) as f32).collect();
        // vaults packed before gate_act / ngram_eos were recorded: the source config.json kept in the vault
        let src_tc = vault.file("config.json").and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()).map(|c| c.get("text_config").cloned().unwrap_or(c));
        let gate_act = match &q.gate_act {
            Some(a) => a.clone(),
            None => {
                let tc = src_tc.as_ref().context("this Qwen4 vault records no DeltaNet gate activation and holds no config.json: re-pack it")?;
                tc.get("output_gate_type").and_then(|x| x.as_str()).or_else(|| tc.get("hidden_act").and_then(|x| x.as_str())).unwrap_or("silu").to_string()
            }
        };
        ensure!(gate_act == "silu" || gate_act == "sigmoid", "DeltaNet output gate {gate_act} is not supported");
        let eos = match q.ngram_eos {
            Some(e) => e,
            None => {
                let tc = src_tc.as_ref().context("this Qwen4 vault records no n-gram EOS and holds no config.json: re-pack it")?;
                let e = tc.get("eos_token_id").context("config.json: no eos_token_id")?;
                e.as_i64().or_else(|| e.as_array().and_then(|a| a.first()).and_then(|x| x.as_i64())).context("config.json: eos_token_id")?
            }
        };
        ensure!(eos >= 0 && (eos as usize) < m.vocab, "n-gram EOS id {eos}");
        let eos = eos as u32;
        // RAM: pinned layer streams first, the rest goes to the expert cache (as the Qwen3-MoE engine)
        let io = crate::store::Io::for_vault(&vault, &opt, opt.io_mode != crate::model::IoMode::Buffered)?;
        let mut store = StreamStore::new(&vault, &m, opt.resident_mb * 1e6, 0.0, io.clone())?;
        store.choose_streaming(&m, opt.io_mode);
        let budget = if opt.expert_cache_mb > 0.0 { opt.expert_cache_mb * 1e6 } else { (opt.resident_mb * 1e6 - store.pinned_bytes() as f64).max(0.0) };
        let experts = ExpertCache::new(&vault, &mo, m.layers, budget, io.buffered_only()).with_read_threads(opt.expert_read_threads).with_hot(opt.hot_dir.as_deref(), &vault, &m)?;
        let embed = Embed::open(&vault, &m)?;
        let mixer = vault.read_stream_checked(q.mixer_stream)?;
        let probe = opt.route_probe.then(|| RouteProbe { top_k: mo.top_k, prev: vec![None; m.layers], ..Default::default() });
        let keel = crate::keel::KeelCfg::from_env().map(|c| crate::keel::Keel::new(c, m.layers));
        let mut e = Qwen4Engine {
            keel,
            last_q: vec![Vec::new(); m.layers],
            mixer,
            abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            logits: vec![0.0; m.vocab],
            all_logits: vec![],
            vault,
            q,
            opt,
            store,
            experts,
            embed,
            lx,
            st: vec![],
            ple_st: vec![],
            tab_hdr: HashMap::new(),
            mixer_norm,
            inv,
            eos,
            gate_sigmoid: gate_act == "sigmoid",
            pos: 0,
            toks: vec![],
            snaps: vec![],
            timing: Timing::default(),
            head: None,
            probe,
            m,
        };
        e.fresh_state();
        Ok(e)
    }

    fn fresh_state(&mut self) {
        let (m, q, ctx) = (&self.m, &self.q, self.opt.ctx);
        let cdim = 2 * q.lin_key_heads * q.lin_key_dim + q.lin_value_heads * q.lin_value_dim;
        self.st = (0..m.layers)
            .map(|l| {
                if q.layer_kinds[l] == 0 {
                    St::Lin { conv: vec![vec![0.0; cdim]; q.lin_conv - 1], s: vec![0.0; q.lin_value_heads * q.lin_key_dim * q.lin_value_dim] }
                } else {
                    let kvd = m.kv_heads * m.head_dim;
                    St::Qsa { k: vec![0.0; ctx * kvd], v: vec![0.0; ctx * kvd], ik: vec![0.0; ctx * q.idx_dim], gk: vec![0.0; ctx.div_ceil(q.idx_ratio) * q.idx_dim] }
                }
            })
            .collect();
        self.ple_st = q.ple.iter().map(|p| PleSt { ids: vec![self.eos; p.ngram - 1], hist: vec![] }).collect();
        self.pos = 0;
        self.toks.clear();
        if let Some(p) = self.probe.as_mut() {
            p.prev.iter_mut().for_each(|x| *x = None);
        }
    }

    fn res(&self, r: (usize, usize)) -> &[f32] {
        &self.vault.resident()[r.0..r.0 + r.1]
    }

    /// Experts evicted from the RAM cache move to this tier and are computed there (VRAM).
    pub fn attach_expert_device(&mut self, d: Box<dyn crate::store::ExpertDevice>) {
        self.experts.dev = Some(d);
    }

    /// The output layer on another device: its pinned RAM goes to the expert cache.
    pub fn attach_head(&mut self, d: Box<dyn crate::backend::HeadDevice>) -> Result<()> {
        // the output layer's RAM pin goes to layers that did not fit first (used every token), the rest to the experts
        let before = self.store.pinned_bytes();
        self.store.hold_on_device(&[self.m.lm_head_stream])?;
        self.experts.resize(before as i64 - self.store.pinned_bytes() as i64);
        self.head = Some(d);
        Ok(())
    }

    /// (RAM hits, device hits, misses, RAM slots, device slots)
    pub fn expert_tiers(&self) -> (u64, u64, u64, usize, usize) {
        let e = &self.experts;
        (e.hits - e.dev_hits, e.dev_hits, e.misses, e.capacity(), e.dev.as_ref().map_or(0, |d| d.capacity()))
    }

    fn snapshot(&self) -> Snap {
        Snap {
            pos: self.pos,
            lin: self.st.iter().map(|s| if let St::Lin { conv, s } = s { Some((conv.clone(), s.clone())) } else { None }).collect(),
            ple: self.ple_st.clone(),
        }
    }

    /// Sub-blob offsets of an n-gram table stream (read once).
    fn table_offsets(&mut self, si: usize) -> Result<()> {
        if self.tab_hdr.contains_key(&si) {
            return Ok(());
        }
        let e = *self.vault.stream(si);
        let mut h = [0u8; 8];
        self.vault.read_at(e.off, &mut h)?;
        ensure!(u32::from_le_bytes(h[0..4].try_into()?) == stream::MAGIC, "n-gram table stream {si}: bad magic");
        let n = u32::from_le_bytes(h[4..8].try_into()?) as usize;
        let mut ob = vec![0u8; 8 * n];
        self.vault.read_at(e.off + 8, &mut ob)?;
        let mut offs: Vec<u64> = ob.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        offs.push(e.size);
        self.tab_hdr.insert(si, offs);
        Ok(())
    }

    /// Rows `ids` of an n-gram table (bf16 -> f32) into `out` (ids.len() x dim): each distinct block is read once,
    /// all of them in parallel (a token needs 16 rows from 16 random places: one seek each on a disk).
    fn table_rows(&mut self, p: &Ple, ids: &[usize], out: &mut [f32]) -> Result<()> {
        let mut want: Vec<(usize, usize)> = Vec::with_capacity(ids.len());
        for &id in ids {
            ensure!(id < p.rows, "n-gram id {id} outside the {}-row table", p.rows);
            let si = p.table_stream0 + id / p.shard_rows;
            self.table_offsets(si)?;
            want.push((si, (id % p.shard_rows) / p.block_rows));
        }
        let mut uniq = want.clone();
        uniq.sort();
        uniq.dedup();
        let mut jobs: Vec<(usize, u64, usize)> = Vec::with_capacity(uniq.len());
        for &(si, blk) in &uniq {
            let offs = &self.tab_hdr[&si];
            ensure!(blk + 1 < offs.len(), "n-gram block {blk} missing in stream {si}");
            jobs.push((si, self.vault.stream(si).off + offs[blk], (offs[blk + 1] - offs[blk]) as usize));
        }
        let vault = &self.vault;
        let blocks: Vec<Vec<u8>> = std::thread::scope(|sc| -> Result<Vec<Vec<u8>>> {
            let mut all = Vec::with_capacity(jobs.len());
            for grp in jobs.chunks(16) {
                let hs: Vec<_> = grp
                    .iter()
                    .map(|&(_, off, len)| {
                        sc.spawn(move || -> Result<Vec<u8>> {
                            let mut b = vec![0u8; len];
                            vault.read_at(off, &mut b)?;
                            Ok(b)
                        })
                    })
                    .collect();
                for h in hs {
                    all.push(h.join().map_err(|_| anyhow::anyhow!("n-gram read thread panicked"))??);
                }
            }
            Ok(all)
        })?;
        self.timing.bytes_read += blocks.iter().map(|b| b.len() as u64).sum::<u64>();
        if blocks.first().map_or(false, |b| cube_vault::mlxa::is_mlxa(b)) {
            // MLX affine table blocks (as released): dequantize the row
            let parsed: Vec<cube_vault::mlxa::MlxA> = blocks.iter().map(|b| cube_vault::mlxa::MlxA::parse(b)).collect::<Result<_>>()?;
            for (i, (&id, w)) in ids.iter().zip(&want).enumerate() {
                let m = &parsed[uniq.binary_search(w).unwrap()];
                ensure!(m.cols == p.dim, "n-gram block of {} columns, table dim {}", m.cols, p.dim);
                m.row((id % p.shard_rows) % p.block_rows, &mut out[i * p.dim..(i + 1) * p.dim]);
            }
            return Ok(());
        }
        if blocks.first().map_or(false, |b| cube_vault::fp8::is_f8(b)) {
            // FP8 table blocks (as released, one scale for the table)
            let parsed: Vec<cube_vault::fp8::F8> = blocks.iter().map(|b| cube_vault::fp8::F8::parse(b)).collect::<Result<_>>()?;
            for (i, (&id, w)) in ids.iter().zip(&want).enumerate() {
                let m = &parsed[uniq.binary_search(w).unwrap()];
                ensure!(m.cols == p.dim, "n-gram block of {} columns, table dim {}", m.cols, p.dim);
                m.dequant_row((id % p.shard_rows) % p.block_rows, &mut out[i * p.dim..(i + 1) * p.dim]);
            }
            return Ok(());
        }
        let parsed: Vec<Huff4> = blocks.iter().map(|b| Huff4::parse(b)).collect::<Result<_>>()?;
        let mut bits = vec![0u16; p.dim];
        for (i, (&id, w)) in ids.iter().zip(&want).enumerate() {
            let h = &parsed[uniq.binary_search(w).unwrap()];
            h.decode_row_bits((id % p.shard_rows) % p.block_rows, &mut bits);
            for (o, b) in out[i * p.dim..(i + 1) * p.dim].iter_mut().zip(&bits) {
                *o = f32::from_bits((*b as u32) << 16);
            }
        }
        Ok(())
    }

    /// x (n x hc*hid) -> (mixed n x hid, inject n x hc); `inject` None for the final mixer
    fn gated_residual(&self, mats: &[Mat], hc: &Hc, hyper: &[f32], n: usize, want_inject: bool) -> (Vec<f32>, Vec<f32>) {
        let (h, c, eps) = (self.m.hidden, self.q.hc, self.m.rms_eps as f32);
        let one = self.norm_one();
        // hc_norm has c*h weights: stream g is normed on its own with w[g*h..(g+1)*h]
        let mut nrm = hyper[..n * c * h].to_vec();
        let w = self.res(hc.norm);
        for t in 0..n {
            for g in 0..c {
                let s = &mut nrm[(t * c + g) * h..(t * c + g + 1) * h];
                rms1p(s, &w[g * h..(g + 1) * h], eps, one);
            }
        }
        let r = mats[hc.down].rows();
        let mut d = vec![0f32; n * r];
        mats[hc.down].mv(&nrm, &mut d, n);
        for x in d.iter_mut() {
            *x = silu(*x / c as f32);
        }
        let mut mix = vec![0f32; n * c * h];
        mats[hc.up].mv(&d, &mut mix, n);
        let mut out = vec![0f32; n * h];
        for t in 0..n {
            for g in 0..c {
                for i in 0..h {
                    let k = (t * c + g) * h + i;
                    out[t * h + i] += sigmoid(mix[k]) * nrm[k];
                }
            }
            for i in 0..h {
                out[t * h + i] /= c as f32;
            }
        }
        let mut inj = vec![];
        if want_inject {
            inj = vec![0f32; n * c];
            mats[hc.inject].mv(&nrm, &mut inj, n);
            for x in inj.iter_mut() {
                *x = 2.0 * sigmoid(*x / c as f32);
            }
        }
        (out, inj)
    }

    fn deltanet(&mut self, l: usize, mats: &[Mat], x: &[f32], n: usize) -> Vec<f32> {
        let q = &self.q;
        let (nk, nv, dk, dv, kk) = (q.lin_key_heads, q.lin_value_heads, q.lin_key_dim, q.lin_value_dim, q.lin_conv);
        let Mix::Lin { qkv, z, b, a, out, conv, a_log, dt_bias, norm } = self.lx[l].mix else { unreachable!() };
        let cd = 2 * nk * dk + nv * dv;
        let mut xq = vec![0f32; n * cd];
        mats[qkv].mv(x, &mut xq, n);
        let mut zz = vec![0f32; n * nv * dv];
        mats[z].mv(x, &mut zz, n);
        let (mut bb, mut aa) = (vec![0f32; n * nv], vec![0f32; n * nv]);
        mats[b].mv(x, &mut bb, n);
        mats[a].mv(x, &mut aa, n);
        let cw = self.res(conv).to_vec(); // [cd, 1, K]
        let (al, dt, nw) = (self.res(a_log).to_vec(), self.res(dt_bias).to_vec(), self.res(norm).to_vec());
        let eps = self.m.rms_eps as f32;
        let gact: fn(f32) -> f32 = if self.gate_sigmoid { sigmoid } else { silu };
        let St::Lin { conv: hist, s } = &mut self.st[l] else { unreachable!() };
        let rep = nv / nk;
        let mut o = vec![0f32; n * nv * dv];
        for t in 0..n {
            let cur = xq[t * cd..(t + 1) * cd].to_vec();
            let mut y = vec![0f32; cd];
            for c in 0..cd {
                let mut acc = cw[c * kk + kk - 1] * cur[c];
                for j in 0..kk - 1 {
                    acc += cw[c * kk + j] * hist[j][c];
                }
                y[c] = silu(acc);
            }
            hist.remove(0);
            hist.push(cur);
            let l2 = |v: &mut [f32]| {
                let ss: f32 = v.iter().map(|x| x * x).sum();
                let inv = 1.0 / (ss + 1e-6).sqrt();
                v.iter_mut().for_each(|x| *x *= inv);
            };
            let mut qh: Vec<f32> = y[..nk * dk].to_vec();
            let mut kh: Vec<f32> = y[nk * dk..2 * nk * dk].to_vec();
            let vh = &y[2 * nk * dk..];
            qh.chunks_mut(dk).for_each(l2);
            kh.chunks_mut(dk).for_each(l2);
            let qs = 1.0 / (dk as f32).sqrt();
            let ot = &mut o[t * nv * dv..(t + 1) * nv * dv];
            s.par_chunks_mut(dk * dv).zip(ot.par_chunks_mut(dv)).enumerate().for_each(|(h, (sh, oh))| {
                let kq = h / rep;
                let (qv, kv) = (&qh[kq * dk..(kq + 1) * dk], &kh[kq * dk..(kq + 1) * dk]);
                let v = &vh[h * dv..(h + 1) * dv];
                let beta = sigmoid(bb[t * nv + h]);
                let g = -al[h].exp() * softplus(aa[t * nv + h] + dt[h]);
                let dec = g.exp();
                sh.iter_mut().for_each(|x| *x *= dec);
                // delta = (v - k^T S) * beta;  S += k delta^T;  o = q^T S
                let mut ks = vec![0f32; dv];
                for i in 0..dk {
                    let row = &sh[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        ks[j] += kv[i] * row[j];
                    }
                }
                let delta: Vec<f32> = (0..dv).map(|j| (v[j] - ks[j]) * beta).collect();
                for i in 0..dk {
                    let row = &mut sh[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        row[j] += kv[i] * delta[j];
                    }
                }
                oh.iter_mut().for_each(|x| *x = 0.0);
                for i in 0..dk {
                    let row = &sh[i * dv..(i + 1) * dv];
                    let qi = qv[i] * qs;
                    for j in 0..dv {
                        oh[j] += qi * row[j];
                    }
                }
                // RMSNormGated (weight as is) * act(z), act = output_gate_type (sigmoid) or hidden_act (silu)
                let ss: f32 = oh.iter().map(|x| x * x).sum::<f32>() / dv as f32;
                let inv = 1.0 / (ss + eps).sqrt();
                let zt = &zz[(t * nv + h) * dv..(t * nv + h + 1) * dv];
                for j in 0..dv {
                    oh[j] = oh[j] * inv * nw[j] * gact(zt[j]);
                }
            });
        }
        let mut y = vec![0f32; n * self.m.hidden];
        mats[out].mv(&o, &mut y, n);
        y
    }

    fn attention(&mut self, l: usize, mats: &[Mat], x: &[f32], n: usize, pos0: usize) -> Vec<f32> {
        let (nh, nkv, hd, hid) = (self.m.heads, self.m.kv_heads, self.m.head_dim, self.m.hidden);
        let (ni, di, rr, budget) = (self.q.idx_heads, self.q.idx_dim, self.q.idx_ratio, self.q.idx_budget);
        let Mix::Qsa { q, k, v, o, iqk, qn, kn, iqn, ikn } = self.lx[l].mix else { unreachable!() };
        let kvd = nkv * hd;
        let mut qg = vec![0f32; n * nh * 2 * hd];
        mats[q].mv(x, &mut qg, n);
        let (mut kk, mut vv) = (vec![0f32; n * kvd], vec![0f32; n * kvd]);
        mats[k].mv(x, &mut kk, n);
        mats[v].mv(x, &mut vv, n);
        let mut iq = vec![0f32; n * (ni + 1) * di];
        mats[iqk].mv(x, &mut iq, n);
        let (wqn, wkn, wiq, wik) = (self.res(qn).to_vec(), self.res(kn).to_vec(), self.res(iqn).to_vec(), self.res(ikn).to_vec());
        let eps = self.m.rms_eps as f32;
        let one = self.norm_one();
        let inv = self.inv.clone();
        let St::Qsa { k: kc, v: vc, ik, gk } = &mut self.st[l] else { unreachable!() };
        let mut att = vec![0f32; n * nh * hd];
        for t in 0..n {
            let p = pos0 + t;
            for h in 0..nkv {
                let kh = &mut kk[t * kvd + h * hd..t * kvd + (h + 1) * hd];
                rms1p(kh, &wkn, eps, one);
                rope(kh, p, &inv);
            }
            kc[p * kvd..(p + 1) * kvd].copy_from_slice(&kk[t * kvd..(t + 1) * kvd]);
            vc[p * kvd..(p + 1) * kvd].copy_from_slice(&vv[t * kvd..(t + 1) * kvd]);
            let it = &iq[t * (ni + 1) * di..(t + 1) * (ni + 1) * di];
            ik[p * di..(p + 1) * di].copy_from_slice(&it[ni * di..]);
            // a group completes at its last token: its compressed key, from the mean of its raw keys
            if (p + 1) % rr == 0 {
                let g = p / rr;
                let mut m = vec![0f32; di];
                for s in g * rr..(g + 1) * rr {
                    for j in 0..di {
                        m[j] += ik[s * di + j];
                    }
                }
                m.iter_mut().for_each(|x| *x /= rr as f32);
                rms1p(&mut m, &wik, eps, one);
                rope(&mut m, g * rr, &inv);
                gk[g * di..(g + 1) * di].copy_from_slice(&m);
            }
            // selection: top budget/R complete groups by sum_h relu(q_h . k_g) / sqrt(di), plus the open group
            let complete = (p + 1) / rr;
            let nsel = (budget / rr).min(complete);
            let mut groups: Vec<usize> = if nsel == complete {
                (0..complete).collect()
            } else {
                let mut qi: Vec<f32> = it[..ni * di].to_vec();
                for h in 0..ni {
                    let s = &mut qi[h * di..(h + 1) * di];
                    rms1p(s, &wiq, eps, one);
                    rope(s, p, &inv);
                }
                let sc: Vec<f32> = (0..complete)
                    .into_par_iter()
                    .map(|g| {
                        let kg = &gk[g * di..(g + 1) * di];
                        (0..ni).map(|h| kernels::dot8_scalar(&qi[h * di..(h + 1) * di], kg).max(0.0)).sum::<f32>() / (di as f32).sqrt()
                    })
                    .collect();
                let mut idx: Vec<usize> = (0..complete).collect();
                idx.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
                idx.truncate(nsel);
                idx.sort();
                idx
            };
            let mut sel: Vec<usize> = groups.drain(..).flat_map(|g| g * rr..(g + 1) * rr).collect();
            sel.extend(complete * rr..=p);
            let qt = &mut qg[t * nh * 2 * hd..(t + 1) * nh * 2 * hd];
            let scale = 1.0 / (hd as f32).sqrt();
            let at = &mut att[t * nh * hd..(t + 1) * nh * hd];
            let kcr: &[f32] = kc;
            let vcr: &[f32] = vc;
            qt.par_chunks_mut(2 * hd).zip(at.par_chunks_mut(hd)).enumerate().for_each(|(h, (qh, oh))| {
                let (qv, gate) = qh.split_at_mut(hd);
                rms1p(qv, &wqn, eps, one);
                rope(qv, p, &inv);
                let kvh = h / (nh / nkv);
                let s: Vec<f32> = sel.iter().map(|&j| kernels::dot8_scalar(qv, &kcr[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd]) * scale).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = w.iter().sum();
                oh.iter_mut().for_each(|x| *x = 0.0);
                for (wi, &j) in w.iter().zip(&sel) {
                    let vr = &vcr[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    for d in 0..hd {
                        oh[d] += wi / z * vr[d];
                    }
                }
                for d in 0..hd {
                    oh[d] *= sigmoid(gate[d]);
                }
            });
        }
        if self.keel.is_some() && n > 0 {
            // the last token's rotated queries (gate halves dropped), for KEEL SCORE
            let qt = &qg[(n - 1) * nh * 2 * hd..n * nh * 2 * hd];
            self.last_q[l] = (0..nh).flat_map(|h| qt[h * 2 * hd..h * 2 * hd + hd].to_vec()).collect();
        }
        let mut y = vec![0f32; n * hid];
        mats[o].mv(&att, &mut y, n);
        y
    }

    fn ple(&mut self, l: usize, mats: &[Mat], hyper: &mut [f32], tok: &[u32]) -> Result<()> {
        let pi = self.lx[l].ple.as_ref().unwrap();
        let p = pi.p.clone();
        let (h, c, eps, n) = (self.m.hidden, self.q.hc, self.m.rms_eps as f32, tok.len());
        let one = self.norm_one();
        let (key, value, conv, ncv, nk, nq) = (pi.key, pi.value, pi.conv, pi.norm_conv, pi.norm_key, pi.norm_query);
        let si = self.q.ple.iter().position(|x| x.layer == l).unwrap();
        let ng = p.ngram;
        let hpn = p.heads_per_ngram;
        // n-gram ids and table rows, token by token (the context runs on across calls)
        let mut emb = vec![0f32; n * p.embed_dim];
        let mut ids: Vec<usize> = Vec::with_capacity(n * (ng - 1) * hpn);
        for t in 0..n {
            let st = &mut self.ple_st[si];
            let mut hist = st.ids.clone();
            hist.push(tok[t]);
            let len = hist.len();
            let mut sh = vec![tok[t] as i64];
            for s in 1..ng {
                let ok = hist[len - 1 - s..len - 1].iter().all(|&x| x != self.eos);
                sh.push(if ok { hist[len - 1 - s] as i64 } else { self.eos as i64 });
            }
            st.ids = hist[1..].to_vec();
            for o in 2..=ng {
                let mut mixed = sh[0].wrapping_mul(p.multipliers[0]);
                for j in 1..o {
                    mixed ^= sh[j].wrapping_mul(p.multipliers[j]);
                }
                for hh in 0..hpn {
                    let hi = (o - 2) * hpn + hh;
                    ids.push((mixed.rem_euclid(p.vocab_sizes[hi]) + p.offsets[hi]) as usize);
                }
            }
        }
        // the rows, token-major and head by head: the token's embedding is their concatenation
        self.table_rows(&p, &ids, &mut emb)?;
        let mut keyv = vec![0f32; n * c * h];
        mats[key].mv(&emb, &mut keyv, n);
        let mut val = vec![0f32; n * h];
        mats[value].mv(&emb, &mut val, n);
        let (wk, wq, wc, cw) = (self.res(nk).to_vec(), self.res(nq).to_vec(), self.res(ncv).to_vec(), self.res(conv).to_vec());
        let kk = p.conv_kernel;
        for t in 0..n {
            let mut qn = hyper[t * c * h..(t + 1) * c * h].to_vec();
            let kt = &mut keyv[t * c * h..(t + 1) * c * h];
            for g in 0..c {
                rms1p(&mut kt[g * h..(g + 1) * h], &wk[g * h..(g + 1) * h], eps, one);
                rms1p(&mut qn[g * h..(g + 1) * h], &wq[g * h..(g + 1) * h], eps, one);
            }
            let mut gv = vec![0f32; c * h];
            for g in 0..c {
                let d: f32 = kt[g * h..(g + 1) * h].iter().zip(&qn[g * h..(g + 1) * h]).map(|(a, b)| a * b).sum::<f32>() / (h as f32).sqrt();
                let gate = d.abs().max(1e-6).sqrt() * d.signum();
                let sg = sigmoid(gate);
                for i in 0..h {
                    gv[g * h + i] = sg * val[t * h + i];
                }
            }
            let mut gvn = gv.clone();
            for g in 0..c {
                rms1p(&mut gvn[g * h..(g + 1) * h], &wc[g * h..(g + 1) * h], eps, one);
            }
            let st = &mut self.ple_st[si];
            st.hist.push(gvn);
            let keep = (kk - 1) * ng + 1;
            if st.hist.len() > keep {
                st.hist.remove(0);
            }
            let hl = st.hist.len();
            let ht = &mut hyper[t * c * h..(t + 1) * c * h];
            for ch in 0..c * h {
                let mut acc = 0f32;
                for j in 0..kk {
                    let back = (kk - 1 - j) * ng;
                    if hl > back {
                        acc += cw[ch * kk + j] * st.hist[hl - 1 - back][ch];
                    }
                }
                ht[ch] += gv[ch] + silu(acc);
            }
        }
        Ok(())
    }

    /// Layer `l`'s experts for one token's router input `x`, best first (the order `moe` picks its top_k in).
    fn rank_experts(&self, mats: &[Mat], l: usize, x: &[f32]) -> Vec<usize> {
        let ne = self.m.moe.as_ref().map_or(0, |mo| mo.experts);
        let mut lg = vec![0f32; ne];
        mats[self.lx[l].router].mv(x, &mut lg, 1);
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        idx
    }

    fn moe(&mut self, l: usize, mats: &[Mat], x: &[f32], n: usize) -> Result<Vec<f32>> {
        let (h, mo) = (self.m.hidden, self.m.moe.clone().unwrap());
        let ix = &self.lx[l];
        let (router, sg, su, sdm, ss) = (ix.router, ix.sh_gate, ix.sh_up, ix.sh_down, ix.sh_scale);
        let mut lg = vec![0f32; n * mo.experts];
        mats[router].mv(x, &mut lg, n);
        let mut routes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
        for t in 0..n {
            let r = &lg[t * mo.experts..(t + 1) * mo.experts];
            let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = r.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            let mut idx: Vec<usize> = (0..mo.experts).collect();
            idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            idx.truncate(mo.top_k);
            let sum: f32 = idx.iter().map(|&e| p[e] / z).sum();
            routes.push(idx.iter().map(|&e| (e, if mo.norm_topk { p[e] / z / sum } else { p[e] / z })).collect());
        }
        if let Some(p) = self.probe.as_mut() {
            // the newest token's experts, exactly as picked here
            p.truth = routes.last().map(|r| r.iter().map(|x| x.0).collect());
        }
        let mut uniq: Vec<usize> = routes.iter().flatten().map(|x| x.0).collect();
        uniq.sort();
        uniq.dedup();
        // misses are read in the background (file order) while the experts already in RAM / VRAM and the shared expert
        // are computed; every expert's output is then added in the same order as before (identical sums)
        let (now, rd) = self.experts.start_many(l, &uniq);
        let (mut rd, mut early) = (Some(rd), None);
        if self.opt.no_expert_overlap {
            early = Some(self.experts.finish_many(l, rd.take().unwrap(), &mut self.timing)?);
        }
        let rows_of = |e: usize| -> Vec<(usize, f32)> { routes.iter().enumerate().filter_map(|(t, r)| r.iter().find(|x| x.0 == e).map(|x| (t, x.1))).collect() };
        let gather = |rows: &[(usize, f32)]| -> Vec<f32> {
            let mut xs = vec![0f32; rows.len() * h];
            for (i, (t, _)) in rows.iter().enumerate() {
                xs[i * h..(i + 1) * h].copy_from_slice(&x[t * h..(t + 1) * h]);
            }
            xs
        };
        let mut ds: Vec<Option<Vec<f32>>> = vec![None; uniq.len()];
        for (i, &e) in uniq.iter().enumerate() {
            let Some(held) = &now[i] else { continue };
            let rows = rows_of(e);
            let xs = gather(&rows);
            let mut d = vec![0f32; rows.len() * h];
            match held {
                Some(b) => qwen_expert(self.m.codec, b, &xs, rows.len(), h, mo.inter, &mut d)?,
                // held by the device tier (VRAM): computed there
                None => {
                    let key = self.experts.key(l, e);
                    self.experts.dev.as_mut().context("expert on a device tier that is not attached")?.run(key, &xs, rows.len(), &mut d)?;
                }
            }
            ds[i] = Some(d);
        }
        let si = mats[sg].rows();
        let (mut g, mut u) = (vec![0f32; n * si], vec![0f32; n * si]);
        mats[sg].mv(x, &mut g, n);
        mats[su].mv(x, &mut u, n);
        for i in 0..n * si {
            g[i] = silu(g[i]) * u[i];
        }
        let mut sd = vec![0f32; n * h];
        mats[sdm].mv(&g, &mut sd, n);
        let mut sc = vec![0f32; n];
        mats[ss].mv(x, &mut sc, n);
        let mut fresh = match (early, rd) {
            (Some(f), _) => f,
            (None, Some(rd)) => self.experts.finish_many(l, rd, &mut self.timing)?,
            (None, None) => unreachable!(),
        };
        let mut out = vec![0f32; n * h];
        for (i, &e) in uniq.iter().enumerate() {
            let rows = rows_of(e);
            let d = match ds[i].take() {
                Some(d) => d,
                None => {
                    let b = fresh.remove(&self.experts.key(l, e)).context("expert read missing")?;
                    let xs = gather(&rows);
                    let mut d = vec![0f32; rows.len() * h];
                    qwen_expert(self.m.codec, &b, &xs, rows.len(), h, mo.inter, &mut d)?;
                    d
                }
            };
            for (i, (t, w)) in rows.iter().enumerate() {
                for j in 0..h {
                    out[t * h + j] += w * d[i * h + j];
                }
            }
        }
        for t in 0..n {
            let s = sigmoid(sc[t]);
            for j in 0..h {
                out[t * h + j] += s * sd[t * h + j];
            }
        }
        Ok(out)
    }

    pub fn forward(&mut self, tok: &[u32], logits: u8) -> Result<()> {
        let n = tok.len();
        ensure!(n > 0, "nothing to run");
        let (h, c, nl) = (self.m.hidden, self.q.hc, self.m.layers);
        ensure!(self.pos + n <= self.opt.ctx, "context full ({} + {n} > {})", self.pos, self.opt.ctx);
        self.keel_age(n);
        self.timing = Timing::default();
        let pos0 = self.pos;
        if let Some(p) = self.probe.as_mut() {
            p.early = None;
            p.late = None;
        }
        let mut hyper = vec![0f32; n * c * h];
        let mut e = vec![0f32; h];
        for (t, &x) in tok.iter().enumerate() {
            self.embed.row(&self.vault, x as usize, &mut e)?;
            for g in 0..c {
                hyper[(t * c + g) * h..(t * c + g + 1) * h].copy_from_slice(&e);
            }
        }
        for l in 0..nl {
            ensure!(!self.abort.load(std::sync::atomic::Ordering::SeqCst), "aborted");
            let t0 = Instant::now();
            let up: Vec<usize> = (l + 1..nl).filter(|&s| !self.store.is_pinned(s)).take(self.opt.io_ahead.max(1)).collect();
            let (blob, bytes, rms) = self.store.get(l, &up)?;
            self.timing.wait_ms += t0.elapsed().as_secs_f64() * 1e3;
            self.timing.read_ms += rms;
            self.timing.bytes_read += bytes;
            let t1 = Instant::now();
            let subs = stream::sub_blobs(&blob)?;
            let mats: Vec<Mat> = subs.iter().map(|b| kernels::mat_of(self.m.codec, b)).collect::<Result<_>>()?;
            if self.lx[l].ple.is_some() {
                self.ple(l, &mats, &mut hyper, tok)?;
            }
            let ta = Instant::now();
            let (x, inj) = self.gated_residual(&mats, &self.lx[l].attn_hc, &hyper, n, true);
            let y = if self.q.layer_kinds[l] == 0 { self.deltanet(l, &mats, &x, n) } else { self.attention(l, &mats, &x, n, pos0) };
            self.timing.attn_ms += ta.elapsed().as_secs_f64() * 1e3;
            for t in 0..n {
                for g in 0..c {
                    let s = inj[t * c + g];
                    for i in 0..h {
                        hyper[(t * c + g) * h + i] += s * y[t * h + i];
                    }
                }
            }
            // measurement only: guesses of this layer's experts from what the previous layer had (decode tokens)
            if n == 1 && self.probe.is_some() {
                let p = self.probe.as_ref().unwrap();
                let from = |st: &Option<Vec<f32>>| st.as_ref().map(|hs| self.rank_experts(&mats, l, &self.gated_residual(&mats, &self.lx[l].mlp_hc, hs, 1, false).0));
                let guess = [from(&p.early), from(&p.late), p.prev[l].clone()];
                let p = self.probe.as_mut().unwrap();
                // layer 0 has no previous layer: no guess counted for it
                p.guess = if l == 0 { [None, None, None, None] } else { [guess[0].clone(), guess[1].clone(), guess[2].clone(), None] };
                p.truth = None;
                p.early = Some(hyper.clone());
            }
            let (x, inj) = self.gated_residual(&mats, &self.lx[l].mlp_hc, &hyper, n, true);
            if n == 1 && l > 0 && self.probe.is_some() {
                let own = self.rank_experts(&mats, l, &x);
                self.probe.as_mut().unwrap().guess[3] = Some(own);
            }
            let y = self.moe(l, &mats, &x, n)?;
            for t in 0..n {
                for g in 0..c {
                    let s = inj[t * c + g];
                    for i in 0..h {
                        hyper[(t * c + g) * h + i] += s * y[t * h + i];
                    }
                }
            }
            if let Some(p) = self.probe.as_mut() {
                if n == 1 {
                    p.score();
                    p.late = Some(hyper.clone());
                }
                p.prev[l] = p.truth.take();
            }
            self.timing.comp_ms += t1.elapsed().as_secs_f64() * 1e3;
        }
        self.pos += n;
        self.toks.extend_from_slice(tok);
        if logits > 0 {
            let t0 = Instant::now();
            let nlg = if logits == 2 { n } else { 1 };
            let ms = stream::sub_blobs(&self.mixer)?;
            let mm: Vec<Mat> = ms.iter().map(|b| kernels::mat_of(self.m.codec, b)).collect::<Result<_>>()?;
            let hc = Hc { down: 0, up: 1, inject: usize::MAX, norm: self.mixer_norm };
            let (xn, _) = self.gated_residual(&mm, &hc, &hyper[(n - nlg) * c * h..], nlg, false);
            let v = self.m.vocab;
            if logits == 2 {
                self.all_logits.resize(n * v, 0.0);
            }
            if let Some(hd) = self.head.as_mut() {
                if logits == 2 {
                    hd.logits(&xn, n, &mut self.all_logits)?;
                } else {
                    hd.logits(&xn, 1, &mut self.logits)?;
                }
            } else {
                let (blob, bytes, rms) = self.store.get(self.m.lm_head_stream, &[])?;
                self.timing.read_ms += rms;
                self.timing.bytes_read += bytes;
                let subs = stream::sub_blobs(&blob)?;
                let head = kernels::mat_of(self.m.codec, subs[0])?;
                if logits == 2 {
                    head.mv(&xn, &mut self.all_logits, n);
                } else {
                    head.mv(&xn, &mut self.logits, 1);
                }
            }
            if logits == 2 {
                self.logits.copy_from_slice(&self.all_logits[(n - 1) * v..]);
            }
            self.timing.lm_ms = t0.elapsed().as_secs_f64() * 1e3;
            self.timing.comp_ms += self.timing.lm_ms;
        }
        // a state to come back to: after a prompt (several tokens, or a part of one: no logits), the newest SNAPS of them
        if n > 1 || logits == 0 {
            self.snaps.retain(|s| s.pos < self.pos);
            self.snaps.push(self.snapshot());
            if self.snaps.len() > SNAPS {
                self.snaps.remove(0);
            }
        }
        Ok(())
    }

    /// Move back to position `p`: attention caches are positional; DeltaNet and PLE states come from the newest
    /// snapshot at or before `p` (or the start), then the tokens between it and `p` run again.
    pub fn set_pos(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "setpos {p} beyond position {}", self.pos);
        if p == self.pos {
            return Ok(());
        }
        let toks = self.toks[..p].to_vec();
        self.snaps.retain(|s| s.pos <= p);
        let from_pos = self.snaps.last().map_or(0, |s| s.pos);
        if let Some(k) = self.keel.as_mut() {
            // rows from the snapshot on are recomputed exact: let them be coded again when they age
            k.truncate(from_pos);
        }
        let from = match self.snaps.last().cloned() {
            Some(s) => {
                for (st, sv) in self.st.iter_mut().zip(&s.lin) {
                    if let (St::Lin { conv, s: rs }, Some((c, v))) = (st, sv) {
                        *conv = c.clone();
                        *rs = v.clone();
                    }
                }
                self.ple_st = s.ple.clone();
                self.pos = s.pos;
                self.toks.truncate(s.pos);
                s.pos
            }
            None => {
                self.fresh_state();
                0
            }
        };
        let bs = self.opt.batch.max(1);
        for ch in toks[from..].chunks(bs) {
            self.forward(ch, 0)?;
        }
        Ok(())
    }
}

impl crate::backend::Backend for Qwen4Engine {
    fn forward(&mut self, tok: &[u32], logits: u8, _dump: bool) -> Result<()> {
        Qwen4Engine::forward(self, tok, logits)
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn all_logits(&self) -> &[f32] {
        &self.all_logits
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn set_pos(&mut self, p: usize) -> Result<()> {
        Qwen4Engine::set_pos(self, p)
    }
    fn reset(&mut self) {
        self.snaps.clear();
        self.fresh_state();
        if let Some(k) = self.keel.as_mut() {
            k.reset();
        }
    }
    fn keel(&mut self, cmd: &[&str]) -> Option<String> {
        if cmd.first() == Some(&"AGE") {
            // code every row that is out of the hot window now (as the next forward would)
            let Some(k) = self.keel.as_ref() else { return Some("ERR keel off".into()) };
            let before = k.rows_coded;
            let t0 = std::time::Instant::now();
            self.keel_age(0);
            let k = self.keel.as_ref().unwrap();
            return Some(format!("OK age {} rows in {:.2} s | {}", k.rows_coded - before, t0.elapsed().as_secs_f64(), k.stats()));
        }
        if cmd.first() == Some(&"SCORE") {
            // per QSA layer: sd of the attention-logit error over every head and coded row since KEEL MARK (all rows,
            // whether the sparse selection would pick them or not), for the last token's query; and relative to sd(score)
            let Some(kl) = self.keel.as_ref() else { return Some("ERR keel off".into()) };
            let (nh, nkv, hd) = (self.m.heads, self.m.kv_heads, self.m.head_dim);
            let scale = 1.0 / (hd as f32).sqrt();
            let mut parts = Vec::new();
            for (l, st) in self.st.iter().enumerate() {
                if let St::Qsa { k, v, .. } = st {
                    if self.last_q[l].len() != nh * hd {
                        continue;
                    }
                    let rows = Q4RowsRef { k, v, kvd: nkv * hd };
                    let (se, ss, n) = kl.score_error(l, &self.last_q[l], nh, nkv, hd, scale, &rows);
                    if n > 0 {
                        parts.push(format!("{l}:{:.5}:{:.5}", (se / n as f64).sqrt(), (se / ss.max(1e-30)).sqrt()));
                    }
                }
            }
            return Some(format!("OK score {}", parts.join(" ")));
        }
        if cmd.first() == Some(&"CENSUS") {
            // offset census of the exact keys of every full-attention (QSA) layer over [4, pos): KEEL must be off
            let Some(path) = cmd.get(1) else { return Some("ERR keel CENSUS path".into()) };
            if self.keel.as_ref().map_or(false, |k| k.rows_coded > 0) {
                return Some("ERR keel CENSUS needs exact rows: KEEL OFF and RESET first".into());
            }
            let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
            let rope = Q4Rope { inv: &self.inv };
            let mut rows: Vec<(usize, Q4Rows)> = Vec::new();
            for (l, st) in self.st.iter_mut().enumerate() {
                if let St::Qsa { k, v, .. } = st {
                    rows.push((l, Q4Rows { k, v, kvd: nkv * hd }));
                }
            }
            let layers: Vec<(usize, &dyn crate::keel::Rows)> = rows.iter().map(|(l, r)| (*l, r as &dyn crate::keel::Rows)).collect();
            return Some(crate::keel::census_csv(path, cmd.get(2).copied().unwrap_or("model"), 4, self.pos, nkv, hd, self.inv.len(), layers, &rope));
        }
        let (layers, pos, kvd) = (self.m.layers, self.pos, self.m.kv_heads * self.m.head_dim);
        let st = &mut self.st;
        Some(crate::keel::command(&mut self.keel, layers, pos, cmd, &mut |rows| {
            for (l, p, k, v) in rows {
                if let St::Qsa { k: kc, v: vc, .. } = &mut st[l] {
                    kc[p * kvd..(p + 1) * kvd].copy_from_slice(&k);
                    vc[p * kvd..(p + 1) * kvd].copy_from_slice(&v);
                }
            }
        }))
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
        Some((self.experts.hits, self.experts.misses, self.experts.capacity()))
    }
    fn kv_tag(&self) -> Option<String> {
        // where the experts and the output layer ran changes the last bits of the state
        Some(format!("qwen4-f32{}{}", if self.experts.dev.is_some() { "-devexperts" } else { "" }, if self.head.is_some() { "-devhead" } else { "" }))
    }
    fn expert_tiers(&self) -> Option<(u64, u64, u64, usize, usize)> {
        Some(Qwen4Engine::expert_tiers(self))
    }
    fn expert_cache(&self) -> Option<(u64, usize)> {
        Some((self.experts.bytes().0, self.experts.capacity()))
    }
    fn expert_use(&self) -> Option<crate::hot::Counts> {
        Some(crate::hot::Counts { uses: self.experts.uses.clone(), reads: self.experts.reads.clone() })
    }
    fn hot_stats(&self) -> Option<(usize, u64, u64)> {
        self.experts.hot_stats()
    }
    fn route_probe(&self) -> Option<String> {
        self.probe.as_ref().map(|p| p.report())
    }
    fn prefix_split(&self) -> bool {
        true
    }
    fn save_kv(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        Qwen4Engine::save_kv(self, path, tokens)
    }
    fn load_kv(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        Qwen4Engine::load_kv(self, path, tokens)
    }
}

const Q4KV: &[u8; 4] = b"Q4KV";

fn put_f32(w: &mut dyn std::io::Write, x: &[f32]) -> Result<()> {
    w.write_all(&(x.len() as u64).to_le_bytes())?;
    w.write_all(crate::model::as_bytes(x))?;
    Ok(())
}

fn get_f32(r: &mut dyn std::io::Read, x: &mut Vec<f32>) -> Result<()> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    let n = u64::from_le_bytes(b) as usize;
    ensure!(n <= 1 << 34, "prompt cache: bad length");
    x.resize(n, 0.0);
    r.read_exact(crate::model::as_bytes_mut(&mut x[..]))?;
    Ok(())
}

impl Qwen4Engine {
    /// Saved prompt cache: the attention layers' K / V / indexer keys of positions [0, n) and the DeltaNet + PLE state
    /// at n - which exists only as the snapshot a forward ending at n left (the session runs the prefix that way).
    pub fn save_kv(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        use std::io::Write;
        let n = tokens.len();
        ensure!(n <= self.pos && self.toks[..n] == *tokens, "save_kv: the engine does not hold these {n} tokens");
        let snap = if n == self.pos { self.snapshot() } else { self.snaps.iter().find(|s| s.pos == n).cloned().with_context(|| format!("no state saved at position {n}"))? };
        let tmp = path.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
        w.write_all(Q4KV)?;
        for v in [n as u32, self.m.layers as u32, (self.m.kv_heads * self.m.head_dim) as u32, self.q.idx_dim as u32] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(crate::model::as_bytes(tokens))?;
        let (kvd, di, rr) = (self.m.kv_heads * self.m.head_dim, self.q.idx_dim, self.q.idx_ratio);
        for (l, st) in self.st.iter().enumerate() {
            match st {
                St::Qsa { k, v, ik, gk } => {
                    put_f32(&mut w, &k[..n * kvd])?;
                    put_f32(&mut w, &v[..n * kvd])?;
                    put_f32(&mut w, &ik[..n * di])?;
                    put_f32(&mut w, &gk[..n / rr * di])?;
                }
                St::Lin { .. } => {
                    let (c, s) = snap.lin[l].as_ref().context("snapshot layout")?;
                    for h in c {
                        put_f32(&mut w, h)?;
                    }
                    put_f32(&mut w, s)?;
                }
            }
        }
        for p in &snap.ple {
            w.write_all(&(p.ids.len() as u32).to_le_bytes())?;
            w.write_all(crate::model::as_bytes(&p.ids))?;
            w.write_all(&(p.hist.len() as u32).to_le_bytes())?;
            for h in &p.hist {
                put_f32(&mut w, h)?;
            }
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_kv(&mut self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        use std::io::Read;
        let n = tokens.len();
        ensure!(n < self.opt.ctx, "cached prompt of {n} tokens does not fit the context {}", self.opt.ctx);
        let mut r = std::io::BufReader::with_capacity(8 << 20, std::fs::File::open(path)?);
        let mut hd = [0u8; 20];
        r.read_exact(&mut hd)?;
        let u = |i: usize| u32::from_le_bytes(hd[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (kvd, di, rr) = (self.m.kv_heads * self.m.head_dim, self.q.idx_dim, self.q.idx_ratio);
        ensure!(&hd[..4] == Q4KV && u(0) == n && u(1) == self.m.layers && u(2) == kvd && u(3) == di, "prompt cache {} does not match this model", path.display());
        let mut tb = vec![0u32; n];
        r.read_exact(crate::model::as_bytes_mut(&mut tb))?;
        ensure!(tb == tokens, "prompt cache {} holds other tokens", path.display());
        self.fresh_state();
        self.snaps.clear();
        let mut buf = vec![];
        for st in self.st.iter_mut() {
            match st {
                St::Qsa { k, v, ik, gk } => {
                    for (dst, len) in [(&mut *k, n * kvd), (&mut *v, n * kvd), (&mut *ik, n * di), (&mut *gk, n / rr * di)] {
                        get_f32(&mut r, &mut buf)?;
                        ensure!(buf.len() == len, "prompt cache: size mismatch");
                        dst[..len].copy_from_slice(&buf);
                    }
                }
                St::Lin { conv, s } => {
                    for h in conv.iter_mut() {
                        get_f32(&mut r, &mut buf)?;
                        ensure!(buf.len() == h.len(), "prompt cache: size mismatch");
                        h.copy_from_slice(&buf);
                    }
                    get_f32(&mut r, &mut buf)?;
                    ensure!(buf.len() == s.len(), "prompt cache: size mismatch");
                    s.copy_from_slice(&buf);
                }
            }
        }
        for p in self.ple_st.iter_mut() {
            let mut b4 = [0u8; 4];
            r.read_exact(&mut b4)?;
            p.ids = vec![0u32; u32::from_le_bytes(b4) as usize];
            r.read_exact(crate::model::as_bytes_mut(&mut p.ids))?;
            r.read_exact(&mut b4)?;
            p.hist = (0..u32::from_le_bytes(b4)).map(|_| get_f32(&mut r, &mut buf).map(|_| buf.clone())).collect::<Result<_>>()?;
        }
        self.pos = n;
        self.toks = tokens.to_vec();
        self.snaps.push(self.snapshot());
        Ok(())
    }
}

/// KEEL row access to one QSA layer's K/V (ctx x nkv*hd, slot = position).
struct Q4Rows<'a> {
    k: &'a mut Vec<f32>,
    v: &'a mut Vec<f32>,
    kvd: usize,
}

impl crate::keel::Rows for Q4Rows<'_> {
    fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]) {
        k.copy_from_slice(&self.k[p * self.kvd..(p + 1) * self.kvd]);
        v.copy_from_slice(&self.v[p * self.kvd..(p + 1) * self.kvd]);
    }
    fn set(&mut self, p: usize, k: &[f32], v: &[f32]) {
        self.k[p * self.kvd..(p + 1) * self.kvd].copy_from_slice(k);
        self.v[p * self.kvd..(p + 1) * self.kvd].copy_from_slice(v);
    }
}

/// read-only KEEL view of one QSA layer's rows (KEEL SCORE)
struct Q4RowsRef<'a> {
    k: &'a [f32],
    v: &'a [f32],
    kvd: usize,
}

impl crate::keel::Rows for Q4RowsRef<'_> {
    fn get(&self, p: usize, k: &mut [f32], v: &mut [f32]) {
        k.copy_from_slice(&self.k[p * self.kvd..(p + 1) * self.kvd]);
        v.copy_from_slice(&self.v[p * self.kvd..(p + 1) * self.kvd]);
    }
    fn set(&mut self, _p: usize, _k: &[f32], _v: &[f32]) {
        unreachable!("read-only rows")
    }
}

/// KEEL view of the partial RoPE (`rope` above rotates the first 2 * inv.len() dims).
struct Q4Rope<'a> {
    inv: &'a [f32],
}

impl crate::keel::Rope for Q4Rope<'_> {
    fn half(&self) -> usize {
        self.inv.len()
    }
    fn apply(&self, p: usize, x: &mut [f32], inverse: bool) {
        if !inverse {
            rope(x, p, self.inv);
            return;
        }
        let half = self.inv.len();
        for i in 0..half {
            let f = p as f32 * self.inv[i];
            let (s, c) = f.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c + b * s;
            x[i + half] = b * c - a * s;
        }
    }
}
