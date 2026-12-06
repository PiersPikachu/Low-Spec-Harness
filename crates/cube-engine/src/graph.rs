//! The graph engine: runs a model described by an architecture file (`cube_vault::arch`) on the CPU, streaming its
//! weights from the vault like the other engines. Each layer is the file's op list compiled once: tensor names
//! resolved to sub-blobs of the layer stream (matrices) or `RESI` ranges (vectors), expressions to numbers.

use crate::kernels::{self, Mat};
use crate::model::{Embed, Options, Timing};
use crate::store::StreamStore;
use anyhow::{bail, ensure, Context, Result};
use cube_vault::arch::{truthy, Arch, Env};
use cube_vault::meta::ModelMeta;
use cube_vault::{stream, Vault};
use rayon::prelude::*;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Act {
    Silu,
    Gelu,
    GeluTanh,
    Relu,
    Sigmoid,
    Identity,
}

type Res = (usize, usize);

#[derive(Debug)]
enum Op {
    Norm { x: usize, out: usize, w: Option<Res>, b: Option<Res>, eps: f32, layer: bool, plus1: bool, group: usize },
    Linear { x: usize, out: usize, w: usize, b: Option<Res> },
    /// `groups` blocks per token, each [part 0 | part 1 | ...]: part i of every block goes to `outs[i]` (groups 1 = a
    /// plain split; GPT-NeoX's fused qkv is per head: groups = heads)
    Split { x: usize, outs: Vec<(usize, usize)>, groups: usize },
    /// `mscale`: YaRN's attention factor, applied to cos and sin
    Rope { x: usize, hd: usize, inv: Arc<Vec<f32>>, interleaved: bool, mscale: f32 },
    /// mixture of experts: router (+ bias) -> softmax / sigmoid -> top-k (renormalized or not); experts are
    /// act(gate x) * (up x) -> down, read through the expert cache
    Moe { x: usize, out: usize, router: usize, router_b: Option<Res>, ne: usize, k: usize, softmax: bool, norm: bool, f: Act, scale: f32 },
    Attn { q: usize, k: usize, v: usize, out: usize, nh: usize, nkv: usize, hd: usize, scale: f32, softcap: f32, window: usize, slot: usize },
    Act { x: usize, out: usize, f: Act },
    Mul { a: usize, b: usize, out: usize },
    Add { a: usize, b: usize, out: usize },
    Scale { x: usize, by: f32, out: usize },
    Copy { x: usize, out: usize },
}

pub struct GraphEngine {
    pub abort: Arc<std::sync::atomic::AtomicBool>,
    pub vault: Vault,
    pub m: ModelMeta,
    pub opt: Options,
    pub arch: Arch,
    store: StreamStore,
    experts: Option<crate::store::ExpertCache>,
    embed: Embed,
    embed_scale: f32,
    head_scale: f32,
    head_softcap: f32,
    /// the output layer's bias (phi-2), in RESI
    head_bias: Option<Res>,
    layers: Vec<Vec<Op>>,
    fin: Vec<Op>,
    /// buffer names (index = buffer id); 0 is `h`
    names: Vec<String>,
    /// per attention op: K and V (ctx x kv_heads*head_dim)
    kv: Vec<KvSlot>,
    pub pos: usize,
    pub logits: Vec<f32>,
    pub all_logits: Vec<f32>,
    pub timing: Timing,
}

fn act_of(s: &str) -> Result<Act> {
    Ok(match s {
        "silu" | "swish" => Act::Silu,
        "gelu" => Act::Gelu,
        "gelu_tanh" | "gelu_pytorch_tanh" | "gelu_new" => Act::GeluTanh,
        "relu" => Act::Relu,
        "sigmoid" => Act::Sigmoid,
        "identity" | "linear" => Act::Identity,
        _ => bail!("activation {s} is not a known block"),
    })
}

fn apply(f: Act, x: f32) -> f32 {
    match f {
        Act::Silu => x / (1.0 + (-x).exp()),
        // exact erf GELU, as torch's default
        Act::Gelu => 0.5 * x * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2) as f32),
        Act::GeluTanh => 0.5 * x * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()),
        Act::Relu => x.max(0.0),
        Act::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Act::Identity => x,
    }
}

/// erf, |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev)
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x >= 0.0 {
        1.0 - r
    } else {
        r - 1.0
    }
}

/// inverse frequencies of a rope op: theta^(-2i/rot), then the config's scaling (linear, llama3)
fn rope_inv(env: &Env, op: &Map<String, Value>, rot: usize) -> Result<Vec<f32>> {
    let theta = env.num(op, "theta", None)?;
    let mut inv: Vec<f64> = (0..rot / 2).map(|i| 1.0 / theta.powf((2 * i) as f64 / rot as f64)).collect();
    let kind = env.word(op, "scaling", "default")?;
    match kind.as_str() {
        "none" | "default" | "" => {}
        "linear" => {
            let f = env.num(op, "factor", None)?;
            inv.iter_mut().for_each(|x| *x /= f);
        }
        "llama3" => {
            let (f, lo, hi, orig) = (env.num(op, "factor", None)?, env.num(op, "low_freq_factor", None)?, env.num(op, "high_freq_factor", None)?, env.num(op, "original_max_position_embeddings", None)?);
            let (low_wl, high_wl) = (orig / lo, orig / hi);
            for x in inv.iter_mut() {
                let wl = 2.0 * std::f64::consts::PI / *x;
                if wl > low_wl {
                    *x /= f;
                } else if wl >= high_wl {
                    let s = (orig / wl - lo) / (hi - lo);
                    *x = (1.0 - s) * *x / f + s * *x;
                }
            }
        }
        "yarn" => {
            // transformers' _compute_yarn_parameters (float32 frequencies, a linear ramp between the corrections)
            let f = env.num(op, "factor", None)?;
            let orig = env.num(op, "original_max_position_embeddings", None)?;
            let bf = env.num(op, "beta_fast", Some(32.0))?;
            let bs = env.num(op, "beta_slow", Some(1.0))?;
            let truncate = env.bool(op, "truncate", true)?;
            let d = rot as f64;
            let corr = |r: f64| d * (orig / (r * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
            let (mut lo, mut hi) = (corr(bf), corr(bs));
            if truncate {
                lo = lo.floor();
                hi = hi.ceil();
            }
            let (lo, mut hi) = (lo.max(0.0), hi.min(d - 1.0));
            if lo == hi {
                hi += 0.001;
            }
            for (i, x) in inv.iter_mut().enumerate() {
                let pos = (theta as f32).powf((2 * i) as f32 / rot as f32) as f64;
                let (extra, inter) = (1.0 / pos, 1.0 / (f * pos));
                let ramp = (((i as f64) - lo) / (hi - lo)).clamp(0.0, 1.0);
                let ef = 1.0 - ramp;
                *x = inter * (1.0 - ef) + extra * ef;
            }
        }
        k => bail!("rope scaling {k} is not a known block"),
    }
    // transformers keeps inv_freq in float32
    Ok(inv.into_iter().map(|x| x as f32).collect())
}

/// YaRN's attention factor (cos and sin are multiplied by it); 1 for the other scalings
fn rope_mscale(env: &Env, op: &Map<String, Value>) -> Result<f32> {
    if env.word(op, "scaling", "default")? != "yarn" {
        return Ok(1.0);
    }
    let af = env.field(op, "attention_factor", Some(Value::Null))?;
    if let Some(a) = cube_vault::arch::num_of(&af) {
        return Ok(a as f32);
    }
    let f = env.num(op, "factor", None)?;
    let g = |s: f64, m: f64| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
    let (ms, msa) = (env.field(op, "mscale", Some(Value::Null))?, env.field(op, "mscale_all_dim", Some(Value::Null))?);
    Ok(match (cube_vault::arch::num_of(&ms).filter(|x| *x != 0.0), cube_vault::arch::num_of(&msa).filter(|x| *x != 0.0)) {
        (Some(m), Some(a)) => (g(f, m) / g(f, a)) as f32,
        _ => g(f, 1.0) as f32,
    })
}

/// One attention op's K/V: `cap` positions, position p at p % cap. A sliding layer keeps window + `Options::kv_margin`
/// (a ring: far less memory over long contexts, rolling back up to the margin); every other layer the whole context.
pub struct KvSlot {
    k: Vec<f32>,
    v: Vec<f32>,
    cap: usize,
}

impl GraphEngine {
    pub fn open(vault: Vault, opt: Options) -> Result<GraphEngine> {
        let m = vault.meta().clone();
        let g = m.graph.clone().context("not an architecture-file vault")?;
        let arch = Arch::parse(&g.arch)?;
        let config: Value = vault.file("config.json").and_then(|b| serde_json::from_slice(&b).ok()).context("the vault holds no config.json")?;
        let env = arch.env(&config)?;
        let mut sub: HashMap<String, (usize, usize)> = HashMap::new();
        let mut res: HashMap<String, Res> = HashMap::new();
        for t in &m.tensors {
            match (t.stream, t.sub, t.resident) {
                (Some(s), Some(k), _) => {
                    sub.insert(t.name.clone(), (s, k));
                }
                (_, _, Some(r)) => {
                    res.insert(t.name.clone(), r);
                }
                _ => {}
            }
        }
        let mut names: Vec<String> = vec!["h".into()];
        let mut kv = vec![];
        let lp = arch.tensor("layer").context("tensors.layer")?;
        let mut layers = vec![];
        for l in 0..m.layers {
            let le = env.with_layer(l);
            let pre = lp.replace("{l}", &l.to_string());
            layers.push(compile(&arch.ops("layer"), &le, &pre, Some(l), &sub, &res, &mut names, &mut kv, opt.ctx, opt.kv_margin)?);
        }
        let fin = compile(&arch.ops("final"), &env, "", None, &sub, &res, &mut names, &mut kv, opt.ctx, opt.kv_margin)?;
        let ev = |k: &str, d: f64| -> Result<f32> {
            Ok(match arch.json.get(k) {
                Some(Value::String(s)) => env.num_of(s)? as f32,
                Some(v) => cube_vault::arch::num_of(v).context(k.to_string())? as f32,
                None => d as f32,
            })
        };
        let (embed_scale, head_scale, head_softcap) = (ev("embed_scale", 1.0)?, ev("head_scale", 1.0)?, ev("head_softcap", 0.0)?);
        let head_bias = match arch.tensor("head_bias") {
            Some(n) => Some(*res.get(&n).with_context(|| format!("output bias {n} is not in the vault"))?),
            None => None,
        };
        let io = crate::store::Io::for_vault(&vault, &opt, opt.io_mode != crate::model::IoMode::Buffered)?;
        let io2 = io.clone();
        let mut store = StreamStore::new(&vault, &m, opt.resident_mb * 1e6, 0.0, io)?;
        store.choose_streaming(&m, opt.io_mode);
        let embed = Embed::open(&vault, &m)?;
        // RAM: pinned layer streams first (StreamStore), the rest to the expert cache
        let experts = m.moe.as_ref().map(|mo| {
            let budget = if opt.expert_cache_mb > 0.0 { opt.expert_cache_mb * 1e6 } else { (opt.resident_mb * 1e6 - store.pinned_bytes() as f64).max(0.0) };
            crate::store::ExpertCache::new(&vault, mo, m.layers, budget, io2.buffered_only()).with_read_threads(opt.expert_read_threads).with_hot(opt.hot_dir.as_deref(), &vault, &m)
        });
        let experts = experts.transpose()?;
        Ok(GraphEngine {
            experts,
            abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            logits: vec![0.0; m.vocab],
            all_logits: vec![],
            vault,
            opt,
            arch,
            store,
            embed,
            embed_scale,
            head_scale,
            head_softcap,
            head_bias,
            layers,
            fin,
            names,
            kv,
            pos: 0,
            timing: Timing::default(),
            m,
        })
    }

    fn res(&self, r: Res) -> &[f32] {
        &self.vault.resident()[r.0..r.0 + r.1]
    }

    fn run(&mut self, ops_layer: Option<usize>, mats: &[Mat], bufs: &mut [Vec<f32>], n: usize, pos0: usize) -> Result<()> {
        let ops = match ops_layer {
            Some(l) => std::mem::take(&mut self.layers[l]),
            None => std::mem::take(&mut self.fin),
        };
        let r = self.run_ops(&ops, ops_layer, mats, bufs, n, pos0);
        match ops_layer {
            Some(l) => self.layers[l] = ops,
            None => self.fin = ops,
        }
        r
    }

    fn run_ops(&mut self, ops: &[Op], layer: Option<usize>, mats: &[Mat], bufs: &mut [Vec<f32>], n: usize, pos0: usize) -> Result<()> {
        for op in ops {
            match op {
                Op::Norm { x, out, w, b, eps, layer, plus1, group } => {
                    let mut y = bufs[*x].clone();
                    let (w, b) = (w.map(|r| self.res(r).to_vec()), b.map(|r| self.res(r).to_vec()));
                    for g in y.chunks_mut(*group) {
                        let len = g.len() as f32;
                        let mean = if *layer { g.iter().sum::<f32>() / len } else { 0.0 };
                        let var = g.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / len;
                        let inv = 1.0 / (var + eps).sqrt();
                        for (i, v) in g.iter_mut().enumerate() {
                            let mut z = (*v - mean) * inv;
                            if let Some(w) = &w {
                                z *= if *plus1 { 1.0 + w[i] } else { w[i] };
                            }
                            if let Some(b) = &b {
                                z += b[i];
                            }
                            *v = z;
                        }
                    }
                    bufs[*out] = y;
                }
                Op::Linear { x, out, w, b } => {
                    let mt = &mats[*w];
                    ensure!(bufs[*x].len() == n * mt.cols(), "linear: input has {} values for {n} tokens, the matrix {} columns", bufs[*x].len(), mt.cols());
                    let mut y = vec![0f32; n * mt.rows()];
                    mt.mv(&bufs[*x], &mut y, n);
                    if let Some(b) = b {
                        let b = self.res(*b);
                        for row in y.chunks_mut(b.len()) {
                            row.iter_mut().zip(b).for_each(|(v, bb)| *v += bb);
                        }
                    }
                    bufs[*out] = y;
                }
                Op::Split { x, outs, groups } => {
                    let blk: usize = outs.iter().map(|o| o.1).sum();
                    let tot = blk * groups;
                    ensure!(bufs[*x].len() == n * tot, "split: {} values per token, {groups} x parts of {blk} = {tot}", bufs[*x].len() / n.max(1));
                    let src = std::mem::take(&mut bufs[*x]);
                    let mut off = 0;
                    for &(o, sz) in outs {
                        let mut v = Vec::with_capacity(n * sz * groups);
                        for t in 0..n {
                            for g in 0..*groups {
                                let b = t * tot + g * blk + off;
                                v.extend_from_slice(&src[b..b + sz]);
                            }
                        }
                        off += sz;
                        bufs[o] = v;
                    }
                    if !outs.iter().any(|o| o.0 == *x) {
                        bufs[*x] = src;
                    }
                }
                Op::Rope { x, hd, inv, interleaved, mscale } => {
                    let half = inv.len();
                    let b = &mut bufs[*x];
                    let per = b.len() / n.max(1);
                    for t in 0..n {
                        let p = (pos0 + t) as f32;
                        let cs: Vec<(f32, f32)> = inv.iter().map(|f| (p * f).sin_cos()).map(|(s, c)| (s * mscale, c * mscale)).collect();
                        for head in b[t * per..(t + 1) * per].chunks_mut(*hd) {
                            for (i, &(s, c)) in cs.iter().enumerate() {
                                let (ia, ib) = if *interleaved { (2 * i, 2 * i + 1) } else { (i, i + half) };
                                let (a, bb) = (head[ia], head[ib]);
                                head[ia] = a * c - bb * s;
                                head[ib] = bb * c + a * s;
                            }
                        }
                    }
                }
                Op::Attn { q, k, v, out, nh, nkv, hd, scale, softcap, window, slot } => {
                    let kvd = nkv * hd;
                    let slot = &mut self.kv[*slot];
                    let cap = slot.cap;
                    ensure!(bufs[*k].len() == n * kvd && bufs[*v].len() == n * kvd && bufs[*q].len() == n * nh * hd, "attention: q/k/v sizes do not match heads x head_dim");
                    // a ring takes at most cap - window + 1 new positions at a time, so none overwrites a position an
                    // earlier token of the batch still attends to; the rest of the context is stored whole (one chunk)
                    let step = if cap < self.opt.ctx { (cap + 1).saturating_sub(*window).max(1) } else { n.max(1) };
                    let qb = &bufs[*q];
                    let mut o = vec![0f32; n * nh * hd];
                    let grp = nh / nkv;
                    for c0 in (0..n).step_by(step) {
                        let c1 = (c0 + step).min(n);
                        for t in c0..c1 {
                            let r = ((pos0 + t) % cap) * kvd;
                            slot.k[r..r + kvd].copy_from_slice(&bufs[*k][t * kvd..(t + 1) * kvd]);
                            slot.v[r..r + kvd].copy_from_slice(&bufs[*v][t * kvd..(t + 1) * kvd]);
                        }
                        let (kc, vc): (&[f32], &[f32]) = (&slot.k, &slot.v);
                        o[c0 * nh * hd..c1 * nh * hd].par_chunks_mut(*hd).enumerate().for_each(|(ti, oh)| {
                            let (t, h) = (c0 + ti / nh, ti % nh);
                            let p = pos0 + t;
                            let lo = if *window > 0 { (p + 1).saturating_sub(*window) } else { 0 };
                            let qv = &qb[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                            let kh = h / grp;
                            let s: Vec<f32> = (lo..=p)
                                .map(|j| {
                                    let r = (j % cap) * kvd;
                                    let x = kernels::dot8_scalar(qv, &kc[r + kh * hd..r + (kh + 1) * hd]) * scale;
                                    if *softcap > 0.0 {
                                        softcap * (x / softcap).tanh()
                                    } else {
                                        x
                                    }
                                })
                                .collect();
                            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let w: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
                            let z: f32 = w.iter().sum();
                            for (wi, j) in w.iter().zip(lo..=p) {
                                let r = (j % cap) * kvd;
                                let vr = &vc[r + kh * hd..r + (kh + 1) * hd];
                                let a = wi / z;
                                for d in 0..*hd {
                                    oh[d] += a * vr[d];
                                }
                            }
                        });
                    }
                    bufs[*out] = o;
                }
                Op::Act { x, out, f } => {
                    let y: Vec<f32> = bufs[*x].iter().map(|&v| apply(*f, v)).collect();
                    bufs[*out] = y;
                }
                Op::Mul { a, b, out } | Op::Add { a, b, out } => {
                    // b may hold fewer values per token than a, dividing it: repeated across a (a gate of 1 value per token)
                    let (la, lb) = (bufs[*a].len() / n.max(1), bufs[*b].len() / n.max(1));
                    let name = if matches!(op, Op::Mul { .. }) { "mul" } else { "add" };
                    ensure!(lb > 0 && la % lb == 0 && bufs[*a].len() == n * la && bufs[*b].len() == n * lb, "{name}: {la} and {lb} values per token");
                    let mul = matches!(op, Op::Mul { .. });
                    let (av, bv) = (&bufs[*a], &bufs[*b]);
                    let y: Vec<f32> = (0..n * la)
                        .map(|i| {
                            let (t, j) = (i / la, i % la);
                            let y = bv[t * lb + j % lb];
                            if mul {
                                av[i] * y
                            } else {
                                av[i] + y
                            }
                        })
                        .collect();
                    bufs[*out] = y;
                }
                Op::Moe { x, out, router, router_b, ne, k, softmax, norm, f, scale } => {
                    let l = layer.context("moe outside the layers")?;
                    let h = self.m.hidden;
                    let xv = &bufs[*x];
                    ensure!(xv.len() == n * h, "moe: input has {} values per token, hidden is {h}", xv.len() / n.max(1));
                    let mut lg = vec![0f32; n * ne];
                    mats[*router].mv(xv, &mut lg, n);
                    if let Some(rb) = router_b {
                        let b = self.res(*rb).to_vec();
                        lg.chunks_mut(*ne).for_each(|r| r.iter_mut().zip(&b).for_each(|(v, bb)| *v += bb));
                    }
                    let mut routes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
                    for t in 0..n {
                        let r = &lg[t * ne..(t + 1) * ne];
                        let p: Vec<f32> = if *softmax {
                            let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let e: Vec<f32> = r.iter().map(|v| (v - mx).exp()).collect();
                            let z: f32 = e.iter().sum();
                            e.into_iter().map(|v| v / z).collect()
                        } else {
                            r.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
                        };
                        let mut idx: Vec<usize> = (0..*ne).collect();
                        idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
                        idx.truncate(*k);
                        let sum: f32 = idx.iter().map(|&e| p[e]).sum();
                        routes.push(idx.iter().map(|&e| (e, if *norm { p[e] / sum } else { p[e] } * scale)).collect());
                    }
                    let mut uniq: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
                    uniq.sort();
                    uniq.dedup();
                    let ec = self.experts.as_mut().context("moe op in a vault without experts")?;
                    let blobs = ec.get_many(&self.vault, l, &uniq, &mut self.timing)?;
                    let codec = self.m.codec;
                    let mut y = vec![0f32; n * h];
                    for (e, b) in uniq.iter().zip(blobs) {
                        let b = b.context("expert on a device tier (none here)")?;
                        let subs = stream::sub_blobs(&b)?;
                        ensure!(subs.len() == 3, "expert stream with {} matrices", subs.len());
                        let (gm, um, dm) = (kernels::mat_of(codec, subs[0])?, kernels::mat_of(codec, subs[1])?, kernels::mat_of(codec, subs[2])?);
                        let rows: Vec<(usize, f32)> = routes.iter().enumerate().filter_map(|(t, r)| r.iter().find(|x| x.0 == *e).map(|x| (t, x.1))).collect();
                        let m = rows.len();
                        let mut xs = vec![0f32; m * h];
                        for (i, (t, _)) in rows.iter().enumerate() {
                            xs[i * h..(i + 1) * h].copy_from_slice(&xv[t * h..(t + 1) * h]);
                        }
                        let inter = gm.rows();
                        let (mut g, mut u) = (vec![0f32; m * inter], vec![0f32; m * inter]);
                        gm.mv(&xs, &mut g, m);
                        um.mv(&xs, &mut u, m);
                        for (gv, uv) in g.iter_mut().zip(&u) {
                            *gv = apply(*f, *gv) * uv;
                        }
                        let mut d = vec![0f32; m * h];
                        dm.mv(&g, &mut d, m);
                        for (i, (t, w)) in rows.iter().enumerate() {
                            for j in 0..h {
                                y[t * h + j] += w * d[i * h + j];
                            }
                        }
                    }
                    bufs[*out] = y;
                }
                Op::Scale { x, by, out } => {
                    let y: Vec<f32> = bufs[*x].iter().map(|v| v * by).collect();
                    bufs[*out] = y;
                }
                Op::Copy { x, out } => {
                    let y = bufs[*x].clone();
                    bufs[*out] = y;
                }
            }
        }
        Ok(())
    }

    pub fn forward(&mut self, tok: &[u32], logits: u8) -> Result<()> {
        let n = tok.len();
        ensure!(n > 0, "nothing to run");
        ensure!(self.pos + n <= self.opt.ctx, "context full ({} + {n} > {})", self.pos, self.opt.ctx);
        self.timing = Timing::default();
        let (h, nl, pos0) = (self.m.hidden, self.m.layers, self.pos);
        let mut bufs: Vec<Vec<f32>> = vec![vec![]; self.names.len()];
        let mut x = vec![0f32; n * h];
        for (t, &id) in tok.iter().enumerate() {
            self.embed.row(&self.vault, id as usize, &mut x[t * h..(t + 1) * h])?;
        }
        if self.embed_scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        bufs[0] = x;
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
            self.run(Some(l), &mats, &mut bufs, n, pos0).with_context(|| format!("layer {l}"))?;
            ensure!(bufs[0].len() == n * h, "layer {l}: `h` has {} values per token, hidden is {h}", bufs[0].len() / n);
            self.timing.comp_ms += t1.elapsed().as_secs_f64() * 1e3;
        }
        self.run(None, &[], &mut bufs, n, pos0).context("final ops")?;
        self.pos += n;
        if logits > 0 {
            let t0 = Instant::now();
            let nlg = if logits == 2 { n } else { 1 };
            let xs = &bufs[0][(n - nlg) * h..];
            let (blob, bytes, rms) = self.store.get(self.m.lm_head_stream, &[])?;
            self.timing.read_ms += rms;
            self.timing.bytes_read += bytes;
            let subs = stream::sub_blobs(&blob)?;
            let head = kernels::mat_of(self.m.codec, subs[0])?;
            let v = self.m.vocab;
            let mut out = vec![0f32; nlg * v];
            head.mv(xs, &mut out, nlg);
            if let Some(b) = self.head_bias {
                let b = self.res(b).to_vec();
                out.chunks_mut(v).for_each(|r| r.iter_mut().zip(&b).for_each(|(x, bb)| *x += bb));
            }
            for x in out.iter_mut() {
                *x *= self.head_scale;
                if self.head_softcap > 0.0 {
                    *x = self.head_softcap * (*x / self.head_softcap).tanh();
                }
            }
            self.logits.copy_from_slice(&out[(nlg - 1) * v..]);
            if logits == 2 {
                self.all_logits = out;
            }
            self.timing.lm_ms = t0.elapsed().as_secs_f64() * 1e3;
            self.timing.comp_ms += self.timing.lm_ms;
        }
        Ok(())
    }
}

/// Compile one op list for a layer (`l` Some) or the final ops: names -> buffer ids, tensors -> sub-blobs / RESI.
#[allow(clippy::too_many_arguments)]
fn compile(
    ops: &[Map<String, Value>],
    env: &Env,
    pre: &str,
    l: Option<usize>,
    sub: &HashMap<String, (usize, usize)>,
    res: &HashMap<String, Res>,
    names: &mut Vec<String>,
    kv: &mut Vec<KvSlot>,
    ctx: usize,
    margin: usize,
) -> Result<Vec<Op>> {
    let mut out = vec![];
    for (i, op) in ops.iter().enumerate() {
        let kind = op.get("op").and_then(|x| x.as_str()).with_context(|| format!("op {i}: no `op`"))?.to_string();
        let r = (|| -> Result<Option<Op>> {
            if op.contains_key("when") && !truthy(&env.field(op, "when", None)?) {
                return Ok(None);
            }
            let mut buf = |k: &str, default: Option<&str>| -> Result<usize> {
                let nm = match op.get(k).and_then(|x| x.as_str()).or(default) {
                    Some(s) => s.to_string(),
                    None => bail!("no `{k}`"),
                };
                Ok(match names.iter().position(|x| *x == nm) {
                    Some(p) => p,
                    None => {
                        names.push(nm);
                        names.len() - 1
                    }
                })
            };
            // a tensor: its full name (relative to the layer prefix unless it starts with "/"), "?" = optional
            let tname = |k: &str| -> Option<(String, bool)> {
                op.get(k).and_then(|x| x.as_str()).map(|t| {
                    let (t, opt) = t.strip_suffix('?').map_or((t, false), |x| (x, true));
                    (match t.strip_prefix('/') {
                        Some(x) => x.to_string(),
                        None => format!("{pre}{t}"),
                    }, opt)
                })
            };
            let resv = |k: &str| -> Result<Option<Res>> {
                match tname(k) {
                    None => Ok(None),
                    Some((n, opt)) => match res.get(&n) {
                        Some(r) => Ok(Some(*r)),
                        None if opt => Ok(None),
                        None => bail!("vector {n} is not in the vault"),
                    },
                }
            };
            let x = buf("x", None).ok();
            Ok(Some(match kind.as_str() {
                "norm" => {
                    let x = x.context("no `x`")?;
                    let out = buf("out", op.get("x").and_then(|v| v.as_str()))?;
                    let w = resv("w")?;
                    let group = match w {
                        Some((_, n)) => n,
                        None => env.usize(op, "size", None)?,
                    };
                    let layer = match env.word(op, "kind", "rms")?.as_str() {
                        "rms" => false,
                        "layer" => true,
                        k => bail!("norm kind {k} is not a known block"),
                    };
                    Op::Norm { x, out, w, b: resv("b")?, eps: env.num(op, "eps", None)? as f32, layer, plus1: env.bool(op, "plus1", false)?, group }
                }
                "linear" => {
                    let l = l.context("linear ops outside the layers are not supported yet")?;
                    let (n, _) = tname("w").context("no `w`")?;
                    let &(s, k) = sub.get(&n).with_context(|| format!("matrix {n} is not in the vault"))?;
                    ensure!(s == l, "{n} is not in layer {l}'s stream");
                    Op::Linear { x: x.context("no `x`")?, out: buf("out", None)?, w: k, b: resv("b")? }
                }
                "split" => {
                    let parts = op.get("out").and_then(|v| v.as_array()).context("split: `out` must be a list")?;
                    let sizes = op.get("sizes").and_then(|v| v.as_array()).context("split: `sizes` must be a list")?;
                    ensure!(parts.len() == sizes.len(), "split: {} outputs, {} sizes", parts.len(), sizes.len());
                    let mut outs = vec![];
                    for (p, s) in parts.iter().zip(sizes) {
                        let nm = p.as_str().context("split: output names are strings")?.to_string();
                        let sz = match s {
                            Value::String(e) => env.num_of(e)? as usize,
                            v => cube_vault::arch::num_of(v).context("split size")? as usize,
                        };
                        let id = match names.iter().position(|x| *x == nm) {
                            Some(i) => i,
                            None => {
                                names.push(nm);
                                names.len() - 1
                            }
                        };
                        outs.push((id, sz));
                    }
                    Op::Split { x: x.context("no `x`")?, outs, groups: env.usize(op, "groups", Some(1))? }
                }
                "rope" => {
                    let hd = env.usize(op, "head_dim", None)?;
                    let rot = env.usize(op, "rot", Some(hd))?;
                    ensure!(rot % 2 == 0 && rot <= hd, "rope: rot {rot} of head_dim {hd}");
                    let interleaved = match env.word(op, "style", "half")?.as_str() {
                        "half" => false,
                        "interleaved" => true,
                        s => bail!("rope style {s} is not a known block"),
                    };
                    Op::Rope { x: x.context("no `x`")?, hd, inv: Arc::new(rope_inv(env, op, rot)?), interleaved, mscale: rope_mscale(env, op)? }
                }
                "attention" => {
                    ensure!(l.is_some(), "attention outside the layers");
                    let (nh, nkv, hd) = (env.usize(op, "heads", None)?, env.usize(op, "kv_heads", None)?, env.usize(op, "head_dim", None)?);
                    ensure!(nkv > 0 && nh % nkv == 0, "attention: {nh} heads over {nkv} kv heads");
                    let slot = kv.len();
                    let window = env.usize(op, "window", Some(0))?;
                    let cap = if window > 0 && window + margin < ctx { window + margin } else { ctx };
                    kv.push(KvSlot { k: vec![0.0; cap * nkv * hd], v: vec![0.0; cap * nkv * hd], cap });
                    Op::Attn {
                        q: buf("q", None)?,
                        k: buf("k", None)?,
                        v: buf("v", None)?,
                        out: buf("out", None)?,
                        nh,
                        nkv,
                        hd,
                        scale: env.num(op, "scale", Some(1.0 / (hd as f64).sqrt()))? as f32,
                        softcap: env.num(op, "softcap", Some(0.0))? as f32,
                        window,
                        slot,
                    }
                }
                "act" => {
                    ensure!(op.contains_key("fn"), "act: no `fn`");
                    Op::Act { x: x.context("no `x`")?, out: buf("out", op.get("x").and_then(|v| v.as_str()))?, f: act_of(&env.word(op, "fn", "silu")?)? }
                }
                "mul" => Op::Mul { a: buf("a", None)?, b: buf("b", None)?, out: buf("out", None)? },
                "add" => Op::Add { a: buf("a", None)?, b: buf("b", None)?, out: buf("out", None)? },
                "scale" => Op::Scale { x: x.context("no `x`")?, by: env.num(op, "by", None)? as f32, out: buf("out", op.get("x").and_then(|v| v.as_str()))? },
                "copy" => Op::Copy { x: x.context("no `x`")?, out: buf("out", None)? },
                "moe" => {
                    let l = l.context("moe outside the layers")?;
                    let (n, _) = tname("router").context("no `router`")?;
                    let &(s, k) = sub.get(&n).with_context(|| format!("router {n} is not in the vault"))?;
                    ensure!(s == l, "{n} is not in layer {l}'s stream");
                    let softmax = match env.word(op, "score", "softmax")?.as_str() {
                        "softmax" => true,
                        "sigmoid" => false,
                        s => bail!("router score {s} is not a known block"),
                    };
                    let f = env.word(op, "act", "silu")?;
                    Op::Moe {
                        x: x.context("no `x`")?,
                        out: buf("out", None)?,
                        router: k,
                        router_b: resv("router_b")?,
                        ne: env.usize(op, "experts", None)?,
                        k: env.usize(op, "top_k", None)?,
                        softmax,
                        norm: env.bool(op, "norm_topk", false)?,
                        f: act_of(&f)?,
                        scale: env.num(op, "route_scale", Some(1.0))? as f32,
                    }
                }
                k => bail!("op `{k}` is not a known block"),
            }))
        })()
        .with_context(|| format!("{} op {i} ({kind})", l.map_or("final".to_string(), |l| format!("layer {l}"))))?;
        if let Some(o) = r {
            out.push(o);
        }
    }
    Ok(out)
}

impl crate::backend::Backend for GraphEngine {
    fn forward(&mut self, tok: &[u32], logits: u8, _dump: bool) -> Result<()> {
        GraphEngine::forward(self, tok, logits)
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
    fn kv_held(&self) -> Option<u64> {
        Some(self.kv.iter().map(|s| (s.k.len() + s.v.len()) as u64 * 4).sum())
    }
    fn set_pos(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "setpos {p} beyond position {}", self.pos);
        // a sliding layer's ring still holds the window before p only within its margin
        let ring = self.kv.iter().any(|s| s.cap < self.opt.ctx);
        ensure!(!ring || self.pos - p <= self.opt.kv_margin, "rolling back {} positions: sliding-window layers keep {} beyond the window", self.pos - p, self.opt.kv_margin);
        self.pos = p;
        Ok(())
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
        self.experts.as_ref().map(|e| (e.hits, e.misses, e.capacity()))
    }
    fn expert_tiers(&self) -> Option<(u64, u64, u64, usize, usize)> {
        self.experts.as_ref().map(|e| (e.hits - e.dev_hits, e.dev_hits, e.misses, e.capacity(), 0))
    }
}
