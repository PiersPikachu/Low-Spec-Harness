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
    Split { x: usize, outs: Vec<(usize, usize)> },
    Rope { x: usize, hd: usize, inv: Arc<Vec<f32>>, interleaved: bool },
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
    embed: Embed,
    embed_scale: f32,
    head_scale: f32,
    head_softcap: f32,
    layers: Vec<Vec<Op>>,
    fin: Vec<Op>,
    /// buffer names (index = buffer id); 0 is `h`
    names: Vec<String>,
    /// per attention op: K and V (ctx x kv_heads*head_dim)
    kv: Vec<(Vec<f32>, Vec<f32>, usize)>,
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
    let kind = env.field(op, "scaling", Some(Value::Null))?;
    let kind = kind.as_str().unwrap_or("none").to_string();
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
        k => bail!("rope scaling {k} is not a known block"),
    }
    // transformers keeps inv_freq in float32
    Ok(inv.into_iter().map(|x| x as f32).collect())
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
            layers.push(compile(&arch.ops("layer"), &le, &pre, Some(l), &sub, &res, &mut names, &mut kv, opt.ctx)?);
        }
        let fin = compile(&arch.ops("final"), &env, "", None, &sub, &res, &mut names, &mut kv, opt.ctx)?;
        let ev = |k: &str, d: f64| -> Result<f32> {
            Ok(match arch.json.get(k) {
                Some(Value::String(s)) => env.num_of(s)? as f32,
                Some(v) => cube_vault::arch::num_of(v).context(k.to_string())? as f32,
                None => d as f32,
            })
        };
        let (embed_scale, head_scale, head_softcap) = (ev("embed_scale", 1.0)?, ev("head_scale", 1.0)?, ev("head_softcap", 0.0)?);
        let io = crate::store::Io::for_vault(&vault, &opt, opt.io_mode != crate::model::IoMode::Buffered)?;
        let mut store = StreamStore::new(&vault, &m, opt.resident_mb * 1e6, 0.0, io)?;
        store.choose_streaming(&m, opt.io_mode);
        let embed = Embed::open(&vault, &m)?;
        Ok(GraphEngine {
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
        let r = self.run_ops(&ops, mats, bufs, n, pos0);
        match ops_layer {
            Some(l) => self.layers[l] = ops,
            None => self.fin = ops,
        }
        r
    }

    fn run_ops(&mut self, ops: &[Op], mats: &[Mat], bufs: &mut [Vec<f32>], n: usize, pos0: usize) -> Result<()> {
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
                Op::Split { x, outs } => {
                    let tot: usize = outs.iter().map(|o| o.1).sum();
                    ensure!(bufs[*x].len() == n * tot, "split: {} values, parts add up to {tot} per token", bufs[*x].len() / n.max(1));
                    let src = std::mem::take(&mut bufs[*x]);
                    let mut off = 0;
                    for &(o, sz) in outs {
                        let mut v = Vec::with_capacity(n * sz);
                        for t in 0..n {
                            v.extend_from_slice(&src[t * tot + off..t * tot + off + sz]);
                        }
                        off += sz;
                        bufs[o] = v;
                    }
                    if !outs.iter().any(|o| o.0 == *x) {
                        bufs[*x] = src;
                    }
                }
                Op::Rope { x, hd, inv, interleaved } => {
                    let half = inv.len();
                    let b = &mut bufs[*x];
                    let per = b.len() / n.max(1);
                    for t in 0..n {
                        let p = (pos0 + t) as f32;
                        let cs: Vec<(f32, f32)> = inv.iter().map(|f| (p * f).sin_cos()).collect();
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
                    let (kc, vc, _) = &mut self.kv[*slot];
                    ensure!(bufs[*k].len() == n * kvd && bufs[*v].len() == n * kvd && bufs[*q].len() == n * nh * hd, "attention: q/k/v sizes do not match heads x head_dim");
                    kc[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&bufs[*k]);
                    vc[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&bufs[*v]);
                    let (kc, vc): (&[f32], &[f32]) = (kc, vc);
                    let qb = &bufs[*q];
                    let mut o = vec![0f32; n * nh * hd];
                    let grp = nh / nkv;
                    o.par_chunks_mut(*hd).enumerate().for_each(|(ti, oh)| {
                        let (t, h) = (ti / nh, ti % nh);
                        let p = pos0 + t;
                        let lo = if *window > 0 { (p + 1).saturating_sub(*window) } else { 0 };
                        let qv = &qb[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                        let kh = h / grp;
                        let s: Vec<f32> = (lo..=p)
                            .map(|j| {
                                let x = kernels::dot8_scalar(qv, &kc[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]) * scale;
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
                            let vr = &vc[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                            let a = wi / z;
                            for d in 0..*hd {
                                oh[d] += a * vr[d];
                            }
                        }
                    });
                    bufs[*out] = o;
                }
                Op::Act { x, out, f } => {
                    let y: Vec<f32> = bufs[*x].iter().map(|&v| apply(*f, v)).collect();
                    bufs[*out] = y;
                }
                Op::Mul { a, b, out } | Op::Add { a, b, out } => {
                    ensure!(bufs[*a].len() == bufs[*b].len(), "{}: sizes {} and {}", if matches!(op, Op::Mul { .. }) { "mul" } else { "add" }, bufs[*a].len(), bufs[*b].len());
                    let mul = matches!(op, Op::Mul { .. });
                    let y: Vec<f32> = bufs[*a].iter().zip(&bufs[*b]).map(|(x, y)| if mul { x * y } else { x + y }).collect();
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
    kv: &mut Vec<(Vec<f32>, Vec<f32>, usize)>,
    ctx: usize,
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
                    let kind = env.field(op, "kind", Some(Value::from("rms")))?;
                    let layer = match kind.as_str() {
                        Some("rms") => false,
                        Some("layer") => true,
                        k => bail!("norm kind {k:?} is not a known block"),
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
                    Op::Split { x: x.context("no `x`")?, outs }
                }
                "rope" => {
                    let hd = env.usize(op, "head_dim", None)?;
                    let rot = env.usize(op, "rot", Some(hd))?;
                    ensure!(rot % 2 == 0 && rot <= hd, "rope: rot {rot} of head_dim {hd}");
                    let style = env.field(op, "style", Some(Value::from("half")))?;
                    let interleaved = match style.as_str() {
                        Some("half") => false,
                        Some("interleaved") => true,
                        s => bail!("rope style {s:?} is not a known block"),
                    };
                    Op::Rope { x: x.context("no `x`")?, hd, inv: Arc::new(rope_inv(env, op, rot)?), interleaved }
                }
                "attention" => {
                    ensure!(l.is_some(), "attention outside the layers");
                    let (nh, nkv, hd) = (env.usize(op, "heads", None)?, env.usize(op, "kv_heads", None)?, env.usize(op, "head_dim", None)?);
                    ensure!(nkv > 0 && nh % nkv == 0, "attention: {nh} heads over {nkv} kv heads");
                    let slot = kv.len();
                    kv.push((vec![0.0; ctx * nkv * hd], vec![0.0; ctx * nkv * hd], nkv * hd));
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
                        window: env.usize(op, "window", Some(0))?,
                        slot,
                    }
                }
                "act" => {
                    let f = env.field(op, "fn", None)?;
                    Op::Act { x: x.context("no `x`")?, out: buf("out", op.get("x").and_then(|v| v.as_str()))?, f: act_of(f.as_str().context("act: fn")?)? }
                }
                "mul" => Op::Mul { a: buf("a", None)?, b: buf("b", None)?, out: buf("out", None)? },
                "add" => Op::Add { a: buf("a", None)?, b: buf("b", None)?, out: buf("out", None)? },
                "scale" => Op::Scale { x: x.context("no `x`")?, by: env.num(op, "by", None)? as f32, out: buf("out", op.get("x").and_then(|v| v.as_str()))? },
                "copy" => Op::Copy { x: x.context("no `x`")?, out: buf("out", None)? },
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
    fn set_pos(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "setpos {p} beyond position {}", self.pos);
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
}
