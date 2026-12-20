//! Pack a Hugging Face checkpoint into a v8 vault: `vault.bin` (streams) + `vault.cv8` (manifest).
//!
//! Dense and Qwen3-MoE checkpoints follow `pack_universal_v3.py` stream for stream (same planning, same order, same codec
//! bytes), so `vault.bin` is byte-identical to the Python packer's. gpt-oss follows `pack_gptoss.py`. Every matrix is decoded
//! again and compared with the source before it is written.

pub mod graph;
pub mod mlx;
pub mod nvfp4;
pub mod qwen4;
pub mod safetensors;

use anyhow::{bail, ensure, Context, Result};
use cube_vault::hash::{xxh3, HashKind};
use cube_vault::meta::*;
use cube_vault::stream::{self, StreamEntry};
use cube_vault::v8::{Manifest, Role, StreamInfo, FILE_SECTIONS};
use cube_vault::{huff4, mxf, rans4, MANIFEST};
use rayon::prelude::*;
use regex::Regex;
use safetensors::{Checkpoint, TensorInfo};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;

pub struct Options {
    pub codec: Codec,
    /// allow F16/F32 matrices (rounded to bf16: lossy, flagged in the vault)
    pub convert: bool,
    /// MXF2 (packed scales) for gpt-oss experts, else MXF4 as released
    pub mxf2: bool,
    pub repo: Option<String>,
    /// lossy size level for the matrices ("q8", "q6", "q5", "q4"); None = lossless (`codec`)
    pub level: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Options { codec: Codec::Huff4, convert: false, mxf2: true, repo: None, level: None }
    }
}

/// Bits a matrix is quantized to at `level`, or None to keep it lossless. Routers (a few KB, and they pick the experts)
/// stay lossless; the embedding and the output layer get at least q8 (their errors reach every token directly).
fn level_bits_for(level: Option<u32>, kind: &str, stem: Option<&str>) -> Option<u32> {
    let b = level?;
    if matches!(stem, Some("mlp.gate") | Some("mlp.router")) {
        return None;
    }
    if kind == "embed" || kind == "lm_head" {
        return Some(b.max(8));
    }
    Some(b)
}

pub struct Report {
    pub streams: usize,
    pub raw: u64,
    pub stored: u64,
    pub lossy: bool,
    pub arch: Arch,
}

const KNOWN_MAT: [&str; 7] =
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
const KNOWN_NORM: [&str; 4] = ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"];

#[derive(Clone, Debug)]
struct PStream {
    kind: &'static str, // layer | embed | lm_head | extra | expert
    layer: Option<usize>,
    expert: Option<usize>,
    mats: Vec<String>,
    stems: Vec<String>,
}

fn rank(stem: &str, order: &[&str]) -> usize {
    order.iter().position(|x| *x == stem).unwrap_or(order.len())
}
fn stem(rest: &str) -> String {
    rest.strip_suffix(".weight").or_else(|| rest.strip_suffix(".bias")).unwrap_or(rest).to_string()
}

fn text_config(cfg: &Value) -> &Value {
    cfg.get("text_config").unwrap_or(cfg)
}

/// `plan_streams` of the Python packer.
fn plan_streams(ck: &Checkpoint) -> Result<(Vec<PStream>, Vec<String>, usize)> {
    let tc = text_config(&ck.config);
    let nl = tc.get("num_hidden_layers").and_then(|x| x.as_u64()).map(|x| x as usize);
    let layer_re = Regex::new(r"^(?P<pre>.*?)(?P<cont>layers|h|blocks)\.(?P<idx>\d+)\.(?P<rest>.+)$")?;
    let expert_re = Regex::new(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")?;
    let embed_re = Regex::new(r"(^|\.)(embed_tokens|wte|tok_embeddings|word_embeddings)\.weight$")?;
    let head_re = Regex::new(r"(^|\.)(lm_head|output)\.weight$")?;
    let mut groups: BTreeMap<String, BTreeMap<usize, Vec<(String, String)>>> = BTreeMap::new();
    let mut gorder: Vec<String> = Vec::new();
    for name in ck.tensors.keys() {
        if let Some(c) = layer_re.captures(name) {
            let g = format!("{}{}", &c["pre"], &c["cont"]);
            if !groups.contains_key(&g) {
                gorder.push(g.clone());
            }
            groups.entry(g).or_default().entry(c["idx"].parse()?).or_default().push((name.clone(), c["rest"].to_string()));
        }
    }
    let shape = |n: &str| &ck.tensors[n].shape;
    let main = if groups.is_empty() {
        None
    } else {
        let mut cands: Vec<&String> = groups.keys().filter(|k| nl.map_or(false, |n| groups[*k].len() == n)).collect();
        if !cands.is_empty() {
            cands.sort_by_key(|k| (k.as_str() != "model.layers", (*k).clone()));
            Some(cands[0].clone())
        } else if nl.is_none() {
            gorder.iter().max_by_key(|k| groups[*k].len()).cloned()
        } else {
            bail!("no layer group with num_hidden_layers={:?}", nl);
        }
    };
    let mut layers = Vec::new();
    let mut experts = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut resident: Vec<String> = Vec::new();
    if let Some(mk) = &main {
        let g = &groups[mk];
        ensure!(g.keys().copied().eq(0..g.len()), "layer indices are not contiguous from 0");
        for li in 0..g.len() {
            let ents = &g[&li];
            let mut ex: BTreeMap<usize, HashMap<String, String>> = BTreeMap::new();
            for (n, r) in ents {
                if let Some(c) = expert_re.captures(r) {
                    ex.entry(c[1].parse()?).or_default().insert(c[2].to_string(), n.clone());
                }
            }
            for (e, m) in &ex {
                experts.push(PStream {
                    kind: "expert",
                    layer: Some(li),
                    expert: Some(*e),
                    mats: vec![m["gate_proj"].clone(), m["up_proj"].clone(), m["down_proj"].clone()],
                    stems: vec![],
                });
            }
            let mut mats: Vec<(String, String)> =
                ents.iter().filter(|(n, r)| shape(n).len() >= 2 && !expert_re.is_match(r)).cloned().collect();
            mats.sort_by_key(|(n, r)| (rank(&stem(r), &KNOWN_MAT), n.clone()));
            let mut norms: Vec<(String, String)> = ents.iter().filter(|(n, _)| shape(n).len() < 2).cloned().collect();
            norms.sort_by_key(|(n, r)| (rank(&stem(r), &KNOWN_NORM), n.clone()));
            layers.push(PStream {
                kind: "layer",
                layer: Some(li),
                expert: None,
                mats: mats.iter().map(|x| x.0.clone()).collect(),
                stems: mats.iter().map(|x| stem(&x.1)).collect(),
            });
            resident.extend(norms.iter().map(|x| x.0.clone()));
            used.extend(ents.iter().map(|x| x.0.clone()));
        }
    }
    let rest: Vec<String> = ck.tensors.keys().filter(|n| !used.contains(*n)).cloned().collect();
    let rest_mats: Vec<String> = rest.iter().filter(|n| shape(n).len() >= 2).cloned().collect();
    resident.extend(rest.iter().filter(|n| shape(n).len() < 2).cloned());
    let embed = rest_mats.iter().find(|n| embed_re.is_match(n)).cloned();
    let head = rest_mats.iter().find(|n| head_re.is_match(n) && Some(*n) != embed.as_ref()).cloned();
    let nlayers = layers.len();
    let mut streams = layers;
    if let Some(e) = &embed {
        streams.push(PStream { kind: "embed", layer: None, expert: None, mats: vec![e.clone()], stems: vec![] });
    }
    if let Some(h) = &head {
        streams.push(PStream { kind: "lm_head", layer: None, expert: None, mats: vec![h.clone()], stems: vec![] });
    }
    for n in &rest_mats {
        if Some(n) != embed.as_ref() && Some(n) != head.as_ref() {
            streams.push(PStream { kind: "extra", layer: None, expert: None, mats: vec![n.clone()], stems: vec![] });
        }
    }
    if main.is_some() {
        streams.extend(experts);
    }
    Ok((streams, resident, nlayers))
}

fn as_usize(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize)
}
fn as_f64(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(|x| x.as_f64())
}

fn ids_of(v: Option<&Value>) -> Vec<i64> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_i64()).collect(),
        Some(x) => x.as_i64().into_iter().collect(),
        None => vec![],
    }
}

/// `tokenizer_config.eos_token` looked up in `tokenizer.json`
fn tokenizer_eos(dir: &Path) -> Option<i64> {
    let tc: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json")).ok()?).ok()?;
    let e = tc.get("eos_token")?;
    let e = e.get("content").unwrap_or(e).as_str()?.to_string();
    let tj: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json")).ok()?).ok()?;
    if let Some(a) = tj.get("added_tokens").and_then(|x| x.as_array()) {
        for t in a {
            if t.get("content").and_then(|x| x.as_str()) == Some(e.as_str()) {
                return t.get("id").and_then(|x| x.as_i64());
            }
        }
    }
    tj.get("model")?.get("vocab")?.get(&e)?.as_i64()
}

/// eos ids: generation_config first (it overrides config), then the tokenizer's eos token.
fn eos_ids(dir: &Path, tc: &Value) -> Vec<i64> {
    let mut eos = ids_of(tc.get("eos_token_id"));
    if let Ok(b) = std::fs::read(dir.join("generation_config.json")) {
        if let Ok(g) = serde_json::from_slice::<Value>(&b) {
            if g.get("eos_token_id").is_some() {
                eos = ids_of(g.get("eos_token_id"));
            }
        }
    }
    if eos.is_empty() {
        eos.push(-1);
    }
    if let Some(t) = tokenizer_eos(dir) {
        if !eos.contains(&t) {
            eos.push(t);
        }
    }
    eos
}

fn rope_of(tc: &Value) -> Result<Rope> {
    let rp = tc.get("rope_parameters").filter(|x| x.is_object());
    let theta = as_f64(tc, "rope_theta").or_else(|| rp.and_then(|r| as_f64(r, "rope_theta"))).unwrap_or(0.0);
    let rs = tc.get("rope_scaling").filter(|x| x.is_object()).or(rp);
    let rt = rs.and_then(|r| r.get("rope_type").or_else(|| r.get("type"))).and_then(|x| x.as_str());
    match rt {
        None | Some("default") => Ok(Rope::Default { theta }),
        Some("llama3") => {
            let r = rs.unwrap();
            let g = |k: &str| as_f64(r, k).with_context(|| format!("llama3 rope missing {k}"));
            Ok(Rope::Llama3 {
                theta,
                factor: g("factor")?,
                low: g("low_freq_factor")?,
                high: g("high_freq_factor")?,
                orig: g("original_max_position_embeddings")?,
            })
        }
        Some(t) => bail!("rope scaling type {t} is not supported"),
    }
}

/// Resident offsets of one dense/MoE layer, with the checks of `engine_u_layout` / `engine_moe_layout`.
/// `sparse[l]`: layer l has experts (router in its stream) instead of a dense gate/up/down MLP.
fn layer_layout(streams: &[PStream], nl: usize, res: &[String], ck: &Checkpoint, sparse: &[bool], dims: (usize, usize, usize, usize, usize)) -> Result<LayerResident> {
    let moe = sparse.iter().any(|&x| x);
    let (hid, hd, nh, nkv, inter) = dims;
    let role_of = |rest: &str| -> Option<&'static str> {
        Some(match rest {
            "input_layernorm.weight" => "ln_in",
            "post_attention_layernorm.weight" => "ln_post",
            "self_attn.q_norm.weight" => "qn",
            "self_attn.k_norm.weight" => "kn",
            "self_attn.q_proj.bias" if !moe => "bq",
            "self_attn.k_proj.bias" if !moe => "bk",
            "self_attn.v_proj.bias" if !moe => "bv",
            "self_attn.o_proj.bias" if !moe => "bo",
            "mlp.gate_proj.bias" if !moe => "bg",
            "mlp.up_proj.bias" if !moe => "bu",
            "mlp.down_proj.bias" if !moe => "bd",
            _ => return None,
        })
    };
    let want = |r: &str| match r {
        "ln_in" | "ln_post" | "bo" | "bd" => hid,
        "qn" | "kn" => hd,
        "bq" => nh * hd,
        "bk" | "bv" => nkv * hd,
        _ => inter,
    };
    let mut layout: Option<(Vec<(&'static str, usize)>, usize)> = None;
    let mut in_layers: HashSet<&String> = HashSet::new();
    for (li, s) in streams.iter().take(nl).enumerate() {
        let want_stems: Vec<&str> = if sparse[li] {
            vec!["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate"]
        } else {
            KNOWN_MAT.to_vec()
        };
        ensure!(s.stems == want_stems, "layer {li} matrices {:?} are not {:?}", s.stems, want_stems);
        let pre = format!("{}.", s.mats[0].rsplit_once(".self_attn.").map(|x| x.0).unwrap_or(""));
        let mut cur = Vec::new();
        let mut o = 0;
        for n in res.iter().filter(|n| n.starts_with(&pre)) {
            in_layers.insert(n);
            let r = role_of(&n[pre.len()..]).with_context(|| format!("unsupported per-layer tensor {}", &n[pre.len()..]))?;
            let cnt = ck.tensors[n].numel();
            ensure!(cnt == want(r), "{n} has {cnt} values, the engine expects {}", want(r));
            cur.push((r, o));
            o += cnt;
        }
        match &layout {
            None => layout = Some((cur, o)),
            Some(l) => ensure!(*l == (cur, o), "layer {li} resident layout differs from layer 0"),
        }
    }
    let (cur, len) = layout.context("no layers")?;
    let get = |r: &str| cur.iter().find(|x| x.0 == r).map(|x| x.1);
    let tail: Vec<&String> = res.iter().filter(|n| !in_layers.contains(n)).collect();
    ensure!(tail.len() == 1 && tail[0].ends_with("norm.weight"), "expected exactly one final norm outside the layers, found {tail:?}");
    ensure!(get("qn").is_some() == get("kn").is_some(), "q_norm without k_norm (or vice versa)");
    Ok(LayerResident {
        len,
        ln_in: get("ln_in").context("missing input_layernorm")?,
        ln_post: get("ln_post").context("missing post_attention_layernorm")?,
        q_norm: get("qn"),
        k_norm: get("kn"),
        bq: get("bq"),
        bk: get("bk"),
        bv: get("bv"),
        bo: get("bo"),
        bg: get("bg"),
        bu: get("bu"),
        bd: get("bd"),
        sinks: None,
        router_bias: None,
    })
}

fn copy_files(dir: &Path) -> Vec<([u8; 4], Vec<u8>)> {
    // Qwen4 ships a tiktoken tokenizer at the top and a conventional tokenizer.json + Jinja template (and their
    // tokenizer_config.json) in tokenizer-compat/: the harness reads the latter
    let compat = dir.join("tokenizer-compat");
    let from_compat = !dir.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists();
    FILE_SECTIONS
        .iter()
        .filter_map(|(t, n)| {
            let d = if from_compat && matches!(*n, "tokenizer.json" | "tokenizer_config.json" | "chat_template.jinja") { &compat } else { dir };
            std::fs::read(d.join(n)).ok().map(|b| (**t, b))
        })
        .collect()
}

struct Writer {
    f: std::io::BufWriter<std::fs::File>,
    pos: u64,
    streams: Vec<StreamInfo>,
    raw: u64,
    stored: u64,
}

impl Writer {
    fn new(path: &Path) -> Result<Writer> {
        Ok(Writer { f: std::io::BufWriter::with_capacity(64 << 20, std::fs::File::create(path)?), pos: 0, streams: vec![], raw: 0, stored: 0 })
    }
    fn put(&mut self, subs: &[Vec<u8>], raw: u64, role: Role, layer: Option<usize>, expert: Option<usize>) -> Result<()> {
        let refs: Vec<&[u8]> = subs.iter().map(|b| b.as_slice()).collect();
        let (buf, size) = stream::build(&refs);
        self.f.write_all(&buf)?;
        self.streams.push(StreamInfo {
            e: StreamEntry { off: self.pos, size, padded: buf.len() as u64, raw, hash: xxh3(&buf) },
            hash_kind: HashKind::Xxh3,
            role,
            nsub: subs.len() as u16,
            layer: layer.map_or(u32::MAX, |x| x as u32),
            expert: expert.map_or(u32::MAX, |x| x as u32),
        });
        self.pos += buf.len() as u64;
        self.raw += raw;
        self.stored += size;
        Ok(())
    }
    fn finish(mut self) -> Result<(Vec<StreamInfo>, u64, u64)> {
        self.f.flush()?;
        self.f.get_ref().sync_all()?;
        Ok((self.streams, self.raw, self.stored))
    }
}

fn encode(w: &[u16], rows: usize, cols: usize, codec: Codec) -> Result<Vec<u8>> {
    match codec {
        Codec::Huff4 => huff4::compress(w, rows, cols),
        Codec::Rans4 => rans4::encode(w, rows, cols, 12, 16),
    }
}

/// Pack a dense or Qwen3-MoE checkpoint.
/// Pack a checkpoint with an architecture file (`cube_vault::arch`): the model type needs no code of its own.
pub fn pack_with_arch(model: &Path, out: &Path, opt: &Options, arch_file: &Path, log: &dyn Fn(&str)) -> Result<Report> {
    let text = std::fs::read_to_string(arch_file).with_context(|| format!("reading {}", arch_file.display()))?;
    let arch = cube_vault::arch::Arch::parse(&text)?;
    let ck = Checkpoint::open(model)?;
    graph::pack_graph(&ck, model, out, opt, &arch, &text, log)
}

pub fn pack(model: &Path, out: &Path, opt: &Options, log: &dyn Fn(&str)) -> Result<Report> {
    let ck = Checkpoint::open(model)?;
    let tc = text_config(&ck.config).clone();
    if tc.get("model_type").and_then(|x| x.as_str()) == Some("gpt_oss") {
        return pack_gptoss(&ck, out, opt, log);
    }
    if qwen4::is_qwen4(&tc) {
        return qwen4::pack_qwen4(&ck, model, out, opt, log);
    }
    std::fs::create_dir_all(out)?;
    let (mut streams, res_names, nl) = plan_streams(&ck)?;
    let g = |k: &str| as_usize(&tc, k);
    let hid = g("hidden_size").context("hidden_size")?;
    let heads = g("num_attention_heads").context("num_attention_heads")?;
    let kv = g("num_key_value_heads").unwrap_or(heads);
    let hd = g("head_dim").unwrap_or(hid / heads);
    let tie = tc.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut tensors: Vec<TensorRef> = Vec::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    if tie {
        if let Some(hi) = streams.iter().position(|s| s.kind == "lm_head") {
            let h = streams[hi].mats[0].clone();
            if let Some(e) = streams.iter().find(|s| s.kind == "embed").map(|s| s.mats[0].clone()) {
                let (th, te) = (ck.get(&h)?, ck.get(&e)?);
                if th.shape == te.shape && th.dtype == te.dtype && !ck.is_lowbit(th) && ck.bytes(th) == ck.bytes(te) {
                    streams.remove(hi);
                    log(&format!("tie_word_embeddings: {h} is byte-identical to {e}; stored once"));
                    aliases.push((h, e));
                }
            }
        }
    }
    let moe = streams.iter().any(|s| s.kind == "expert");
    // which layers have experts; checked against the config's rule below (Qwen3-MoE: decoder_sparse_step, mlp_only_layers)
    let sparse: Vec<bool> = (0..nl).map(|l| streams.iter().any(|s| s.kind == "expert" && s.layer == Some(l))).collect();
    let act = tc.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("silu");
    ensure!(act == "silu" || act == "swish", "activation {act}: the engine has SiLU only");
    ensure!(!tc.get("use_sliding_window").and_then(|x| x.as_bool()).unwrap_or(false), "sliding-window attention is not supported for this architecture");
    let prf = as_f64(&tc, "partial_rotary_factor").unwrap_or(1.0);
    ensure!(prf == 1.0, "partial rotary embeddings are not supported");
    let inter = g("intermediate_size").unwrap_or(0);
    let lr = layer_layout(&streams, nl, &res_names, &ck, &sparse, (hid, hd, heads, kv, inter))?;
    let ne = streams.iter().filter(|s| s.kind != "expert").count();
    let n_ex = streams.len() - ne;
    let moe_meta = if moe {
        let e = g("num_experts").or_else(|| g("num_local_experts")).context("num_experts")?;
        let n_sparse = sparse.iter().filter(|&&x| x).count();
        ensure!(n_ex == n_sparse * e, "{n_ex} expert streams, expected {n_sparse} MoE layers x {e}");
        let only: Vec<usize> = tc.get("mlp_only_layers").and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect());
        let step = g("decoder_sparse_step").unwrap_or(1).max(1);
        for l in 0..nl {
            let want = !only.contains(&l) && (l + 1) % step == 0;
            ensure!(sparse[l] == want, "layer {l}: the checkpoint has {} but the config (decoder_sparse_step {step}, mlp_only_layers {only:?}) says {}", if sparse[l] { "experts" } else { "a dense MLP" }, if want { "experts" } else { "dense" });
        }
        if n_sparse < nl {
            ensure!(inter > 0, "dense layers in a MoE model need intermediate_size");
            log(&format!("mixed MoE: {} dense layers, {n_sparse} MoE layers", nl - n_sparse));
        }
        ensure!(g("shared_expert_intermediate_size").unwrap_or(0) == 0, "shared experts are not supported");
        Some(Moe {
            experts: e,
            top_k: g("num_experts_per_tok").context("num_experts_per_tok")?,
            inter: g("moe_intermediate_size").context("moe_intermediate_size")?,
            norm_topk: tc.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(false),
            expert_stream0: ne,
            dense_layers: (0..nl).filter(|&l| !sparse[l]).collect(),
        })
    } else {
        None
    };
    let has_head = streams.iter().any(|s| s.kind == "lm_head");
    ensure!(ne == nl + 1 + usize::from(has_head), "extra non-layer matrices are not supported");
    ensure!(tie || has_head, "untied model without an lm_head");
    ensure!(streams.get(nl).map(|s| s.kind) == Some("embed"), "no embed_tokens stream after the layers");
    let level = opt.level.as_deref().map(cube_vault::quant::level_bits).transpose()?;
    let mut lossy = level.is_some();
    let mut w = Writer::new(&out.join(cube_vault::DATA))?;
    let total = streams.len();
    for (si, s) in streams.iter().enumerate() {
        let infos: Vec<&TensorInfo> = s.mats.iter().map(|n| ck.get(n)).collect::<Result<_>>()?;
        lossy |= infos.iter().any(|t| t.dtype != "BF16" && !ck.is_lowbit(t));
        // NVFP4 / FP8 matrices stay as released (no size level on top)
        let qb: Vec<Option<u32>> = (0..infos.len()).map(|k| if ck.is_lowbit(infos[k]) { None } else { level_bits_for(level, s.kind, s.stems.get(k).map(|x| x.as_str())) }).collect();
        let enc: Vec<(Vec<u8>, Option<QuantRef>)> = infos
            .par_iter()
            .zip(qb.par_iter())
            .map(|(t, q)| {
                let (r, c) = t.matrix();
                if ck.is_lowbit(t) {
                    return Ok((ck.lowbit_blob(t, 0, r)?, None));
                }
                let bits = ck.bf16_bits(t, opt.convert)?;
                Ok(match q {
                    Some(b) => {
                        let (blob, st) = cube_vault::quant::encode(&bits, r, c, *b)?;
                        let qr = QuantRef { bits: *b, group: cube_vault::quant::GROUP, max_abs_err: st.max_abs_err, max_err_over_bound: st.max_err_over_bound, rel_rmse: st.rel_rmse };
                        (blob, Some(qr))
                    }
                    None => (encode(&bits, r, c, opt.codec)?, None),
                })
            })
            .collect::<Result<_>>()?;
        let raw: u64 = infos.iter().map(|t| 2 * t.numel() as u64).sum();
        let mut blobs = Vec::with_capacity(enc.len());
        for (k, (t, (blob, qr))) in infos.iter().zip(enc).enumerate() {
            tensors.push(TensorRef {
                name: t.name.clone(),
                shape: t.shape.clone(),
                src_dtype: t.dtype.clone(),
                store: match (&qr, opt.codec) {
                    _ if ck.is_lowbit(t) => ck.lowbit_store(t).into(),
                    (Some(q), _) => format!("q{}", q.bits),
                    (None, Codec::Huff4) => "huff4".into(),
                    (None, Codec::Rans4) => "rans4".into(),
                },
                stream: Some(si),
                sub: Some(k),
                resident: None,
                alias_of: None,
                quant: qr,
                part: None,
            });
            blobs.push(blob);
        }
        let role = match s.kind {
            "layer" => Role::Layer,
            "embed" => Role::Embed,
            "lm_head" => Role::LmHead,
            "expert" => Role::Expert,
            _ => Role::Extra,
        };
        w.put(&blobs, raw, role, s.layer, s.expert)?;
        log(&format!("stream {}/{total}", si + 1));
    }
    let (sinfo, raw, stored) = w.finish()?;
    for (h, e) in aliases {
        let t = ck.get(&h)?;
        tensors.push(TensorRef { name: h, shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "alias".into(), stream: None, sub: None, resident: None, alias_of: Some(e), quant: None, part: None });
    }
    let mut resident = Vec::new();
    for n in &res_names {
        let t = ck.get(n)?;
        let v = ck.f32(t)?;
        tensors.push(TensorRef { name: n.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "resident".into(), stream: None, sub: None, resident: Some((resident.len(), v.len())), alias_of: None, quant: None, part: None });
        resident.extend(v);
    }
    let meta = ModelMeta {
        format: 8,
        arch: if moe { Arch::QwenMoe } else { Arch::Dense },
        codec: opt.codec,
        hidden: hid,
        // all-MoE vaults keep the expert size here (as before); a mixed model needs the dense layers' MLP size
        inter: if moe && sparse.iter().all(|&x| x) { moe_meta.as_ref().unwrap().inter } else { inter },
        layers: nl,
        heads,
        kv_heads: kv,
        head_dim: hd,
        vocab: g("vocab_size").context("vocab_size")?,
        tie_embeddings: tie,
        eos: eos_ids(model, &tc),
        rms_eps: as_f64(&tc, "rms_norm_eps").unwrap_or(1e-6),
        rope: rope_of(&tc)?,
        layer_resident: lr,
        moe: moe_meta,
        gptoss: None,
        qwen4: None,
        graph: None,
        embed_stream: nl,
        lm_head_stream: if has_head { nl + 1 } else { nl },
        lossy,
        level: opt.level.clone(),
        precision: None,
        source: Source { repo: opt.repo.clone(), packer: format!("cube-pack {}", env!("CARGO_PKG_VERSION")), converted_from: None },
        tensors,
    };
    ensure!(resident.len() == meta.resident_len(), "resident tensors: {} values, layout needs {}", resident.len(), meta.resident_len());
    let m = Manifest { flags: 0, meta, streams: sinfo, resident, rope_inv: vec![], files: copy_files(model), data: None };
    m.write(&out.join(MANIFEST))?;
    Ok(Report { streams: total, raw, stored, lossy, arch: m.meta.arch })
}

/// YaRN inverse frequencies and attention factor, computed in f32 the way transformers does.
pub fn yarn(tc: &Value, head_dim: usize) -> Result<(Vec<f32>, f64)> {
    let rp = tc.get("rope_scaling").filter(|x| x.is_object()).or_else(|| tc.get("rope_parameters").filter(|x| x.is_object())).context("no rope_scaling")?;
    let base = as_f64(tc, "rope_theta").or_else(|| as_f64(rp, "rope_theta")).context("rope_theta")?;
    let factor = as_f64(rp, "factor").context("factor")?;
    let orig = as_f64(rp, "original_max_position_embeddings").context("original_max_position_embeddings")?;
    let get_mscale = |s: f64, m: f64| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
    let att = match as_f64(rp, "attention_factor") {
        Some(a) => a,
        None => match (as_f64(rp, "mscale"), as_f64(rp, "mscale_all_dim")) {
            (Some(m), Some(ma)) if m != 0.0 && ma != 0.0 => get_mscale(factor, m) / get_mscale(factor, ma),
            _ => get_mscale(factor, 1.0),
        },
    };
    let bf = as_f64(rp, "beta_fast").filter(|x| *x != 0.0).unwrap_or(32.0);
    let bs = as_f64(rp, "beta_slow").filter(|x| *x != 0.0).unwrap_or(1.0);
    let dim = head_dim;
    let corr = |rot: f64| (dim as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
    let truncate = rp.get("truncate").and_then(|x| x.as_bool()).unwrap_or(true);
    let (mut low, mut high) = (corr(bf), corr(bs));
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    let (low, mut high) = (low.max(0.0), high.min(dim as f64 - 1.0));
    if low == high {
        high += 0.001;
    }
    let half = dim / 2;
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        let e = (2 * i) as f32 / dim as f32;
        let pos = (base as f32).powf(e);
        let ext = 1.0f32 / pos;
        let itp = 1.0f32 / (factor as f32 * pos);
        let ramp = ((i as f32 - low as f32) / ((high - low) as f32)).clamp(0.0, 1.0);
        let ef = 1.0f32 - ramp;
        inv.push(itp * (1.0f32 - ef) + ext * ef);
    }
    Ok((inv, att))
}

/// Pack an OpenAI gpt-oss checkpoint (bf16 attention/router/embeddings huffman4, MXFP4 experts as MXF2 or MXF4).
fn pack_gptoss(ck: &Checkpoint, out: &Path, opt: &Options, log: &dyn Fn(&str)) -> Result<Report> {
    ensure!(opt.level.is_none(), "size levels are not available for gpt-oss yet (its experts are already MXFP4, 4.25 bits per weight)");
    std::fs::create_dir_all(out)?;
    let c = &ck.config;
    let g = |k: &str| as_usize(c, k).with_context(|| format!("config: {k}"));
    let (nl, ne, k) = (g("num_hidden_layers")?, g("num_local_experts")?, g("num_experts_per_tok")?);
    let (hid, nh, nkv, hd, inter) = (g("hidden_size")?, g("num_attention_heads")?, g("num_key_value_heads")?, g("head_dim")?, g("intermediate_size")?);
    let mut w = Writer::new(&out.join(cube_vault::DATA))?;
    let mut resident: Vec<f32> = Vec::new();
    // NVFP4 / FP8 releases: the tensor table lets verify-source compare every matrix with the release
    let lowbit = ck.tensors.values().any(|t| ck.is_lowbit(t));
    let mut tensors: Vec<TensorRef> = Vec::new();
    let mut lossy = false;
    let cstore = if opt.codec == Codec::Huff4 { "huff4" } else { "rans4" };
    let tref = |t: &TensorInfo, store: &str, si: usize, sub: usize, part: Option<[usize; 3]>| TensorRef {
        name: t.name.clone(),
        shape: t.shape.clone(),
        src_dtype: t.dtype.clone(),
        store: store.into(),
        stream: Some(si),
        sub: Some(sub),
        resident: None,
        alias_of: None,
        quant: None,
        part,
    };
    // a whole matrix: as released (NVFP4 / FP8) or bf16 in the weight codec (F16 / F32 only with `convert`: lossy)
    let huff = |name: &str| -> Result<(Vec<u8>, u64)> {
        let t = ck.get(name)?;
        let (r, cc) = t.matrix();
        if ck.is_lowbit(t) {
            return Ok((ck.lowbit_blob(t, 0, r)?, 2 * t.numel() as u64));
        }
        ensure!(t.dtype == "BF16" || opt.convert, "{name} is {}, expected BF16 (convert: round it to bf16, lossy)", t.dtype);
        Ok((encode(&ck.bf16_bits(t, opt.convert)?, r, cc, opt.codec)?, 2 * t.numel() as u64))
    };
    let store_of = |t: &TensorInfo| if ck.is_lowbit(t) { ck.lowbit_store(t) } else { cstore };
    for l in 0..nl {
        let p = format!("model.layers.{l}.");
        let names: Vec<String> = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.router"].iter().map(|m| format!("{p}{m}.weight")).collect();
        let parts: Vec<(Vec<u8>, u64)> = names.par_iter().map(|n| huff(n)).collect::<Result<_>>()?;
        for (k, n) in names.iter().enumerate() {
            let t = ck.get(n)?;
            lossy |= t.dtype != "BF16" && !ck.is_lowbit(t);
            tensors.push(tref(t, store_of(t), w.streams.len(), k, None));
        }
        let raw = parts.iter().map(|x| x.1).sum();
        w.put(&parts.into_iter().map(|x| x.0).collect::<Vec<_>>(), raw, Role::Layer, Some(l), None)?;
        for n in ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias", "self_attn.o_proj.bias", "self_attn.sinks", "mlp.router.bias"] {
            resident.extend(ck.f32(ck.get(&format!("{p}{n}"))?)?);
        }
        log(&format!("layer streams {}/{nl}", l + 1));
    }
    // tied checkpoints (tie_word_embeddings, no lm_head tensor) use the embedding as the output layer
    let tie = c.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false);
    let has_head = ck.tensors.contains_key("lm_head.weight");
    ensure!(has_head || tie, "no lm_head.weight and tie_word_embeddings is not set");
    let mut outs = vec![("model.embed_tokens.weight", Role::Embed)];
    if has_head {
        outs.push(("lm_head.weight", Role::LmHead));
    } else {
        log("tie_word_embeddings: no lm_head.weight, the embedding is the output layer");
    }
    for (n, role) in outs {
        let t = ck.get(n)?;
        lossy |= t.dtype != "BF16" && !ck.is_lowbit(t);
        tensors.push(tref(t, store_of(t), w.streams.len(), 0, None));
        let (b, r) = huff(n)?;
        w.put(&[b], r, role, None, None)?;
    }
    let e0 = w.streams.len();
    // experts as released (MXFP4: *_blocks / *_scales, U8) or dequantized (bf16 gate_up_proj [E, hid, 2*inter] and
    // down_proj [E, inter, hid]); bf16 matrices are stored transposed to output-major, like the MXFP4 blocks
    let gu0 = ck.tensors.get("model.layers.0.mlp.experts.gate_up_proj");
    let nvf_experts = gu0.map_or(false, |t| t.dtype == "NVFP4");
    let bf16_experts = !ck.tensors.contains_key("model.layers.0.mlp.experts.gate_up_proj_blocks") && gu0.is_some() && !nvf_experts;
    if bf16_experts {
        log("gpt-oss experts are bf16 (dequantized checkpoint): stored losslessly with the weight codec");
    }
    if nvf_experts {
        log("gpt-oss experts are NVFP4: stored as released (FP4 codes, FP8 block scales, per-tensor scale)");
    }
    for l in 0..nl {
        let p = format!("model.layers.{l}.mlp.experts.");
        let t = |s: &str| ck.get(&format!("{p}{s}"));
        if nvf_experts {
            // stacked NVFP4 gate_up_proj [E, 2I, H] (rows interleaved gate/up, as the bf16 layout's columns) and
            // down_proj [E, H, I], output-major; expert e = rows e*out..(e+1)*out of each stack
            let (gu, gbi, dn, dbi) = (t("gate_up_proj")?, t("gate_up_proj_bias")?, t("down_proj")?, t("down_proj_bias")?);
            ensure!(gu.dtype == "NVFP4" && dn.dtype == "NVFP4", "NVFP4 experts expected, found {} / {}", gu.dtype, dn.dtype);
            ensure!(gu.shape == [ne, 2 * inter, hid] && dn.shape == [ne, hid, inter], "NVFP4 expert shapes {:?} / {:?}, expected [{ne}, {}, {hid}] / [{ne}, {hid}, {inter}]", gu.shape, dn.shape, 2 * inter);
            let (gbias, dbias) = (ck.f32(gbi)?, ck.f32(dbi)?);
            let per = |e: usize| -> Result<(Vec<Vec<u8>>, u64)> {
                let subs = vec![
                    ck.lowbit_blob(gu, e * 2 * inter, 2 * inter)?,
                    mxf::f32_blob(&gbias[e * 2 * inter..(e + 1) * 2 * inter]),
                    ck.lowbit_blob(dn, e * hid, hid)?,
                    mxf::f32_blob(&dbias[e * hid..(e + 1) * hid]),
                ];
                Ok((subs, (2 * 2 * 2 * inter * hid) as u64))
            };
            let all: Vec<(Vec<Vec<u8>>, u64)> = (0..ne).into_par_iter().map(per).collect::<Result<_>>()?;
            for (e, (subs, raw)) in all.into_iter().enumerate() {
                tensors.push(tref(gu, "nvf4", w.streams.len(), 0, Some([e, 0, 2 * inter])));
                tensors.push(tref(dn, "nvf4", w.streams.len(), 2, Some([e, 0, hid])));
                w.put(&subs, raw, Role::Expert, Some(l), Some(e))?;
            }
            log(&format!("expert layers {}/{nl}", l + 1));
            continue;
        }
        if bf16_experts {
            let (gu, gbi, dn, dbi) = (t("gate_up_proj")?, t("gate_up_proj_bias")?, t("down_proj")?, t("down_proj_bias")?);
            ensure!(gu.dtype == "BF16" && dn.dtype == "BF16", "bf16 expert tensors expected, found {} / {}", gu.dtype, dn.dtype);
            ensure!(gu.shape == [ne, hid, 2 * inter] && dn.shape == [ne, inter, hid], "expert shapes {:?} / {:?}, expected [{ne}, {hid}, {}] / [{ne}, {inter}, {hid}]", gu.shape, dn.shape, 2 * inter);
            let (guv, dnv) = (ck.bf16_bits(gu, false)?, ck.bf16_bits(dn, false)?);
            let (gbias, dbias) = (ck.f32(gbi)?, ck.f32(dbi)?);
            let tr = |src: &[u16], r: usize, cc: usize| -> Vec<u16> {
                // src is r x cc row-major; out is cc x r
                let mut o = vec![0u16; r * cc];
                for i in 0..r {
                    for j in 0..cc {
                        o[j * r + i] = src[i * cc + j];
                    }
                }
                o
            };
            let per = |e: usize| -> Result<(Vec<Vec<u8>>, u64)> {
                let g = tr(&guv[e * hid * 2 * inter..(e + 1) * hid * 2 * inter], hid, 2 * inter);
                let d = tr(&dnv[e * inter * hid..(e + 1) * inter * hid], inter, hid);
                let subs = vec![
                    encode(&g, 2 * inter, hid, opt.codec)?,
                    mxf::f32_blob(&gbias[e * 2 * inter..(e + 1) * 2 * inter]),
                    encode(&d, hid, inter, opt.codec)?,
                    mxf::f32_blob(&dbias[e * hid..(e + 1) * hid]),
                ];
                Ok((subs, (2 * (g.len() + d.len())) as u64))
            };
            let all: Vec<(Vec<Vec<u8>>, u64)> = (0..ne).into_par_iter().map(per).collect::<Result<_>>()?;
            for (e, (subs, raw)) in all.into_iter().enumerate() {
                w.put(&subs, raw, Role::Expert, Some(l), Some(e))?;
            }
            log(&format!("expert layers {}/{nl}", l + 1));
            continue;
        }
        let (gb, gs, gbi, db, ds, dbi) = (t("gate_up_proj_blocks")?, t("gate_up_proj_scales")?, t("gate_up_proj_bias")?, t("down_proj_blocks")?, t("down_proj_scales")?, t("down_proj_bias")?);
        ensure!(gb.dtype == "U8" && gs.dtype == "U8" && db.dtype == "U8" && ds.dtype == "U8", "expert tensors are not MXFP4 (U8 blocks/scales)");
        let (gbv, gsv, dbv, dsv) = (ck.bytes(gb), ck.bytes(gs), ck.bytes(db), ck.bytes(ds));
        let (gbias, dbias) = (ck.f32(gbi)?, ck.f32(dbi)?);
        let (grow, gnb) = (gs.shape[1], gs.shape[2]);
        let (drow, dnb) = (ds.shape[1], ds.shape[2]);
        let per = |e: usize| -> Result<(Vec<Vec<u8>>, u64)> {
            let gbl = &gbv[e * grow * gnb * 16..(e + 1) * grow * gnb * 16];
            let gsc = &gsv[e * grow * gnb..(e + 1) * grow * gnb];
            let dbl = &dbv[e * drow * dnb * 16..(e + 1) * drow * dnb * 16];
            let dsc = &dsv[e * drow * dnb..(e + 1) * drow * dnb];
            let mx = |b: &[u8], s: &[u8], r: usize, nb: usize| -> Result<Vec<u8>> {
                if opt.mxf2 { mxf::mxf2_blob(b, s, r, nb) } else { Ok(mxf::mxf4_blob(b, s, r, nb)) }
            };
            let gl = gbias.len() / ne;
            let dl = dbias.len() / ne;
            let subs = vec![
                mx(gbl, gsc, grow, gnb)?,
                mxf::f32_blob(&gbias[e * gl..(e + 1) * gl]),
                mx(dbl, dsc, drow, dnb)?,
                mxf::f32_blob(&dbias[e * dl..(e + 1) * dl]),
            ];
            Ok((subs, (gbl.len() + gsc.len() + dbl.len() + dsc.len()) as u64))
        };
        let all: Vec<(Vec<Vec<u8>>, u64)> = (0..ne).into_par_iter().map(per).collect::<Result<_>>()?;
        for (e, (subs, raw)) in all.into_iter().enumerate() {
            w.put(&subs, raw, Role::Expert, Some(l), Some(e))?;
        }
        log(&format!("expert layers {}/{nl}", l + 1));
    }
    resident.extend(ck.f32(ck.get("model.norm.weight")?)?);
    let (rope_inv, ascale) = yarn(c, hd)?;
    let ls: Vec<u8> = match c.get("layer_types").and_then(|x| x.as_array()) {
        Some(a) => a.iter().map(|x| u8::from(x.as_str() == Some("sliding_attention"))).collect(),
        None => vec![0; nl],
    };
    let mut eos = ids_of(c.get("eos_token_id"));
    if let Ok(b) = std::fs::read(ck.dir.join("generation_config.json")) {
        let gc: Value = serde_json::from_slice(&b)?;
        if gc.get("eos_token_id").is_some() {
            eos = ids_of(gc.get("eos_token_id"));
        }
    }
    let lres = 2 * hid + nh * hd + 2 * nkv * hd + hid + nh + ne;
    let bo = 2 * hid + nh * hd + 2 * nkv * hd;
    let (sinfo, raw, stored) = w.finish()?;
    let meta = ModelMeta {
        format: 8,
        arch: Arch::Gptoss,
        codec: opt.codec,
        hidden: hid,
        inter,
        layers: nl,
        heads: nh,
        kv_heads: nkv,
        head_dim: hd,
        vocab: g("vocab_size")?,
        tie_embeddings: !has_head,
        eos,
        rms_eps: as_f64(c, "rms_norm_eps").unwrap_or(1e-5),
        rope: Rope::Table { scale: ascale },
        layer_resident: LayerResident {
            len: lres,
            ln_in: 0,
            ln_post: hid,
            bq: Some(2 * hid),
            bk: Some(2 * hid + nh * hd),
            bv: Some(2 * hid + nh * hd + nkv * hd),
            bo: Some(bo),
            sinks: Some(bo + hid),
            router_bias: Some(bo + hid + nh),
            ..Default::default()
        },
        moe: Some(Moe { experts: ne, top_k: k, inter, norm_topk: false, expert_stream0: e0, dense_layers: vec![] }),
        gptoss: Some(Gptoss {
            sliding_window: as_usize(c, "sliding_window").unwrap_or(0),
            layer_sliding: ls,
            swiglu_limit: as_f64(c, "swiglu_limit").unwrap_or(7.0),
            swiglu_alpha: 1.702,
            bf16_experts,
        }),
        qwen4: None,
        graph: None,
        embed_stream: nl,
        lm_head_stream: if has_head { nl + 1 } else { nl },
        lossy,
        level: None,
        precision: None,
        source: Source { repo: opt.repo.clone(), packer: format!("cube-pack {}", env!("CARGO_PKG_VERSION")), converted_from: None },
        tensors: if lowbit { tensors } else { vec![] },
    };
    ensure!(resident.len() == meta.resident_len(), "gpt-oss resident: {} values, layout needs {}", resident.len(), meta.resident_len());
    let m = Manifest { flags: 0, meta, streams: sinfo, resident, rope_inv, files: copy_files(&ck.dir), data: None };
    m.write(&out.join(MANIFEST))?;
    Ok(Report { streams: m.streams.len(), raw, stored, lossy, arch: Arch::Gptoss })
}

/// Compare every tensor of a vault with the source checkpoint (decoded bits vs source bits; resident f32 vs source).
pub fn verify_against_source(vault: &cube_vault::Vault, model: &Path) -> Result<(usize, usize)> {
    verify_against_source_with(vault, model, &|_: &str| {})
}

/// `verify_against_source` with progress lines. Each stream is read once for all the tensors it holds (a Qwen4 expert
/// stream holds three), streams in parallel.
pub fn verify_against_source_with(vault: &cube_vault::Vault, model: &Path, log: &(dyn Fn(&str) + Sync)) -> Result<(usize, usize)> {
    let ck = Checkpoint::open(model)?;
    let m = vault.meta();
    ensure!(!m.tensors.is_empty(), "this vault has no tensor table");
    let bad = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let last = std::sync::Mutex::new(std::time::Instant::now());
    let total = m.tensors.len();
    // the stream a tensor's bytes are in (an alias: its target's), None for residents / meta
    let stream_of = |t: &TensorRef| -> Option<usize> {
        if t.store == "alias" {
            m.tensors.iter().find(|x| Some(&x.name) == t.alias_of.as_ref()).and_then(|x| x.stream)
        } else {
            t.stream
        }
    };
    let mut groups: BTreeMap<Option<usize>, Vec<&TensorRef>> = BTreeMap::new();
    for t in &m.tensors {
        groups.entry(stream_of(t)).or_default().push(t);
    }
    let groups: Vec<(Option<usize>, Vec<&TensorRef>)> = groups.into_iter().collect();
    groups.par_iter().try_for_each(|(si, ts)| -> Result<()> {
        let buf = match si {
            Some(i) => Some(vault.read_stream(*i)?),
            None => None,
        };
        for t in ts {
            check_one(vault, m, &ck, t, buf.as_deref(), &bad)?;
        }
        let d = done.fetch_add(ts.len(), std::sync::atomic::Ordering::Relaxed) + ts.len();
        let mut l = last.lock().unwrap();
        if l.elapsed().as_secs_f64() > 5.0 {
            *l = std::time::Instant::now();
            log(&format!("verify-source: {d}/{total} tensors"));
        }
        Ok(())
    })?;
    Ok((total, bad.into_inner()))
}

fn check_one(vault: &cube_vault::Vault, m: &ModelMeta, ck: &Checkpoint, t: &TensorRef, buf: Option<&[u8]>, bad: &std::sync::atomic::AtomicUsize) -> Result<()> {
    {
        // a row slice of a fused release tensor (mlx-lm's merged mix down + block inject) names its source in alias_of
        let src_name = if t.store != "alias" { t.alias_of.as_deref().unwrap_or(&t.name) } else { &t.name };
        let src = ck.get(src_name)?;
        let ok = match t.store.as_str() {
            "resident" => {
                let (o, n) = t.resident.context("resident offset")?;
                ck.f32(src)?.iter().map(|x| x.to_bits()).eq(vault.resident()[o..o + n].iter().map(|x| x.to_bits()))
            }
            "meta" => {
                // Qwen4 n-gram int64 buffers
                let q = m.qwen4.as_ref().context("int64 tensor in a non-Qwen4 vault")?;
                let p = q.ple.iter().find(|p| t.name.starts_with(&format!("{}layers.{}.", q.prefix, p.layer))).context("no PLE layer for it")?;
                let want = ck.i64s(src)?;
                if t.name.ends_with("layer_multipliers") {
                    want == p.multipliers
                } else if t.name.ends_with("ngram_heads_vocab_sizes") {
                    want == p.vocab_sizes
                } else if t.name.ends_with("ngram_heads_offsets") {
                    want == p.offsets
                } else {
                    false
                }
            }
            "mlxa" => {
                // MLX affine (as released): codes, scales and biases byte for byte
                let mx = crate::mlx::Mlx::new(ck);
                let q = mx.qmat(src_name)?;
                let subs = stream::sub_blobs(buf.context("stream")?)?;
                let m = cube_vault::mlxa::MlxA::parse(subs[t.sub.context("sub")?])?;
                let (r0, n) = match t.part {
                    Some([e, a, b]) => (e * mx.shape(src)?[1] + a, b - a),
                    None => (0, q.rows),
                };
                let (c, s, z) = mx.parts(&q, r0, n)?;
                m.bits == q.bits && m.gs == q.gs && m.cols == q.cols && m.rows == n && m.parts() == (c, s, z)
            }
            "table" if cube_vault::mlxa::is_mlxa(stream::sub_blobs(buf.context("stream")?)?[0]) => {
                // MLX n-gram table shard: its blocks' bytes in order = the release's
                let mx = crate::mlx::Mlx::new(ck);
                let q = mx.qmat(&t.name)?;
                let (mut c, mut s, mut z) = (Vec::new(), Vec::new(), Vec::new());
                let mut rows = 0;
                for b in stream::sub_blobs(buf.context("stream")?)? {
                    let m = cube_vault::mlxa::MlxA::parse(b)?;
                    let (a, bb, cc) = m.parts();
                    c.extend_from_slice(a);
                    s.extend_from_slice(bb);
                    z.extend_from_slice(cc);
                    rows += m.rows;
                }
                let (wc, ws, wz) = mx.parts(&q, 0, q.rows)?;
                rows == q.rows && c == wc && s == ws && z == wz
            }
            "table" if cube_vault::fp8::is_f8(stream::sub_blobs(buf.context("stream")?)?[0]) => {
                // FP8 n-gram table shard: its blocks' codes in order = the release's, each with the release's scale
                let p = ck.nvf.f8.get(&t.name).context("not an FP8 tensor")?;
                let want_s = p.scale.as_ref().map_or(vec![], |x| ck.bytes(x).to_vec());
                let mut c = Vec::new();
                let mut ok = true;
                for b in stream::sub_blobs(buf.context("stream")?)? {
                    let f = cube_vault::fp8::F8::parse(b)?;
                    let (a, sc) = f.parts();
                    ok &= f.cols == p.cols && f.mode == p.mode && f.s_dtype == p.s_dtype && (p.mode != 1 || sc == &want_s[..]);
                    c.extend_from_slice(a);
                }
                ok && p.mode != 2 && c == ck.bytes(src)
            }
            "nvf4" | "fp8" => {
                // as released: codes, block scales and per-tensor scale (NVFP4) / codes and scale (FP8) byte for byte
                let subs = stream::sub_blobs(buf.context("stream")?)?;
                let blob = subs[t.sub.context("sub")?];
                let k = src.shape.len();
                let (r0, n) = match t.part {
                    Some([e, a, b]) => (e * src.shape[k.saturating_sub(2)] + a, b - a),
                    None => (0, src.shape[..k - 1].iter().product()),
                };
                if t.store == "fp8" {
                    // a sub-blob slice runs on to the next 64-byte boundary: compare what the headers describe
                    let want = ck.lowbit_blob(src, r0, n)?;
                    let (a, b) = (cube_vault::fp8::F8::parse(blob)?, cube_vault::fp8::F8::parse(&want)?);
                    (a.rows, a.cols, a.mode, a.s_dtype) == (b.rows, b.cols, b.mode, b.s_dtype) && a.parts() == b.parts()
                } else {
                    let v = cube_vault::nvf4::Nvf4::parse(blob)?;
                    let (c, sc, g, p) = ck.nvf4_parts(&src.name, r0, n)?;
                    let (vc, vs, vg) = v.parts();
                    v.rows == n && v.cols == p.inn && v.kind == p.kind && vc == &c[..] && vs == &sc[..] && vg == g
                }
            }
            "table" => {
                // Qwen4 n-gram table shard: its blocks in order
                let mut dec = Vec::with_capacity(src.numel());
                for b in stream::sub_blobs(buf.context("stream")?)? {
                    dec.extend(huff4::Huff4::parse(b)?.decode_bits());
                }
                dec == ck.bf16_bits(src, false)?
            }
            "huff4" | "rans4" | "alias" | "q8" | "q6" | "q5" | "q4" => {
                let tr = if t.store == "alias" { m.tensors.iter().find(|x| Some(&x.name) == t.alias_of.as_ref()).context("alias target")? } else { t };
                let subs = stream::sub_blobs(buf.context("stream")?)?;
                let blob = subs[tr.sub.context("sub")?];
                let want = match t.part {
                    // rows r0..r1 of [e] of a 3-D source tensor, or of a 2-D one (e = 0)
                    Some([e, r0, r1]) => {
                        let (per_e, cols) = if src.shape.len() == 3 { (src.shape[1], src.shape[2]) } else { (src.shape[0], src.shape[1]) };
                        ck.bf16_range(src, (e * per_e + r0) * cols, (r1 - r0) * cols)?
                    }
                    None => ck.bf16_bits(src, true)?,
                };
                if cube_vault::quant::is_quant(blob) {
                    // lossy: every weight within half its group's scale of the source
                    let q = cube_vault::quant::Quant::parse(blob)?;
                    let dec = q.decode();
                    want.len() == dec.len()
                        && (0..dec.len()).all(|i| {
                            let w = f32::from_bits((want[i] as u32) << 16) as f64;
                            (w - dec[i] as f64).abs() <= q.scale(i / q.cols, (i % q.cols) / cube_vault::quant::GROUP) as f64 / 2.0
                        })
                } else {
                    let dec = if m.codec == Codec::Huff4 { huff4::Huff4::parse(blob)?.decode_bits() } else { rans4::Rans4::parse(blob)?.decode_bits() };
                    dec == want
                }
            }
            _ => true,
        };
        if !ok {
            eprintln!("MISMATCH {}", t.name);
            bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Make a size-level vault from a lossless one (`cube level`): every huff4/rans4 matrix is decoded (bit-exact = the
/// source checkpoint) and quantized with the level policy of `pack --level`; routers, MXFP4 blobs, biases, residents and
/// all files are carried over. The bound is checked for every weight against the decoded source bits.
pub fn relevel(src: &Path, out: &Path, level: &str, log: &dyn Fn(&str)) -> Result<Report> {
    let v = cube_vault::Vault::open(src)?;
    let m = v.meta().clone();
    ensure!(m.level.is_none() && !m.lossy, "{} is not a lossless vault (level {:?}, lossy {})", src.display(), m.level, m.lossy);
    ensure!(m.arch != Arch::Gptoss, "size levels are not available for gpt-oss yet (its experts are already MXFP4, 4.25 bits per weight)");
    ensure!(!m.tensors.is_empty(), "this vault has no tensor table (packed before v8 kept one): re-pack it from the checkpoint");
    let bits = cube_vault::quant::level_bits(level)?;
    std::fs::create_dir_all(out)?;
    // (stream, sub) -> index in the tensor table
    let mut at: HashMap<(usize, usize), usize> = HashMap::new();
    for (i, t) in m.tensors.iter().enumerate() {
        if let (Some(s), Some(k)) = (t.stream, t.sub) {
            at.insert((s, k), i);
        }
    }
    let layer_re = Regex::new(r"^.*?(layers|h|blocks)\.\d+\.(?P<rest>.+)$")?;
    let mut tensors = m.tensors.clone();
    let mut w = Writer::new(&out.join(cube_vault::DATA))?;
    let n = v.n_streams();
    for i in 0..n {
        let info = v.manifest.streams[i].clone();
        let buf = v.read_stream_checked(i)?;
        let subs = stream::sub_blobs(&buf)?;
        let kind = match info.role {
            Role::Embed => "embed",
            Role::LmHead => "lm_head",
            Role::Expert => "expert",
            Role::Layer => "layer",
            Role::Extra => "extra",
        };
        let enc: Vec<(Vec<u8>, Option<(usize, QuantRef)>)> = subs
            .par_iter()
            .enumerate()
            .map(|(k, b)| -> Result<(Vec<u8>, Option<(usize, QuantRef)>)> {
                let ti = at.get(&(i, k)).copied();
                let lossless_blob = matches!(b.get(0..4), Some(x) if x != b"MXF4" && x != b"MXF2" && x != b"F32 " && x != cube_vault::quant::MAGIC);
                ensure!(ti.is_some() || !lossless_blob, "stream {i} sub-blob {k}: not in the vault's tensor table, refusing to guess what it is");
                let stem = ti.and_then(|ti| layer_re.captures(&m.tensors[ti].name).map(|c| stem(&c["rest"])));
                let lossless = matches!(b.get(0..4), Some(x) if x != b"MXF4" && x != b"MXF2" && x != b"F32 " && x != cube_vault::quant::MAGIC);
                let qb = if lossless { level_bits_for(Some(bits), kind, stem.as_deref()) } else { None };
                match qb {
                    Some(qbits) => {
                        let (wbits, r, c) = match m.codec {
                            Codec::Huff4 => {
                                let h = huff4::Huff4::parse(b)?;
                                (h.decode_bits(), h.rows, h.cols)
                            }
                            Codec::Rans4 => {
                                let x = rans4::Rans4::parse(b)?;
                                (x.decode_bits(), x.rows, x.cols)
                            }
                        };
                        let (blob, st) = cube_vault::quant::encode(&wbits, r, c, qbits)?;
                        let qr = QuantRef { bits: qbits, group: cube_vault::quant::GROUP, max_abs_err: st.max_abs_err, max_err_over_bound: st.max_err_over_bound, rel_rmse: st.rel_rmse };
                        Ok((blob, ti.map(|t| (t, qr))))
                    }
                    None => Ok((b.to_vec(), None)),
                }
            })
            .collect::<Result<_>>()?;
        let mut blobs = Vec::with_capacity(enc.len());
        for (blob, q) in enc {
            if let Some((ti, qr)) = q {
                tensors[ti].store = format!("q{}", qr.bits);
                tensors[ti].quant = Some(qr);
            }
            blobs.push(blob);
        }
        w.put(&blobs, info.e.raw, info.role, (info.layer != u32::MAX).then_some(info.layer as usize), (info.expert != u32::MAX).then_some(info.expert as usize))?;
        log(&format!("stream {}/{n}", i + 1));
    }
    let (sinfo, raw, stored) = w.finish()?;
    ensure!(tensors.iter().any(|t| t.quant.is_some()), "no matrix was quantized: nothing to make a level of");
    let mut meta = m.clone();
    meta.lossy = true;
    meta.level = Some(level.to_string());
    meta.precision = None;
    meta.tensors = tensors;
    let files: Vec<([u8; 4], Vec<u8>)> = v.manifest.files.clone();
    let man = Manifest { flags: 0, meta, streams: sinfo, resident: v.manifest.resident.clone(), rope_inv: v.manifest.rope_inv.clone(), files, data: None };
    man.write(&out.join(MANIFEST))?;
    Ok(Report { streams: man.streams.len(), raw, stored, lossy: true, arch: m.arch })
}
