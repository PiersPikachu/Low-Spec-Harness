//! Pack a checkpoint described by an architecture file (`cube_vault::arch`) into a v8 vault, by tensor name:
//! - one stream per layer: every 2-D tensor of the layer (its prefix in `tensors.layer`), sorted by name;
//! - the embedding, then the output layer unless it is tied (or byte-identical) to the embedding;
//! - vectors (norms, biases) in `RESI`, f32.
//! Tensors of the checkpoint that no op uses, and tensors an op needs that the checkpoint lacks, stop the packer with
//! the list (the blocks the architecture file is missing). `ignore` (name prefixes) lists parts left out on purpose.

use crate::safetensors::{Checkpoint, TensorInfo};
use crate::*;
use cube_vault::arch::{truthy, Arch, Env};
use cube_vault::meta::Arch as Arch8;
use serde_json::Map;

/// The fields of an op that name checkpoint tensors (other fields name buffers: `add`'s `b` is a buffer).
fn tensor_fields(op: &Map<String, Value>) -> &'static [&'static str] {
    match op.get("op").and_then(|x| x.as_str()) {
        Some("norm") | Some("linear") => &["w", "b"],
        Some("moe") => &["router", "router_b"],
        _ => &[],
    }
}

/// The experts of a `moe` op in layer `pre`: per expert (gate, up, down) as (name, part) - part = Some([e, r0, r1])
/// for rows of a fused 3-D tensor (gate_up [E, 2I, H] split in two, down [E, H, I]).
pub fn expert_names(env: &Env, op: &Map<String, Value>, pre: &str, ck_shape: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<Vec<[(String, Option<[usize; 3]>); 3]>> {
    let ne = env.usize(op, "experts", None)?;
    let s = |k: &str| op.get(k).and_then(|x| x.as_str()).map(|t| full_name(pre, t));
    if let Some(gu) = s("gate_up") {
        let dn = s("down").context("moe: fused `gate_up` needs `down`")?;
        let sh = ck_shape(&gu).with_context(|| format!("{gu} is not in the checkpoint"))?;
        ensure!(sh.len() == 3 && sh[0] == ne && sh[1] % 2 == 0, "{gu}: shape {sh:?}, expected [{ne}, 2 x inter, hidden]");
        let (i2, h) = (sh[1], sh[2]);
        let dsh = ck_shape(&dn).with_context(|| format!("{dn} is not in the checkpoint"))?;
        ensure!(dsh == [ne, h, i2 / 2], "{dn}: shape {dsh:?}, expected [{ne}, {h}, {}]", i2 / 2);
        return Ok((0..ne).map(|e| [(gu.clone(), Some([e, 0, i2 / 2])), (gu.clone(), Some([e, i2 / 2, i2])), (dn.clone(), Some([e, 0, h]))]).collect());
    }
    let (g, u, d) = (s("gate").context("moe: no `gate`")?, s("up").context("moe: no `up`")?, s("down").context("moe: no `down`")?);
    Ok((0..ne).map(|e| {
        let f = |t: &str| (t.replace("{e}", &e.to_string()), None);
        [f(&g), f(&u), f(&d)]
    }).collect())
}

/// the layer's `moe` op, if it has one (after `when`)
fn moe_op(arch: &Arch, le: &Env) -> Result<Option<Map<String, Value>>> {
    let mut found = None;
    for op in arch.ops("layer") {
        if op.get("op").and_then(|x| x.as_str()) == Some("moe") && (!op.contains_key("when") || truthy(&le.field(&op, "when", None)?)) {
            ensure!(found.is_none(), "one moe op per layer");
            found = Some(op);
        }
    }
    Ok(found)
}

/// What an architecture file and a checkpoint disagree on: (tensors no op uses, tensors ops need that are missing).
pub fn check(arch: &Arch, names: &[String], config: &Value) -> Result<(Vec<String>, Vec<String>)> {
    check_with_shapes(arch, names, config, &|_| None)
}

pub fn check_with_shapes(arch: &Arch, names: &[String], config: &Value, shape: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<(Vec<String>, Vec<String>)> {
    let env = arch.env(config)?;
    let nl = env.num_of("L")? as usize;
    let lp = arch.tensor("layer").context("tensors.layer missing")?;
    let have: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
    let mut used: HashSet<String> = HashSet::new();
    let mut missing = vec![];
    for n in ["embed", "head", "head_bias"] {
        if let Some(t) = arch.tensor(n) {
            used.insert(t);
        }
    }
    let mut want = |name: String, optional: bool, missing: &mut Vec<String>| {
        if have.contains(name.as_str()) {
            used.insert(name);
        } else if !optional {
            missing.push(name);
        }
    };
    for l in 0..nl {
        let le = env.with_layer(l);
        let pre = lp.replace("{l}", &l.to_string());
        for op in arch.ops("layer") {
            if op.contains_key("when") && !truthy(&le.field(&op, "when", None)?) {
                continue;
            }
            for f in tensor_fields(&op) {
                if let Some(t) = op.get(*f).and_then(|x| x.as_str()) {
                    let (t, opt) = t.strip_suffix('?').map_or((t, false), |x| (x, true));
                    want(full_name(&pre, t), opt, &mut missing);
                }
            }
            if op.get("op").and_then(|x| x.as_str()) == Some("moe") {
                match expert_names(&le, &op, &pre, shape) {
                    Ok(ex) => {
                        for e in ex {
                            for (n, _) in e {
                                want(n, false, &mut missing);
                            }
                        }
                    }
                    Err(err) => missing.push(format!("(layer {l} experts: {err:#})")),
                }
            }
        }
    }
    for op in arch.ops("final") {
        for f in tensor_fields(&op) {
            if let Some(t) = op.get(*f).and_then(|x| x.as_str()) {
                let (t, opt) = t.strip_suffix('?').map_or((t, false), |x| (x, true));
                want(full_name("", t), opt, &mut missing);
            }
        }
    }
    let ignore: Vec<String> = arch.json.get("ignore").and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect());
    let mut unused: Vec<String> = names.iter().filter(|n| !used.contains(*n) && !ignore.iter().any(|p| n.starts_with(p.as_str()))).cloned().collect();
    unused.sort();
    missing.sort();
    missing.dedup();
    Ok((unused, missing))
}

/// a tensor name in an op: relative to the layer prefix, or a full name after `/`
pub fn full_name(prefix: &str, t: &str) -> String {
    match t.strip_prefix('/') {
        Some(x) => x.to_string(),
        None => format!("{prefix}{t}"),
    }
}

pub fn pack_graph(ck: &Checkpoint, model: &Path, out: &Path, opt: &Options, arch: &Arch, text: &str, log: &dyn Fn(&str)) -> Result<Report> {
    ensure!(opt.level.is_none(), "size levels are not available for architecture-file models yet");
    let env: Env = arch.env(&ck.config)?;
    let us = |k: &str| -> Result<usize> {
        let x = env.num_of(k).with_context(|| format!("architecture {}: var {k}", arch.name))?;
        ensure!(x >= 0.0 && x.fract() == 0.0, "var {k} = {x}");
        Ok(x as usize)
    };
    let (hid, nl, heads, vocab) = (us("H")?, us("L")?, us("NH")?, us("V")?);
    let kv = us("NKV").unwrap_or(heads);
    let hd = us("HD").unwrap_or(hid / heads);
    let names: Vec<String> = ck.tensors.keys().cloned().collect();
    let shape = |n: &str| ck.tensors.get(n).map(|t| t.shape.clone());
    let (unused, missing) = check_with_shapes(arch, &names, &ck.config, &shape)?;
    if !unused.is_empty() || !missing.is_empty() {
        let show = |v: &[String]| v.iter().take(12).cloned().collect::<Vec<_>>().join(", ") + if v.len() > 12 { ", ..." } else { "" };
        bail!(
            "architecture {} does not describe this checkpoint:\n  tensors no op uses ({}): {}\n  tensors the ops need that are missing ({}): {}",
            arch.name,
            unused.len(),
            show(&unused),
            missing.len(),
            show(&missing)
        );
    }
    let lp = arch.tensor("layer").context("tensors.layer")?;
    let embed_name = arch.tensor("embed").context("tensors.embed")?;
    let head_name = arch.tensor("head").filter(|h| ck.tensors.contains_key(h));
    let tie_cfg = arch.json["tensors"].get("tie").and_then(|x| x.as_str()).map_or(Ok(false), |e| env.eval(e).map(|v| truthy(&v)))?;
    // the output layer: its own stream, or the embedding's (tied, or byte-identical)
    let mut aliases: Vec<(String, String)> = vec![];
    let head_own = match &head_name {
        Some(h) => {
            let (th, te) = (ck.get(h)?, ck.get(&embed_name)?);
            if th.shape == te.shape && th.dtype == te.dtype && ck.bytes(th) == ck.bytes(te) {
                log(&format!("{h} is byte-identical to {embed_name}; stored once"));
                aliases.push((h.clone(), embed_name.clone()));
                false
            } else {
                true
            }
        }
        None => {
            ensure!(tie_cfg, "no output layer tensor and the config does not tie it to the embedding");
            false
        }
    };

    std::fs::create_dir_all(out)?;
    let mut w = Writer::new(&out.join(cube_vault::DATA))?;
    let mut tensors: Vec<TensorRef> = vec![];
    let mut lossy = false;
    let cstore = match opt.codec {
        Codec::Huff4 => "huff4",
        Codec::Rans4 => "rans4",
    };
    let total_dense = nl + 1 + usize::from(head_own);
    let put = |w: &mut Writer, names: &[String], role: Role, layer: Option<usize>, si: usize, tensors: &mut Vec<TensorRef>, lossy: &mut bool| -> Result<()> {
        let infos: Vec<&TensorInfo> = names.iter().map(|n| ck.get(n)).collect::<Result<_>>()?;
        *lossy |= infos.iter().any(|t| t.dtype != "BF16" && !ck.is_lowbit(t));
        let blobs: Vec<Vec<u8>> = infos
            .par_iter()
            .map(|t| {
                let (r, c) = t.matrix();
                if ck.is_lowbit(t) {
                    return ck.lowbit_blob(t, 0, r);
                }
                encode(&ck.bf16_bits(t, opt.convert)?, r, c, opt.codec)
            })
            .collect::<Result<_>>()?;
        for (k, t) in infos.iter().enumerate() {
            let store = if ck.is_lowbit(t) { ck.lowbit_store(t) } else { cstore };
            tensors.push(TensorRef { name: t.name.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: store.into(), stream: Some(si), sub: Some(k), resident: None, alias_of: None, quant: None, part: None });
        }
        w.put(&blobs, infos.iter().map(|t| 2 * t.numel() as u64).sum(), role, layer, None)
    };
    let mut res_names: Vec<String> = vec![];
    // experts per layer (None: a dense layer)
    let mut experts: Vec<Option<Vec<[(String, Option<[usize; 3]>); 3]>>> = vec![];
    let mut moe_cfg: Option<(usize, usize, bool)> = None;
    for l in 0..nl {
        let le = env.with_layer(l);
        let pre = lp.replace("{l}", &l.to_string());
        let ex = match moe_op(arch, &le)? {
            Some(op) => {
                let (ne, k) = (le.usize(&op, "experts", None)?, le.usize(&op, "top_k", None)?);
                let norm = le.bool(&op, "norm_topk", false)?;
                ensure!(moe_cfg.map_or(true, |c| c == (ne, k, norm)), "layer {l}: moe settings differ between layers");
                moe_cfg = Some((ne, k, norm));
                Some(expert_names(&le, &op, &pre, &shape)?)
            }
            None => None,
        };
        let ex_names: HashSet<String> = ex.iter().flatten().flatten().map(|x| x.0.clone()).collect();
        experts.push(ex);
        let mut mats = vec![];
        for (n, t) in &ck.tensors {
            // the prefix ends with "." so layer 1 does not take layer 10's tensors
            if n.starts_with(&pre) && !ex_names.contains(n) {
                match t.shape.len() {
                    2 => mats.push(n.clone()),
                    1 => res_names.push(n.clone()),
                    _ => bail!("{n}: a {}-D tensor that no moe op takes", t.shape.len()),
                }
            }
        }
        mats.sort();
        put(&mut w, &mats, Role::Layer, Some(l), l, &mut tensors, &mut lossy)?;
        log(&format!("stream {}/{total_dense} (layers)", l + 1));
    }
    put(&mut w, &[embed_name.clone()], Role::Embed, None, nl, &mut tensors, &mut lossy)?;
    if head_own {
        put(&mut w, &[head_name.clone().unwrap()], Role::LmHead, None, nl + 1, &mut tensors, &mut lossy)?;
    }
    // experts: one stream per (MoE layer, expert): gate, up, down
    let expert_stream0 = total_dense;
    let mut si = expert_stream0;
    let mut inter = 0;
    for (l, ex) in experts.iter().enumerate() {
        let Some(ex) = ex else { continue };
        let parts: Vec<(Vec<Vec<u8>>, u64, usize)> = ex
            .par_iter()
            .map(|e| {
                let mut blobs = vec![];
                let mut raw = 0u64;
                let mut rows0 = 0;
                for (k, (n, part)) in e.iter().enumerate() {
                    let t = ck.get(n)?;
                    if ck.is_lowbit(t) {
                        let (r0, r) = match part {
                            Some([ei, r0, r1]) => (ei * t.shape[1] + r0, r1 - r0),
                            None => (0, t.matrix().0),
                        };
                        if k == 0 {
                            rows0 = r;
                        }
                        raw += 2 * (r * t.shape[t.shape.len() - 1]) as u64;
                        blobs.push(ck.lowbit_blob(t, r0, r)?);
                        continue;
                    }
                    let (bits, r, c) = match part {
                        Some([ei, r0, r1]) => {
                            let cols = t.shape[2];
                            (ck.bf16_range(t, (ei * t.shape[1] + r0) * cols, (r1 - r0) * cols)?, r1 - r0, cols)
                        }
                        None => {
                            let (r, c) = t.matrix();
                            (ck.bf16_bits(t, opt.convert)?, r, c)
                        }
                    };
                    if k == 0 {
                        rows0 = r;
                    }
                    raw += 2 * (r * c) as u64;
                    blobs.push(encode(&bits, r, c, opt.codec)?);
                }
                Ok((blobs, raw, rows0))
            })
            .collect::<Result<_>>()?;
        for (e, ((blobs, raw, i0), names)) in parts.into_iter().zip(ex).enumerate() {
            inter = i0;
            for (k, (n, part)) in names.iter().enumerate() {
                let t = ck.get(n)?;
                lossy |= t.dtype != "BF16" && !ck.is_lowbit(t);
                let store = if ck.is_lowbit(t) { ck.lowbit_store(t) } else { cstore };
                tensors.push(TensorRef { name: n.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: store.into(), stream: Some(si), sub: Some(k), resident: None, alias_of: None, quant: None, part: *part });
            }
            w.put(&blobs, raw, Role::Expert, Some(l), Some(e))?;
            si += 1;
        }
        log(&format!("experts of layer {l}"));
    }
    let total = si;
    let (sinfo, raw, stored) = w.finish()?;
    ensure!(sinfo.len() == total, "wrote {} streams, planned {total}", sinfo.len());
    let moe = moe_cfg.map(|(ne, k, norm)| Moe {
        experts: ne,
        top_k: k,
        inter,
        norm_topk: norm,
        expert_stream0,
        dense_layers: (0..nl).filter(|&l| experts[l].is_none()).collect(),
    });
    // vectors outside the layers (the final norm), then the per-layer ones, all by name
    let layer_re = Regex::new(&format!("^{}", regex::escape(&lp).replace(r"\{l\}", r"\d+")))?;
    let ignore: Vec<String> = arch.json.get("ignore").and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect());
    for (n, t) in &ck.tensors {
        if !layer_re.is_match(n) && t.shape.len() == 1 && !ignore.iter().any(|p| n.starts_with(p.as_str())) {
            res_names.push(n.clone());
        }
    }
    res_names.sort();
    let mut resident: Vec<f32> = vec![];
    for n in &res_names {
        let t = ck.get(n)?;
        let v = ck.f32(t)?;
        tensors.push(TensorRef { name: n.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "resident".into(), stream: None, sub: None, resident: Some((resident.len(), v.len())), alias_of: None, quant: None, part: None });
        resident.extend(v);
    }
    for (h, e) in &aliases {
        let t = ck.get(h)?;
        tensors.push(TensorRef { name: h.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "alias".into(), stream: None, sub: None, resident: None, alias_of: Some(e.clone()), quant: None, part: None });
    }
    let tc = text_config(&ck.config).clone();
    let meta = ModelMeta {
        format: 8,
        arch: Arch8::Graph,
        codec: opt.codec,
        hidden: hid,
        inter: us("I").unwrap_or(0),
        layers: nl,
        heads,
        kv_heads: kv,
        head_dim: hd,
        vocab,
        tie_embeddings: !head_own,
        eos: eos_ids(model, &tc),
        rms_eps: env.num_of("EPS").unwrap_or(1e-6),
        rope: Rope::Default { theta: env.num_of("THETA").unwrap_or(10000.0) },
        layer_resident: LayerResident::default(),
        moe,
        gptoss: None,
        qwen4: None,
        graph: Some(GraphMeta { name: arch.name.clone(), arch: text.to_string(), resident_len: resident.len(), attn: vec![] }),
        embed_stream: nl,
        lm_head_stream: if head_own { nl + 1 } else { nl },
        lossy,
        level: None,
        precision: None,
        source: Source { repo: opt.repo.clone(), packer: format!("cube-pack {} (architecture {})", env!("CARGO_PKG_VERSION"), arch.name), converted_from: None },
        tensors,
    };
    ensure!(resident.len() == meta.resident_len());
    let m = Manifest { flags: 0, meta, streams: sinfo, resident, rope_inv: vec![], files: copy_files(model), data: None };
    m.write(&out.join(MANIFEST))?;
    Ok(Report { streams: total, raw, stored, lossy, arch: Arch8::Graph })
}
