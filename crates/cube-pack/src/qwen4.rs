//! Pack a Qwen4-MoE checkpoint (text model) into a v8 vault. The forward pass is in docs/QWEN4_MOE.md.
//!
//! Streams, in order:
//! - one per layer: every 2-D matrix of the layer except the experts and the n-gram table, by name;
//! - embed_tokens, lm_head, and the final hyper-connection mixer (down, up);
//! - the n-gram tables: one stream per checkpoint shard, its rows in blocks of `block_rows`, each block one huffman4
//!   matrix, so the engine reads a block to get a row (the 35B-A3B table is 160 M rows x 128, 41 GB as bf16);
//! - the experts, one stream per (layer, expert): gate [I, H], up [I, H], down [H, I], like Qwen3-MoE. A fused
//!   `experts.gate_up_proj [E, 2I, H]` is split into its gate rows 0..I and up rows I..2I.
//!
//! Vectors and conv kernels go to `RESI` (f32, exact for bf16); the int64 n-gram buffers go to `ModelMeta::qwen4`.
//! The vision tower (`model.visual.*`) and the MTP head (`mtp.*`) are not packed. All matrices stay lossless.

use crate::safetensors::{Checkpoint, TensorInfo};
use crate::*;

const LIN: u8 = 0;
const QSA: u8 = 1;

pub fn is_qwen4(tc: &Value) -> bool {
    let t = tc.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
    t.starts_with("qwen4_moe") || t.starts_with("qwen4_exp")
}

enum Kind {
    /// 2-D matrix in the layer stream
    Mat,
    Resident,
    Int,
    /// n-gram table shard k
    Table(usize),
    /// fused experts: gate_up_proj or down_proj
    Fused(bool),
    /// one expert's gate/up/down
    Expert(usize, usize),
}

fn i64_vec(v: Option<&Value>) -> Vec<usize> {
    v.and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
}

pub fn pack_qwen4(ck: &Checkpoint, model: &Path, out: &Path, opt: &Options, log: &dyn Fn(&str)) -> Result<Report> {
    ensure!(opt.level.is_none(), "size levels are not available for Qwen4 yet (it packs lossless)");
    let tc = text_config(&ck.config).clone();
    let g = |k: &str| as_usize(&tc, k);
    let need = |k: &str| g(k).with_context(|| format!("config: {k} missing"));
    let hid = need("hidden_size")?;
    let nl = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let kv = g("num_key_value_heads").unwrap_or(heads);
    let hd = g("head_dim").unwrap_or(hid / heads);
    let act = tc.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("silu");
    ensure!(act == "silu", "activation {act}: the engine has SiLU only");
    ensure!(!tc.get("attention_bias").and_then(|x| x.as_bool()).unwrap_or(false), "attention biases are not supported for Qwen4");
    // the DeltaNet output norm's gate activation (the attention output gate is always a sigmoid)
    let gate_act = tc.get("output_gate_type").and_then(|x| x.as_str()).unwrap_or(act).to_string();
    ensure!(gate_act == "silu" || gate_act == "sigmoid", "DeltaNet output gate {gate_act} is not supported");
    let ngram_eos = ids_of(tc.get("eos_token_id")).first().copied();
    let tie = ck.config.get("tie_word_embeddings").or_else(|| tc.get("tie_word_embeddings")).and_then(|x| x.as_bool()).unwrap_or(false);
    ensure!(!tie, "tied embeddings are not supported for Qwen4");
    let rope = rope_of(&tc)?;
    ensure!(matches!(rope, Rope::Default { .. }), "Qwen4: only the default rope is supported");
    let prf = as_f64(&tc, "partial_rotary_factor")
        .or_else(|| tc.get("rope_parameters").and_then(|r| as_f64(r, "partial_rotary_factor")))
        .unwrap_or(1.0);
    let rot_dim = (hd as f64 * prf) as usize;
    ensure!(rot_dim % 2 == 0 && rot_dim <= hd, "rotary dims {rot_dim} of head_dim {hd}");

    // layer kinds: "full_attention" in the released config means the indexed (QSA) attention
    let lt: Vec<String> = tc.get("layer_types").and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect());
    let kinds: Vec<u8> = if lt.is_empty() {
        let iv = g("full_attention_interval").unwrap_or(4);
        (0..nl).map(|i| if (i + 1) % iv == 0 { QSA } else { LIN }).collect()
    } else {
        ensure!(lt.len() == nl, "layer_types has {} entries for {nl} layers", lt.len());
        lt.iter()
            .map(|t| match t.as_str() {
                "linear_attention" => Ok(LIN),
                "full_attention" | "indexed_attention" => Ok(QSA),
                t => bail!("layer type {t} is not supported"),
            })
            .collect::<Result<_>>()?
    };

    // the text model's tensor prefix ("model.language_model." in the release, "model." for a text-only save)
    let embed_name = ck
        .tensors
        .keys()
        .find(|n| n.ends_with("embed_tokens.weight") && !n.starts_with("mtp."))
        .context("no embed_tokens.weight")?
        .clone();
    let prefix = embed_name.strip_suffix("embed_tokens.weight").unwrap().to_string();
    let head_name = ["lm_head.weight".to_string(), format!("{prefix}lm_head.weight")].into_iter().find(|n| ck.tensors.contains_key(n)).context("no lm_head.weight")?;

    let lre = Regex::new(&format!(r"^{}layers\.(\d+)\.(.+)$", regex::escape(&prefix)))?;
    let shard_re = Regex::new(r"^ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.)?weight$")?;
    let ex_re = Regex::new(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")?;
    let mut per: Vec<Vec<(String, Kind)>> = (0..nl).map(|_| vec![]).collect();
    let mut tail_res: Vec<String> = vec![];
    let mut mixer: Vec<String> = vec![];
    let mut skipped = 0usize;
    for (n, t) in &ck.tensors {
        if *n == embed_name || *n == head_name {
            continue;
        }
        if let Some(c) = lre.captures(n) {
            let l: usize = c[1].parse()?;
            ensure!(l < nl, "{n}: layer {l} >= num_hidden_layers {nl}");
            let r = &c[2];
            let k = if let Some(s) = shard_re.captures(r) {
                Kind::Table(s.get(1).map_or(Ok(0), |x| x.as_str().parse())?)
            } else if r == "mlp.experts.gate_up_proj" {
                Kind::Fused(true)
            } else if r == "mlp.experts.down_proj" {
                Kind::Fused(false)
            } else if let Some(e) = ex_re.captures(r) {
                Kind::Expert(e[1].parse()?, ["gate_proj", "up_proj", "down_proj"].iter().position(|x| *x == &e[2]).unwrap())
            } else if t.dtype == "I64" {
                Kind::Int
            } else if t.shape.len() == 2 {
                Kind::Mat
            } else {
                ensure!(t.shape.len() == 1 || (t.shape.len() == 3 && r.ends_with("conv1d.weight")), "{n}: unexpected shape {:?}", t.shape);
                Kind::Resident
            };
            per[l].push((n.clone(), k));
        } else if let Some(r) = n.strip_prefix(&prefix) {
            match r {
                "hyper_connection_mixer.input_mix_weight_down.weight" | "hyper_connection_mixer.input_mix_weight_up.weight" => mixer.push(n.clone()),
                _ if t.shape.len() == 1 => tail_res.push(n.clone()),
                _ => bail!("unsupported tensor {n} {:?}", t.shape),
            }
        } else if n.starts_with("mtp.") || n.contains("visual.") {
            skipped += 1;
        } else {
            bail!("unsupported tensor {n}");
        }
    }
    mixer.sort();
    ensure!(mixer.len() == 2 && mixer[0].ends_with("down.weight"), "hyper_connection_mixer matrices missing");
    log(&format!("Qwen4-MoE: {nl} layers ({} DeltaNet, {} QSA), {} tensors of the vision tower / MTP head not packed", kinds.iter().filter(|&&k| k == LIN).count(), kinds.iter().filter(|&&k| k == QSA).count(), skipped));

    // experts
    let ne = need("num_experts")?;
    let inter = need("moe_intermediate_size")?;
    let ex_of = |l: usize| -> Result<Vec<[(String, usize); 3]>> {
        let fused: Vec<&(String, Kind)> = per[l].iter().filter(|x| matches!(x.1, Kind::Fused(_))).collect();
        if !fused.is_empty() {
            let gu = per[l].iter().find(|x| matches!(x.1, Kind::Fused(true))).context("experts.gate_up_proj missing")?;
            let dn = per[l].iter().find(|x| matches!(x.1, Kind::Fused(false))).context("experts.down_proj missing")?;
            ensure!(ck.tensors[&gu.0].shape == [ne, 2 * inter, hid], "{}: shape {:?}, expected [{ne}, {}, {hid}]", gu.0, ck.tensors[&gu.0].shape, 2 * inter);
            ensure!(ck.tensors[&dn.0].shape == [ne, hid, inter], "{}: shape {:?}, expected [{ne}, {hid}, {inter}]", dn.0, ck.tensors[&dn.0].shape);
            return Ok((0..ne).map(|e| [(gu.0.clone(), e * 3), (gu.0.clone(), e * 3 + 1), (dn.0.clone(), e * 3 + 2)]).collect());
        }
        let mut m: BTreeMap<usize, [Option<String>; 3]> = BTreeMap::new();
        for (n, k) in &per[l] {
            if let Kind::Expert(e, w) = k {
                m.entry(*e).or_default()[*w] = Some(n.clone());
            }
        }
        ensure!(m.len() == ne && m.keys().copied().eq(0..ne), "layer {l}: {} experts, config says {ne}", m.len());
        m.into_values()
            .map(|a| {
                let [g, u, d] = a;
                Ok([(g.context("gate_proj")?, usize::MAX), (u.context("up_proj")?, usize::MAX), (d.context("down_proj")?, usize::MAX)])
            })
            .collect()
    };
    let experts: Vec<Vec<[(String, usize); 3]>> = (0..nl).map(ex_of).collect::<Result<_>>()?;

    // n-gram tables
    let ple_ids = i64_vec(tc.get("ple_layer_ids"));
    let mut tables: Vec<(usize, Vec<String>)> = vec![];
    for l in 0..nl {
        let mut sh: Vec<(usize, String)> = per[l].iter().filter_map(|(n, k)| if let Kind::Table(s) = k { Some((*s, n.clone())) } else { None }).collect();
        if sh.is_empty() {
            ensure!(!ple_ids.contains(&(l + 1)), "layer {l} is a PLE layer (ple_layer_ids are 1-based) but has no n-gram table");
            continue;
        }
        ensure!(ple_ids.contains(&(l + 1)), "layer {l} has an n-gram table but {} is not in ple_layer_ids {ple_ids:?}", l + 1);
        sh.sort();
        ensure!(sh.iter().map(|x| x.0).eq(0..sh.len()), "layer {l}: n-gram shards are not 0..{}", sh.len());
        tables.push((l, sh.into_iter().map(|x| x.1).collect()));
    }

    // stream plan
    let embed_stream = nl;
    let head_stream = nl + 1;
    let mixer_stream = nl + 2;
    let mut next = nl + 3;
    let mut ple_meta: Vec<Ple> = vec![];
    for (l, sh) in &tables {
        let infos: Vec<&TensorInfo> = sh.iter().map(|n| ck.get(n)).collect::<Result<_>>()?;
        let dim = infos[0].shape[1];
        let shard_rows = infos[0].shape[0];
        for (k, t) in infos.iter().enumerate() {
            ensure!(t.shape.len() == 2 && t.shape[1] == dim, "{}: shape {:?}", t.name, t.shape);
            ensure!(t.shape[0] == shard_rows || k + 1 == infos.len(), "{}: shard of {} rows, the first has {shard_rows}", t.name, t.shape[0]);
        }
        let rows: usize = infos.iter().map(|t| t.shape[0]).sum();
        let block_rows = 256usize.max(shard_rows.div_ceil(60000)).min(shard_rows);
        let p = format!("{prefix}layers.{l}.ple.ple_embedding.");
        let iv = |n: &str| ck.get(&format!("{p}{n}")).and_then(|t| ck.i64s(t));
        let (mult, sizes, offs) = (iv("layer_multipliers")?, iv("ngram_heads_vocab_sizes")?, iv("ngram_heads_offsets")?);
        let ngram = g("ngram_size").unwrap_or(3);
        let hpn = g("heads_per_ngram").unwrap_or(8);
        ensure!(mult.len() == ngram && sizes.len() == (ngram - 1) * hpn && offs.len() == sizes.len(), "layer {l}: n-gram buffers do not match ngram_size {ngram} / heads_per_ngram {hpn}");
        for (s, o) in sizes.iter().zip(&offs) {
            ensure!(*s > 0 && *o >= 0 && (o + s) as usize <= rows, "layer {l}: n-gram head [{o}, {}) outside the {rows}-row table", o + s);
        }
        let embed_dim = g("ple_embed_dim").unwrap_or(hid);
        ensure!(dim * sizes.len() == embed_dim, "layer {l}: {} heads x {dim} != ple_embed_dim {embed_dim}", sizes.len());
        ple_meta.push(Ple {
            layer: *l,
            ngram,
            heads_per_ngram: hpn,
            conv_kernel: g("ple_conv_kernel_size").unwrap_or(4),
            embed_dim,
            multipliers: mult,
            vocab_sizes: sizes,
            offsets: offs,
            rows,
            dim,
            table_stream0: next,
            table_streams: sh.len(),
            shard_rows,
            block_rows,
        });
        next += sh.len();
    }
    let expert_stream0 = next;
    let total = expert_stream0 + nl * ne;

    let mut tensors: Vec<TensorRef> = vec![];
    let mut lossy = false;
    let tref = |t: &TensorInfo, store: &str, stream: usize, sub: Option<usize>, part: Option<[usize; 3]>| TensorRef {
        name: t.name.clone(),
        shape: t.shape.clone(),
        src_dtype: t.dtype.clone(),
        store: store.into(),
        stream: Some(stream),
        sub,
        resident: None,
        alias_of: None,
        quant: None,
        part,
    };
    let cstore = match opt.codec {
        Codec::Huff4 => "huff4",
        Codec::Rans4 => "rans4",
    };
    std::fs::create_dir_all(out)?;
    let mut w = Writer::new(&out.join(cube_vault::DATA))?;
    let put_mats = |w: &mut Writer, names: &[String], role: Role, layer: Option<usize>, si: usize, tensors: &mut Vec<TensorRef>, lossy: &mut bool| -> Result<()> {
        let infos: Vec<&TensorInfo> = names.iter().map(|n| ck.get(n)).collect::<Result<_>>()?;
        *lossy |= infos.iter().any(|t| t.dtype != "BF16");
        let blobs: Vec<Vec<u8>> = infos
            .par_iter()
            .map(|t| {
                let (r, c) = t.matrix();
                encode(&ck.bf16_bits(t, opt.convert)?, r, c, opt.codec)
            })
            .collect::<Result<_>>()?;
        for (k, t) in infos.iter().enumerate() {
            tensors.push(tref(t, cstore, si, Some(k), None));
        }
        let raw = infos.iter().map(|t| 2 * t.numel() as u64).sum();
        w.put(&blobs, raw, role, layer, None)
    };
    for l in 0..nl {
        let mut mats: Vec<String> = per[l].iter().filter(|x| matches!(x.1, Kind::Mat)).map(|x| x.0.clone()).collect();
        mats.sort();
        put_mats(&mut w, &mats, Role::Layer, Some(l), l, &mut tensors, &mut lossy)?;
        log(&format!("stream {}/{total}", l + 1));
    }
    put_mats(&mut w, &[embed_name.clone()], Role::Embed, None, embed_stream, &mut tensors, &mut lossy)?;
    put_mats(&mut w, &[head_name.clone()], Role::LmHead, None, head_stream, &mut tensors, &mut lossy)?;
    put_mats(&mut w, &mixer, Role::Extra, None, mixer_stream, &mut tensors, &mut lossy)?;
    log(&format!("stream {}/{total}", nl + 3));
    for (p, (l, sh)) in ple_meta.iter().zip(&tables) {
        for (k, n) in sh.iter().enumerate() {
            let t = ck.get(n)?;
            ensure!(t.dtype == "BF16", "{n} is {}: the n-gram table must be BF16", t.dtype);
            let rows = t.shape[0];
            let nb = rows.div_ceil(p.block_rows);
            let blobs: Vec<Vec<u8>> = (0..nb)
                .into_par_iter()
                .map(|b| {
                    let r0 = b * p.block_rows;
                    let r = p.block_rows.min(rows - r0);
                    huff4::compress(&ck.bf16_range(t, r0 * p.dim, r * p.dim)?, r, p.dim)
                })
                .collect::<Result<_>>()?;
            tensors.push(tref(t, "table", p.table_stream0 + k, None, None));
            w.put(&blobs, 2 * t.numel() as u64, Role::Extra, Some(*l), None)?;
            log(&format!("stream {}/{total} (n-gram table of layer {l}, shard {}/{})", p.table_stream0 + k + 1, k + 1, sh.len()));
        }
    }
    for l in 0..nl {
        let parts: Vec<(Vec<Vec<u8>>, u64)> = experts[l]
            .par_iter()
            .map(|ex| {
                let mut blobs = Vec::with_capacity(3);
                let mut raw = 0u64;
                for (n, code) in ex {
                    let t = ck.get(n)?;
                    let (bits, r, c) = if *code == usize::MAX {
                        let (r, c) = t.matrix();
                        (ck.bf16_bits(t, opt.convert)?, r, c)
                    } else {
                        // fused: code = 3e + w; gate/up rows of gate_up_proj [E, 2I, H], or down_proj [E, H, I]
                        let (e, wk) = (code / 3, code % 3);
                        let per_e = t.shape[1] * t.shape[2];
                        match wk {
                            0 => (ck.bf16_range(t, e * per_e, inter * hid)?, inter, hid),
                            1 => (ck.bf16_range(t, e * per_e + inter * hid, inter * hid)?, inter, hid),
                            _ => (ck.bf16_range(t, e * per_e, hid * inter)?, hid, inter),
                        }
                    };
                    raw += 2 * (r * c) as u64;
                    blobs.push(encode(&bits, r, c, opt.codec)?);
                }
                Ok((blobs, raw))
            })
            .collect::<Result<_>>()?;
        for (e, ((blobs, raw), ex)) in parts.into_iter().zip(&experts[l]).enumerate() {
            let si = expert_stream0 + l * ne + e;
            for (k, (n, code)) in ex.iter().enumerate() {
                let t = ck.get(n)?;
                lossy |= t.dtype != "BF16";
                let part = (*code != usize::MAX).then(|| match code % 3 {
                    0 => [e, 0, inter],
                    1 => [e, inter, 2 * inter],
                    _ => [e, 0, hid],
                });
                tensors.push(tref(t, cstore, si, Some(k), part));
            }
            w.put(&blobs, raw, Role::Expert, Some(l), Some(e))?;
        }
        log(&format!("stream {}/{total} (experts of layer {l})", expert_stream0 + (l + 1) * ne));
    }
    let (sinfo, raw, stored) = w.finish()?;
    ensure!(sinfo.len() == total, "wrote {} streams, planned {total}", sinfo.len());

    // resident vectors / kernels, layer by layer, then the model's own; int64 buffers are described in `qwen4.ple`
    let mut resident: Vec<f32> = vec![];
    let mut res_names: Vec<String> = vec![];
    for l in 0..nl {
        let mut r: Vec<String> = per[l].iter().filter(|x| matches!(x.1, Kind::Resident)).map(|x| x.0.clone()).collect();
        r.sort();
        res_names.extend(r);
    }
    tail_res.sort();
    res_names.extend(tail_res);
    for n in &res_names {
        let t = ck.get(n)?;
        let v = ck.f32(t)?;
        tensors.push(TensorRef { name: n.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "resident".into(), stream: None, sub: None, resident: Some((resident.len(), v.len())), alias_of: None, quant: None, part: None });
        resident.extend(v);
    }
    for l in 0..nl {
        for (n, k) in &per[l] {
            if matches!(k, Kind::Int) {
                let t = ck.get(n)?;
                ensure!(n.contains(".ple.ple_embedding."), "unsupported int64 tensor {n}");
                tensors.push(TensorRef { name: n.clone(), shape: t.shape.clone(), src_dtype: t.dtype.clone(), store: "meta".into(), stream: None, sub: None, resident: None, alias_of: None, quant: None, part: None });
            }
        }
    }
    // every text tensor is accounted for
    let placed: HashSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    for n in ck.tensors.keys() {
        if !(n.starts_with("mtp.") || n.contains("visual.")) {
            ensure!(placed.contains(n.as_str()), "tensor {n} was not packed");
        }
    }

    let moe = Moe {
        experts: ne,
        top_k: need("num_experts_per_tok")?,
        inter,
        norm_topk: tc.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(true),
        expert_stream0,
        dense_layers: vec![],
    };
    let q = Qwen4 {
        prefix: prefix.clone(),
        layer_kinds: kinds,
        hc: need("hc_count")?,
        hc_rank: need("hc_lowrank")?,
        lin_key_heads: need("linear_num_key_heads")?,
        lin_value_heads: need("linear_num_value_heads")?,
        lin_key_dim: need("linear_key_head_dim")?,
        lin_value_dim: need("linear_value_head_dim")?,
        lin_conv: g("linear_conv_kernel_dim").unwrap_or(4),
        rot_dim,
        idx_heads: need("indexer_n_heads")?,
        idx_dim: need("indexer_head_dim")?,
        idx_budget: need("indexer_budget")?,
        idx_ratio: need("indexer_compress_ratio")?,
        shared_inter: g("shared_expert_intermediate_size").unwrap_or(0),
        mixer_stream,
        ple: ple_meta,
        resident_len: resident.len(),
        gate_act: Some(gate_act),
        ngram_eos,
    };
    ensure!(g("indexer_kv_heads").unwrap_or(1) == 1, "the QSA indexer must have one key head");
    let meta = ModelMeta {
        format: 8,
        arch: Arch::Qwen4Moe,
        codec: opt.codec,
        hidden: hid,
        inter,
        layers: nl,
        heads,
        kv_heads: kv,
        head_dim: hd,
        vocab: need("vocab_size")?,
        tie_embeddings: false,
        eos: eos_ids(model, &tc),
        rms_eps: as_f64(&tc, "rms_norm_eps").unwrap_or(1e-6),
        rope,
        layer_resident: LayerResident::default(),
        moe: Some(moe),
        gptoss: None,
        qwen4: Some(q),
        graph: None,
        embed_stream,
        lm_head_stream: head_stream,
        lossy,
        level: None,
        precision: None,
        source: Source { repo: opt.repo.clone(), packer: format!("cube-pack {}", env!("CARGO_PKG_VERSION")), converted_from: None },
        tensors,
    };
    ensure!(resident.len() == meta.resident_len());
    let m = Manifest { flags: 0, meta, streams: sinfo, resident, rope_inv: vec![], files: copy_files(model), data: None };
    m.write(&out.join(MANIFEST))?;
    Ok(Report { streams: total, raw, stored, lossy, arch: Arch::Qwen4Moe })
}
