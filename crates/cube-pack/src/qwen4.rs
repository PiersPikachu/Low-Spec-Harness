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
    /// n-gram table of head k (mlx-lm: one table per head)
    Head(usize),
    /// fused experts: gate_up_proj or down_proj
    Fused(bool),
    /// one expert's gate/up/down
    Expert(usize, usize),
    /// MLX stacked experts: switch_mlp gate (0) / up (1) / down (2), [E, rows, cols]
    Switch(usize),
}

/// expert code flag: MLX switch_mlp slice `SW + 3 e + w` (`usize::MAX`, a per-expert tensor, is above it: test both)
const SW: usize = 1 << 40;

fn i64_vec(v: Option<&Value>) -> Vec<usize> {
    v.and_then(|x| x.as_array()).map_or(vec![], |a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
}

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// the `count`-th prime above `start`
fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// The n-gram hash constants of PLE layer `pidx` (its place in the sorted `ple_layer_ids`), as transformers'
/// Qwen4MoeTextNGramEmbedding and mlx-lm's NGramEmbedding build them: (layer_multipliers, head vocab sizes, offsets).
fn ngram_constants(vocab: u64, ngram: usize, heads: usize, pidx: u64, seed: u64, base: u64) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let half = ((i64::MAX as u64) / vocab.max(1) / 2).max(1);
    let base_seed = seed.wrapping_add(10007u64.wrapping_mul(pidx));
    let mult = (0..ngram).map(|i| (2 * (splitmix64(base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1))) % half) + 1) as i64).collect();
    let (mut sizes, mut offs, mut tot) = (vec![], vec![], 0i64);
    for h in 0..heads as u64 {
        let s = nth_prime_after(base - 1, pidx * heads as u64 + h + 1) as i64;
        sizes.push(s);
        offs.push(tot);
        tot += s;
    }
    (mult, sizes, offs)
}

/// a matrix to put in a stream: rows `rows` (start, count) of source tensor `src`, stored under `name`
struct Item {
    src: String,
    name: String,
    rows: Option<(usize, usize)>,
}

fn whole(names: &[String]) -> Vec<Item> {
    names.iter().map(|n| Item { src: n.clone(), name: n.clone(), rows: None }).collect()
}

pub fn pack_qwen4(ck: &Checkpoint, model: &Path, out: &Path, opt: &Options, log: &dyn Fn(&str)) -> Result<Report> {
    ensure!(opt.level.is_none(), "size levels are not available for Qwen4 yet (it packs lossless)");
    // MLX affine releases (mlx-lm quantize): matrices are X.weight (U32 codes) + X.scales + X.biases, kept as released
    let mx = crate::mlx::Mlx::new(ck);
    let is_mlx = mx.any();
    // mlx-lm saves its Qwen4 port's own (sanitized) layout: RMSNorm weights folded to `1 + w`, each block inject merged
    // into its input_mix_weight_down, one n-gram table per head, the int64 hash constants dropped. mlx-lm folds on load
    // exactly when a checkpoint is HF (`model.language_model.`) or mlx-vlm (`language_model.` + `ngram_embedding.shards.`),
    // so an MLX release with neither was saved folded (mlx_lm/models/qwen4_exp/checkpoint.py, sanitize).
    let mlxlm = is_mlx && !ck.tensors.keys().any(|k| k.starts_with("model.language_model.") || (k.starts_with("language_model.") && k.contains(".ngram_embedding.shards.")));
    let skip_src = |n: &str| n.starts_with("mtp.") || n.contains(".mtp.") || n.starts_with("language_model.mtp") || n.contains("visual.") || n.starts_with("vision_tower.") || n.contains(".vision_tower.");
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
    // "language_model.model." (MLX) keeps the head one level up: "language_model.lm_head.weight"
    let up = prefix.strip_suffix("model.").unwrap_or(&prefix).to_string();
    let head_name = ["lm_head.weight".to_string(), format!("{prefix}lm_head.weight"), format!("{up}lm_head.weight")].into_iter().find(|n| ck.tensors.contains_key(n)).context("no lm_head.weight")?;

    let lre = Regex::new(&format!(r"^{}layers\.(\d+)\.(.+)$", regex::escape(&prefix)))?;
    let shard_re = Regex::new(r"^ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.|shards\.(\d+)\.)?weight$")?;
    let head_re = Regex::new(r"^ple\.ple_embedding\.ngram_embedding\.(\d+)\.weight$")?;
    let ex_re = Regex::new(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")?;
    let mut per: Vec<Vec<(String, Kind)>> = (0..nl).map(|_| vec![]).collect();
    let mut tail_res: Vec<String> = vec![];
    let mut mixer: Vec<String> = vec![];
    let mut skipped = 0usize;
    for (n, t) in &ck.tensors {
        if *n == embed_name || *n == head_name || mx.is_side(n) {
            continue;
        }
        if let Some(c) = lre.captures(n) {
            let l: usize = c[1].parse()?;
            ensure!(l < nl, "{n}: layer {l} >= num_hidden_layers {nl}");
            let r = &c[2];
            let k = if let Some(s) = shard_re.captures(r) {
                Kind::Table(s.get(1).or_else(|| s.get(2)).map_or(Ok(0), |x| x.as_str().parse())?)
            } else if let Some(h) = head_re.captures(r) {
                Kind::Head(h[1].parse()?)
            } else if let Some(w) = ["mlp.switch_mlp.gate_proj.weight", "mlp.switch_mlp.up_proj.weight", "mlp.switch_mlp.down_proj.weight"].iter().position(|x| *x == r) {
                Kind::Switch(w)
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
        } else if skip_src(n) {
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
        let sw: Vec<&(String, Kind)> = per[l].iter().filter(|x| matches!(x.1, Kind::Switch(_))).collect();
        if !sw.is_empty() {
            let mut nm = [String::new(), String::new(), String::new()];
            for (n, k) in &sw {
                if let Kind::Switch(w) = k {
                    nm[*w] = n.clone();
                }
            }
            ensure!(nm.iter().all(|x| !x.is_empty()), "layer {l}: switch_mlp gate/up/down incomplete");
            let want = [[ne, inter, hid], [ne, inter, hid], [ne, hid, inter]];
            for w in 0..3 {
                let sh = mx.shape(ck.get(&nm[w])?)?;
                ensure!(sh == want[w], "{}: logical shape {:?}, expected {:?}", nm[w], sh, want[w]);
            }
            return Ok((0..ne).map(|e| [(nm[0].clone(), SW + 3 * e), (nm[1].clone(), SW + 3 * e + 1), (nm[2].clone(), SW + 3 * e + 2)]).collect());
        }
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

    // n-gram tables: equal row shards of one table (bf16 release, mlx-vlm) or one table per head (mlx-lm)
    let ple_ids = i64_vec(tc.get("ple_layer_ids"));
    // a PLE layer's index (HF ple_layer_index): its place in the sorted ids
    let mut ple_order = ple_ids.clone();
    ple_order.sort();
    ple_order.dedup();
    let mut tables: Vec<(usize, Vec<String>, bool)> = vec![];
    for l in 0..nl {
        let mut sh: Vec<(usize, String)> = per[l].iter().filter_map(|(n, k)| if let Kind::Table(s) = k { Some((*s, n.clone())) } else { None }).collect();
        let heads: Vec<(usize, String)> = per[l].iter().filter_map(|(n, k)| if let Kind::Head(s) = k { Some((*s, n.clone())) } else { None }).collect();
        ensure!(sh.is_empty() || heads.is_empty(), "layer {l}: an n-gram table both as row shards and as per-head tables");
        let per_head = !heads.is_empty();
        if per_head {
            sh = heads;
        }
        if sh.is_empty() {
            ensure!(!ple_ids.contains(&(l + 1)), "layer {l} is a PLE layer (ple_layer_ids are 1-based) but has no n-gram table");
            continue;
        }
        ensure!(ple_ids.contains(&(l + 1)), "layer {l} has an n-gram table but {} is not in ple_layer_ids {ple_ids:?}", l + 1);
        sh.sort();
        ensure!(sh.iter().map(|x| x.0).eq(0..sh.len()), "layer {l}: n-gram {} are not 0..{}", if per_head { "head tables" } else { "shards" }, sh.len());
        tables.push((l, sh.into_iter().map(|x| x.1).collect(), per_head));
    }
    let seed = tc.get("seed").and_then(|x| x.as_u64()).unwrap_or(1234);
    let ngram_base = g("ngram_vocab_size_base").unwrap_or(20_000_000) as u64;
    let vocab_n = need("vocab_size")? as u64;

    // stream plan
    let embed_stream = nl;
    let head_stream = nl + 1;
    let mixer_stream = nl + 2;
    let mut next = nl + 3;
    let mut ple_meta: Vec<Ple> = vec![];
    for (l, sh, per_head) in &tables {
        let infos: Vec<&TensorInfo> = sh.iter().map(|n| ck.get(n)).collect::<Result<_>>()?;
        let shapes: Vec<Vec<usize>> = infos.iter().map(|t| mx.shape(t)).collect::<Result<_>>()?;
        let dim = shapes[0][1];
        for (t, s) in infos.iter().zip(&shapes) {
            ensure!(s.len() == 2 && s[1] == dim, "{}: shape {:?}", t.name, s);
        }
        let ngram = g("ngram_size").unwrap_or(3);
        let hpn = g("heads_per_ngram").unwrap_or(8);
        let nheads = (ngram - 1) * hpn;
        // the hash constants, rebuilt from the config like HF / mlx-lm do; a checkpoint's own int64 buffers must match
        let pidx = ple_order.iter().position(|&x| x == l + 1).context("PLE layer not in ple_layer_ids")? as u64;
        let (c_mult, c_sizes, c_offs) = ngram_constants(vocab_n, ngram, nheads, pidx, seed, ngram_base);
        let p = format!("{prefix}layers.{l}.ple.ple_embedding.");
        let mut rebuilt = vec![];
        let mut take = |n: &str, want: &Vec<i64>| -> Result<Vec<i64>> {
            let name = format!("{p}{n}");
            if !ck.tensors.contains_key(&name) {
                rebuilt.push(n.to_string());
                return Ok(want.clone());
            }
            let v = ck.i64s(ck.get(&name)?)?;
            ensure!(v == *want, "{name}: the n-gram hash constants rebuilt from the config do not match the checkpoint ({want:?} vs {v:?}); check `seed` ({seed}) and the hash parameters");
            Ok(v)
        };
        let (mult, sizes, src_offs) = (take("layer_multipliers", &c_mult)?, take("ngram_heads_vocab_sizes", &c_sizes)?, take("ngram_heads_offsets", &c_offs)?);
        if !rebuilt.is_empty() {
            log(&format!("layer {l}: n-gram hash constants {} not in the checkpoint: rebuilt from the config (seed {seed}, ple index {pidx})", rebuilt.join(", ")));
        }
        ensure!(mult.len() == ngram && sizes.len() == nheads && src_offs.len() == nheads, "layer {l}: n-gram buffers do not match ngram_size {ngram} / heads_per_ngram {hpn}");
        let (rows, shard_rows, offs) = if *per_head {
            // mlx-lm: head k's table is the HF table's rows [offsets[k], offsets[k] + sizes[k]). Head k goes to stream
            // k and its offset becomes k*S (S = the largest head), so an id's stream is id / S, exactly as for shards.
            ensure!(shapes.len() == nheads, "layer {l}: {} per-head n-gram tables, expected {nheads}", shapes.len());
            for (k, (t, s)) in infos.iter().zip(&shapes).enumerate() {
                ensure!(s[0] as i64 == sizes[k], "{}: {} rows, head {k} has vocab size {}", t.name, s[0], sizes[k]);
            }
            let big = shapes.iter().map(|s| s[0]).max().unwrap();
            (big * nheads, big, (0..nheads).map(|k| (k * big) as i64).collect::<Vec<i64>>())
        } else {
            let shard_rows = shapes[0][0];
            for (k, (t, s)) in infos.iter().zip(&shapes).enumerate() {
                ensure!(s[0] == shard_rows || k + 1 == infos.len(), "{}: shard of {} rows, the first has {shard_rows}", t.name, s[0]);
            }
            (shapes.iter().map(|s| s[0]).sum::<usize>(), shard_rows, src_offs.clone())
        };
        let block_rows = 256usize.max(shard_rows.div_ceil(60000)).min(shard_rows);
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
    let put_mats = |w: &mut Writer, items: &[Item], role: Role, layer: Option<usize>, si: usize, tensors: &mut Vec<TensorRef>, lossy: &mut bool| -> Result<()> {
        let infos: Vec<&TensorInfo> = items.iter().map(|it| ck.get(&it.src)).collect::<Result<_>>()?;
        *lossy |= infos.iter().any(|t| t.dtype != "BF16" && !mx.is_quant(&t.name) && !ck.is_lowbit(t));
        let blobs: Vec<Vec<u8>> = infos
            .par_iter()
            .zip(items.par_iter())
            .map(|(t, it)| {
                if ck.is_lowbit(t) {
                    let (r0, n) = it.rows.unwrap_or((0, t.matrix().0));
                    return ck.lowbit_blob(t, r0, n);
                }
                if mx.is_quant(&t.name) {
                    let q = mx.qmat(&t.name)?;
                    let (r0, n) = it.rows.unwrap_or((0, q.rows));
                    return mx.blob(&q, r0, n);
                }
                let (r, c) = t.matrix();
                let (r0, n) = it.rows.unwrap_or((0, r));
                encode(&ck.bf16_bits(t, opt.convert)?[r0 * c..(r0 + n) * c], n, c, opt.codec)
            })
            .collect::<Result<_>>()?;
        let mut raw = 0u64;
        for (k, (t, it)) in infos.iter().zip(items).enumerate() {
            let q = mx.is_quant(&t.name);
            let store = if ck.is_lowbit(t) { ck.lowbit_store(t) } else if q { "mlxa" } else { cstore };
            let mut tr = tref(t, store, si, Some(k), it.rows.map(|(a, n)| [0, a, a + n]));
            if it.name != it.src {
                // a row slice of a fused release tensor under the name the engine reads; alias_of = its source
                tr.name = it.name.clone();
                tr.alias_of = Some(it.src.clone());
            }
            tensors.push(tr);
            let sh = mx.shape(t)?;
            raw += 2 * (it.rows.map_or(sh[0], |x| x.1) * sh[1..].iter().product::<usize>()) as u64;
        }
        w.put(&blobs, raw, role, layer, None)
    };
    let hc_n = need("hc_count")?;
    let hc_rank = need("hc_lowrank")?;
    let mut merged = 0usize;
    for l in 0..nl {
        let mut mats: Vec<String> = per[l].iter().filter(|x| matches!(x.1, Kind::Mat)).map(|x| x.0.clone()).collect();
        mats.sort();
        let mut items: Vec<Item> = vec![];
        for n in mats {
            if let Some(h) = n.strip_suffix(".input_mix_weight_down.weight") {
                let inj = format!("{h}.block_inject_weight.weight");
                if !ck.tensors.contains_key(&inj) {
                    // mlx-lm: the block inject is the last hc_count rows of the mix down (GatedResidual)
                    let r = mx.shape(ck.get(&n)?)?[0];
                    ensure!(r == hc_rank + hc_n, "{n}: {r} rows and no block_inject_weight (expected {hc_rank} mix + {hc_n} inject rows, as mlx-lm merges them)");
                    items.push(Item { src: n.clone(), name: n.clone(), rows: Some((0, hc_rank)) });
                    items.push(Item { src: n.clone(), name: inj, rows: Some((hc_rank, hc_n)) });
                    merged += 1;
                    continue;
                }
            }
            items.push(Item { src: n.clone(), name: n, rows: None });
        }
        put_mats(&mut w, &items, Role::Layer, Some(l), l, &mut tensors, &mut lossy)?;
        log(&format!("stream {}/{total}", l + 1));
    }
    if merged > 0 {
        log(&format!("{merged} hyper-connection mix-down matrices hold the block inject (mlx-lm): split into {hc_rank} mix + {hc_n} inject rows"));
    }
    put_mats(&mut w, &whole(&[embed_name.clone()]), Role::Embed, None, embed_stream, &mut tensors, &mut lossy)?;
    put_mats(&mut w, &whole(&[head_name.clone()]), Role::LmHead, None, head_stream, &mut tensors, &mut lossy)?;
    put_mats(&mut w, &whole(&mixer), Role::Extra, None, mixer_stream, &mut tensors, &mut lossy)?;
    log(&format!("stream {}/{total}", nl + 3));
    for (p, (l, sh, _)) in ple_meta.iter().zip(&tables) {
        for (k, n) in sh.iter().enumerate() {
            let t = ck.get(n)?;
            let qm = if mx.is_quant(n) { Some(mx.qmat(n)?) } else { None };
            let f8 = t.dtype == "FP8";
            ensure!(qm.is_some() || f8 || t.dtype == "BF16", "{n} is {}: the n-gram table must be BF16, FP8 or MLX-quantized", t.dtype);
            ensure!(!f8 || ck.nvf.f8[n].mode != 2, "{n}: an FP8 n-gram table with per-row scales is not supported");
            let rows = mx.shape(t)?[0];
            let nb = rows.div_ceil(p.block_rows);
            let blobs: Vec<Vec<u8>> = (0..nb)
                .into_par_iter()
                .map(|b| {
                    let r0 = b * p.block_rows;
                    let r = p.block_rows.min(rows - r0);
                    match &qm {
                        Some(q) => mx.blob(q, r0, r),
                        // FP8 (NVIDIA's NVFP4 release): the release's bytes, each block with the table's one scale
                        None if f8 => ck.lowbit_blob(t, r0, r),
                        None => huff4::compress(&ck.bf16_range(t, r0 * p.dim, r * p.dim)?, r, p.dim),
                    }
                })
                .collect::<Result<_>>()?;
            tensors.push(tref(t, "table", p.table_stream0 + k, None, None));
            w.put(&blobs, 2 * (rows * p.dim) as u64, Role::Extra, Some(*l), None)?;
            log(&format!("stream {}/{total} (n-gram table of layer {l}, shard {}/{})", p.table_stream0 + k + 1, k + 1, sh.len()));
        }
    }
    for l in 0..nl {
        let e_of = |c: usize| c / 3;
        let parts: Vec<(Vec<Vec<u8>>, u64)> = experts[l]
            .par_iter()
            .map(|ex| {
                let mut blobs = Vec::with_capacity(3);
                let mut raw = 0u64;
                for (n, code) in ex {
                    let t = ck.get(n)?;
                    if *code >= SW && *code != usize::MAX {
                        // MLX switch_mlp: expert e's rows of the stacked [E, rows, cols] tensor, as released
                        let (e, wk) = ((code - SW) / 3, (code - SW) % 3);
                        let q = mx.qmat(n)?;
                        let r = if wk == 2 { hid } else { inter };
                        raw += 2 * (r * q.cols) as u64;
                        blobs.push(mx.blob(&q, e * r, r)?);
                        continue;
                    }
                    if ck.is_lowbit(t) {
                        // as released; a fused stack [E, 2I, H] / [E, H, I] gives expert e's rows
                        let (r0, r) = match (*code == usize::MAX, code % 3) {
                            (true, _) => (0, t.matrix().0),
                            (false, 0) => (e_of(*code) * 2 * inter, inter),
                            (false, 1) => (e_of(*code) * 2 * inter + inter, inter),
                            _ => (e_of(*code) * hid, hid),
                        };
                        raw += 2 * (r * t.shape[t.shape.len() - 1]) as u64;
                        blobs.push(ck.lowbit_blob(t, r0, r)?);
                        continue;
                    }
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
                if *code >= SW && *code != usize::MAX {
                    let r = if (code - SW) % 3 == 2 { hid } else { inter };
                    tensors.push(tref(t, "mlxa", si, Some(k), Some([e, 0, r])));
                    continue;
                }
                lossy |= t.dtype != "BF16" && !ck.is_lowbit(t);
                let part = (*code != usize::MAX).then(|| match code % 3 {
                    0 => [e, 0, inter],
                    1 => [e, inter, 2 * inter],
                    _ => [e, 0, hid],
                });
                tensors.push(tref(t, if ck.is_lowbit(t) { ck.lowbit_store(t) } else { cstore }, si, Some(k), part));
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
        if !skip_src(n) && !mx.is_side(n) {
            ensure!(placed.contains(n.as_str()), "tensor {n} was not packed");
        }
    }
    if is_mlx {
        log("MLX affine release: quantized matrices kept exactly as released (MLXA), the rest lossless");
    }
    if mlxlm {
        log("mlx-lm layout: RMSNorm weights are stored folded (1 + w); the engine scales by them as stored");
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
        hc: hc_n,
        hc_rank,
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
        norm_folded: mlxlm,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// the tiny fixture's int64 buffers, written by transformers (tools/qwen4/fixture)
    #[test]
    fn ngram_constants_match_transformers() {
        let (m, s, o) = ngram_constants(512, 3, 4, 0, 1234, 997);
        assert_eq!(m, vec![4295158889763781, 17440218147737327, 1270917961434445]);
        assert_eq!(s, vec![997, 1009, 1013, 1019]);
        assert_eq!(o, vec![0, 997, 2006, 3019]);
    }

    /// Qwen4-35B-A3B (unsloth MLX release): the 16 per-head n-gram tables' row counts
    #[test]
    fn ngram_head_sizes_35b() {
        let (_, s, _) = ngram_constants(248320, 3, 16, 0, 1234, 10_000_000);
        let rows = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339];
        assert_eq!(s, rows.to_vec());
    }

    /// Qwen4-35B-A3B: the int64 buffers unsloth's current MLX release ships (mlx-vlm layout, read from the hub
    /// 2026-12-12); its config has no `seed`, so 1234
    #[test]
    fn ngram_constants_35b_release() {
        let (m, _, o) = ngram_constants(248320, 3, 16, 0, 1234, 10_000_000);
        assert_eq!(m, vec![23703573157769, 20109073645365, 8052911324071]);
        assert_eq!(o[..4], [0, 10000019, 20000098, 30000201]);
        assert_eq!(o[15], 150002747);
    }
}
