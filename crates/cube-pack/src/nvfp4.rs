//! NVFP4 checkpoints: a quantized matrix is three or four tensors.
//!
//! * NVIDIA ModelOpt (`quant_algo` NVFP4 / W4A16_NVFP4 / MIXED_PRECISION): `X.weight` (U8, two FP4 codes per byte,
//!   low nibble first), `X.weight_scale` (F8_E4M3, one per 16 weights), `X.weight_scale_2` (F32 or BF16, per tensor),
//!   `X.input_scale` (activations; not used here). Value = `fp4 * weight_scale * weight_scale_2`.
//!   gpt-oss exports stack the experts: `P.gate_up_proj` with `P.gate_up_proj.weight_scale` (+ `.nvfp4_layout`
//!   `[E, out, in]`) as `[E, out, in/2]`, or `P.gate_up_proj_weight_scale` as `[E, in/2, out]` (input-major: the same
//!   bytes transposed). Blocks always run along the input (reduction) axis; an export whose blocks run along the
//!   output axis is refused.
//! * compressed-tensors (`nvfp4-pack-quantized`): `X.weight_packed` (U8), `X.weight_scale` (F8_E4M3),
//!   `X.weight_global_scale` (F32), `X.input_global_scale`. Value = `fp4 * weight_scale / weight_global_scale`.
//!
//! * FP8 E4M3 weights (ModelOpt FP8, compressed-tensors `float-quantized`; NVFP4 releases keep some layers in FP8):
//!   `X.weight` (F8_E4M3) + `X.weight_scale` (F32 / BF16, one per tensor or one per output row; n-gram shards
//!   `P.shard_K.weight` share `P.weight_scale`; none = 1.0). Value = `fp8 * scale`. Kept as `F8E4` blobs.
//!
//! `normalize` turns each into one logical tensor named like an unquantized weight (`X.weight`; stacked experts keep
//! their name), dtype `NVFP4`, shape `[.., out, in]`, and moves its side tensors out of the tensor list, so the stream
//! planners see ordinary matrices. Activation scales and FP8 KV-cache scales (`k_scale`, `v_scale`) are dropped: the
//! engine computes activations in f32 and keeps its own KV cache. `blob` builds an `NVF4` blob from the release's bytes.

use crate::safetensors::TensorInfo;
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;

/// One NVFP4 matrix (or stack of matrices) of the checkpoint.
#[derive(Clone, Debug)]
pub struct NvfPart {
    pub codes: TensorInfo,
    pub scale: TensorInfo,
    pub global: TensorInfo,
    /// 0 = ModelOpt (multiply by the per-tensor scale), 1 = compressed-tensors (divide by it)
    pub kind: u8,
    /// codes stored `[.., in/2, out]` and scales `[.., in/16, out]` (one byte = two inputs of one output)
    pub in_major: bool,
    /// matrices in the stack (product of the leading axes; 1 for a Linear)
    pub lead: usize,
    /// per matrix: rows (outputs) and columns (inputs)
    pub out: usize,
    pub inn: usize,
    /// per matrix, row-major only: the scale table as stored (may be padded beyond out x in/16)
    pub srows: usize,
    pub scols: usize,
}

impl NvfPart {
    /// NVF4 per-tensor scale dtype code of the release's scale (0 f32, 1 bf16)
    fn g_dtype(&self) -> Result<u8> {
        Ok(match self.global.dtype.as_str() {
            "F32" => 0,
            "BF16" => 1,
            d => bail!("{}: per-tensor scale is {d} (F32 or BF16 expected)", self.global.name),
        })
    }
}

/// One FP8 E4M3 matrix (ModelOpt FP8, compressed-tensors `float-quantized`): value = fp8 * scale.
#[derive(Clone, Debug)]
pub struct F8Part {
    /// None: no scale (1.0)
    pub scale: Option<TensorInfo>,
    /// F8E4 mode: 0 none, 1 per tensor, 2 per row
    pub mode: u8,
    /// 0 f32, 1 bf16
    pub s_dtype: u8,
    pub rows: usize,
    pub cols: usize,
}

fn f8_part(t: &TensorInfo, s: Option<&TensorInfo>) -> Result<F8Part> {
    let (rows, cols) = t.matrix();
    let Some(s) = s else { return Ok(F8Part { scale: None, mode: 0, s_dtype: 0, rows, cols }) };
    let s_dtype = match s.dtype.as_str() {
        "F32" => 0,
        "BF16" => 1,
        d => bail!("{}: FP8 scale is {d} (F32 or BF16 expected)", s.name),
    };
    let mode = if s.numel() == 1 {
        1
    } else if s.numel() == rows && (s.shape.len() == 1 || s.shape[1..].iter().all(|&x| x == 1)) {
        2
    } else {
        bail!("{}: FP8 scale of shape {:?} for a {rows} x {cols} matrix (per tensor or per output channel supported)", s.name, s.shape);
    };
    Ok(F8Part { scale: Some(s.clone()), mode, s_dtype, rows, cols })
}

/// An F8E4 blob of rows [r0, r0 + n) of an FP8 matrix (`codes` = its bytes, `scale` = its scale tensor's bytes).
pub fn f8_blob(p: &F8Part, codes: &[u8], scale: &[u8], r0: usize, n: usize) -> Result<Vec<u8>> {
    ensure!(r0 + n <= p.rows, "FP8 rows {r0}..{} of {}", r0 + n, p.rows);
    let w = if p.s_dtype == 1 { 2 } else { 4 };
    let sc: &[u8] = match p.mode {
        0 => &[],
        1 => &scale[..w],
        _ => &scale[r0 * w..(r0 + n) * w],
    };
    cube_vault::fp8::blob(p.mode, p.s_dtype, n, p.cols, &codes[r0 * p.cols..(r0 + n) * p.cols], sc)
}

/// What `normalize` did: the NVFP4 matrices by logical name, the side tensors it took out, the tensors it dropped.
#[derive(Default)]
pub struct Found {
    pub parts: BTreeMap<String, NvfPart>,
    /// FP8 E4M3 matrices (dtype renamed `FP8`) and their scale
    pub f8: BTreeMap<String, F8Part>,
    pub side: BTreeMap<String, TensorInfo>,
    pub dropped: Vec<String>,
}

/// Tensors that describe activations or an FP8 KV cache, not weights.
fn is_activation_scale(n: &str) -> bool {
    [".input_scale", "_input_scale", ".input_global_scale", ".k_scale", ".v_scale", "_k_scale", "_v_scale", ".input_quantizer._amax"].iter().any(|s| n.ends_with(s))
}

/// Find the NVFP4 matrices (see the module docs) and rewrite `tensors` so each is one logical tensor.
pub fn normalize(tensors: &mut BTreeMap<String, TensorInfo>) -> Result<Found> {
    let mut f = Found::default();
    let names: Vec<String> = tensors.keys().cloned().collect();
    let has = |t: &BTreeMap<String, TensorInfo>, n: &str| t.contains_key(n);
    let mut new_logical: Vec<(String, NvfPart)> = Vec::new();
    let mut new_f8: Vec<(String, F8Part)> = Vec::new();
    for n in &names {
        let Some(t) = tensors.get(n) else { continue };
        // compressed-tensors
        if let Some(base) = n.strip_suffix(".weight_packed") {
            let (s, g) = (format!("{base}.weight_scale"), format!("{base}.weight_global_scale"));
            ensure!(has(tensors, &s) && has(tensors, &g), "{n}: compressed-tensors NVFP4 without {s} / {g}");
            let mut side = vec![n.clone(), s.clone(), g.clone()];
            for extra in ["weight_shape", "input_global_scale"] {
                let e = format!("{base}.{extra}");
                if has(tensors, &e) {
                    side.push(e);
                }
            }
            ensure!(!has(tensors, &format!("{base}.weight_zero_point")), "{base}: asymmetric FP4 (a zero point) is not NVFP4");
            let p = part(t, &tensors[&s], &tensors[&g], 1)?;
            new_logical.push((format!("{base}.weight"), p));
            for x in side {
                if let Some(ti) = tensors.get(&x) {
                    f.side.insert(x.clone(), ti.clone());
                }
            }
            continue;
        }
        // ModelOpt: X.weight + X.weight_scale + X.weight_scale_2, or a stacked P + P.weight_scale / P_weight_scale
        if t.dtype != "U8" && t.dtype != "F8_E4M3" {
            continue;
        }
        let mut cands: Vec<(String, String, String, String)> = Vec::new();
        if let Some(b) = n.strip_suffix(".weight") {
            cands.push((format!("{b}.weight_scale"), format!("{b}.weight_scale_2"), format!("{b}.input_scale"), String::new()));
        }
        cands.push((format!("{n}.weight_scale"), format!("{n}.weight_scale_2"), format!("{n}.input_scale"), format!("{n}.nvfp4_layout")));
        cands.push((format!("{n}_weight_scale"), format!("{n}_weight_scale_2"), format!("{n}_input_scale"), String::new()));
        if t.dtype == "F8_E4M3" {
            // FP8 weight: X.weight + X.weight_scale (per tensor or per row), or a shard P.shard_K.weight sharing
            // P.weight_scale; NVFP4 block-scale tensors (X.weight_scale) never end in `.weight`
            let Some(b) = n.strip_suffix(".weight") else { continue };
            let mut sc = vec![format!("{b}.weight_scale")];
            if let Some((parent, k)) = b.rsplit_once(".shard_") {
                if k.parse::<usize>().is_ok() {
                    sc.push(format!("{parent}.weight_scale"));
                }
            }
            ensure!(!has(tensors, &format!("{b}.weight_scale_inv")), "{n}: block-wise FP8 (weight_scale_inv) is not supported");
            let s = sc.into_iter().find(|x| has(tensors, x));
            let fp = f8_part(t, s.as_ref().map(|x| &tensors[x]))?;
            new_f8.push((n.clone(), fp));
            if let Some(s) = s {
                f.side.insert(s.clone(), tensors[&s].clone());
            }
            let i = format!("{b}.input_scale");
            if let Some(ti) = tensors.get(&i) {
                f.side.insert(i, ti.clone());
            }
            continue;
        }
        let Some((s, g, i, lay)) = cands.into_iter().find(|(s, g, _, _)| has(tensors, s) && has(tensors, g)) else {
            continue;
        };
        let p = part(t, &tensors[&s], &tensors[&g], 0)?;
        new_logical.push((n.clone(), p));
        for x in [n.clone(), s, g, i, lay] {
            if let Some(ti) = tensors.get(&x) {
                f.side.insert(x.clone(), ti.clone());
            }
        }
    }
    // the gpt-oss stacked layout tensor must agree with the shapes it describes
    for (name, p) in &new_logical {
        let lay = format!("{name}.nvfp4_layout");
        if let Some(l) = f.side.get(&lay) {
            ensure!(l.dtype == "I32" && l.numel() == 3, "{lay}: expected I32 [3]");
            // checked against the bytes in Checkpoint::open (it needs the file): see `check_layout`
            let _ = p;
        }
    }
    for x in f.side.keys() {
        tensors.remove(x);
    }
    for (name, p) in new_logical {
        let mut shape: Vec<usize> = p.codes.shape[..p.codes.shape.len() - 2].to_vec();
        shape.extend([p.out, p.inn]);
        tensors.insert(name.clone(), TensorInfo { name: name.clone(), dtype: "NVFP4".into(), shape, file: p.codes.file, start: p.codes.start, end: p.codes.end });
        f.parts.insert(name, p);
    }
    for (name, p) in new_f8 {
        if let Some(t) = tensors.get_mut(&name) {
            t.dtype = "FP8".into();
        }
        f.f8.insert(name, p);
    }
    let drop: Vec<String> = tensors.keys().filter(|n| is_activation_scale(n)).cloned().collect();
    for d in drop {
        tensors.remove(&d);
        f.dropped.push(d);
    }
    Ok(f)
}

/// Describe one quantized matrix from its codes, block scales and per-tensor scale tensors.
fn part(c: &TensorInfo, s: &TensorInfo, g: &TensorInfo, kind: u8) -> Result<NvfPart> {
    ensure!(c.dtype == "U8", "{}: NVFP4 codes must be U8, found {}", c.name, c.dtype);
    ensure!(s.dtype == "F8_E4M3", "{}: NVFP4 block scales must be F8_E4M3, found {}", s.name, s.dtype);
    ensure!(c.shape.len() >= 2 && s.shape.len() == c.shape.len(), "{}: codes {:?} vs scales {:?}", c.name, c.shape, s.shape);
    let k = c.shape.len();
    ensure!(c.shape[..k - 2] == s.shape[..k - 2], "{}: codes {:?} vs scales {:?}", c.name, c.shape, s.shape);
    let lead: usize = c.shape[..k - 2].iter().product();
    let (a, b) = (c.shape[k - 2], c.shape[k - 1]);
    let (s1, s2) = (s.shape[k - 2], s.shape[k - 1]);
    let gn = g.numel();
    ensure!(gn == 1 || gn == lead, "{}: {gn} per-tensor scales for {lead} matrices", g.name);
    // row-major [.., out, in/2] with scales [.., out(+pad), in/16(+pad)]; input-major [.., in/2, out] with [.., in/16, out]
    let p = if s1 >= a && s2 * 16 >= 2 * b && s2 * 16 < 2 * b + 16 * 16 {
        NvfPart { codes: c.clone(), scale: s.clone(), global: g.clone(), kind, in_major: false, lead, out: a, inn: 2 * b, srows: s1, scols: s2 }
    } else if s1 * 16 == 2 * a && s2 == b {
        NvfPart { codes: c.clone(), scale: s.clone(), global: g.clone(), kind, in_major: true, lead, out: b, inn: 2 * a, srows: b, scols: s1 }
    } else {
        bail!(
            "{}: codes {:?} with block scales {:?}: the blocks of 16 do not run along the input axis (this NVFP4 layout is not supported)",
            c.name,
            c.shape,
            s.shape
        );
    };
    ensure!(p.inn % cube_vault::nvf4::BLOCK == 0, "{}: {} inputs is not a multiple of 16", c.name, p.inn);
    Ok(p)
}

/// The release's bytes of rows [r0, r0 + n) (over the whole stack, output-major): (codes n x in/2, scales n x scols).
/// Input-major stacks are transposed byte for byte (each byte still holds the same two codes).
pub fn row_bytes(p: &NvfPart, codes: &[u8], scales: &[u8], r0: usize, n: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(r0 + n <= p.lead * p.out, "{}: rows {r0}..{} of {}", p.codes.name, r0 + n, p.lead * p.out);
    let (cb, nb) = (p.inn / 2, p.inn / 16);
    let mut c = Vec::with_capacity(n * cb);
    let mut s = Vec::with_capacity(n * p.scols);
    for r in r0..r0 + n {
        let (e, o) = (r / p.out, r % p.out);
        if p.in_major {
            // codes [e][a][o], scales [e][b][o]
            let (ce, se) = (e * cb * p.out, e * nb * p.out);
            c.extend((0..cb).map(|a| codes[ce + a * p.out + o]));
            s.extend((0..nb).map(|b| scales[se + b * p.out + o]));
        } else {
            let co = (e * p.out + o) * cb;
            c.extend_from_slice(&codes[co..co + cb]);
            let so = (e * p.srows + o) * p.scols;
            s.extend_from_slice(&scales[so..so + p.scols]);
        }
    }
    Ok((c, s))
}

/// The per-tensor scale bytes of matrix e of the stack.
pub fn global_bytes(p: &NvfPart, g: &[u8], e: usize) -> Result<Vec<u8>> {
    let w = if p.g_dtype()? == 1 { 2 } else { 4 };
    let i = if p.global.numel() == 1 { 0 } else { e };
    ensure!(g.len() >= (i + 1) * w, "{}: short", p.global.name);
    Ok(g[i * w..(i + 1) * w].to_vec())
}

/// An NVF4 blob of rows [r0, r0 + n) (one matrix of a stack, or a row slice of one).
pub fn blob(p: &NvfPart, codes: &[u8], scales: &[u8], g: &[u8], r0: usize, n: usize) -> Result<Vec<u8>> {
    let e = r0 / p.out;
    ensure!(n == 0 || (r0 + n - 1) / p.out == e || p.global.numel() == 1, "{}: a slice across matrices with different scales", p.codes.name);
    let (c, s) = row_bytes(p, codes, scales, r0, n)?;
    cube_vault::nvf4::blob(p.kind, p.g_dtype()?, n, p.inn, &c, &s, n, p.scols, &global_bytes(p, g, e)?).with_context(|| p.codes.name.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ti(name: &str, dtype: &str, shape: &[usize]) -> TensorInfo {
        TensorInfo { name: name.into(), dtype: dtype.into(), shape: shape.to_vec(), file: 0, start: 0, end: 0 }
    }

    #[test]
    fn finds_both_layouts_and_the_gptoss_stacks() {
        let mut t: BTreeMap<String, TensorInfo> = BTreeMap::new();
        for x in [
            // ModelOpt Linear + FP8 KV scale
            ti("m.l.0.q.weight", "U8", &[64, 16]),
            ti("m.l.0.q.weight_scale", "F8_E4M3", &[64, 2]),
            ti("m.l.0.q.weight_scale_2", "F32", &[]),
            ti("m.l.0.q.input_scale", "F32", &[]),
            ti("m.l.0.k.k_scale", "F32", &[]),
            // compressed-tensors Linear
            ti("m.l.0.o.weight_packed", "U8", &[32, 32]),
            ti("m.l.0.o.weight_scale", "F8_E4M3", &[32, 4]),
            ti("m.l.0.o.weight_global_scale", "F32", &[1]),
            ti("m.l.0.o.input_global_scale", "F32", &[1]),
            // gpt-oss stack, row-major with a layout tensor
            ti("m.l.0.e.gate_up_proj", "U8", &[4, 96, 24]),
            ti("m.l.0.e.gate_up_proj.weight_scale", "F8_E4M3", &[4, 96, 3]),
            ti("m.l.0.e.gate_up_proj.weight_scale_2", "BF16", &[1]),
            ti("m.l.0.e.gate_up_proj.nvfp4_layout", "I32", &[3]),
            // gpt-oss stack, input-major
            ti("m.l.0.e.down_proj", "U8", &[4, 24, 48]),
            ti("m.l.0.e.down_proj_weight_scale", "F8_E4M3", &[4, 3, 48]),
            ti("m.l.0.e.down_proj_weight_scale_2", "F32", &[]),
            ti("m.l.0.e.down_proj_input_scale", "F32", &[]),
            // untouched
            ti("m.l.0.norm.weight", "BF16", &[48]),
        ] {
            t.insert(x.name.clone(), x);
        }
        let f = normalize(&mut t).unwrap();
        let keys: Vec<&str> = t.keys().map(|s| s.as_str()).collect();
        assert_eq!(keys, ["m.l.0.e.down_proj", "m.l.0.e.gate_up_proj", "m.l.0.norm.weight", "m.l.0.o.weight", "m.l.0.q.weight"]);
        assert_eq!(t["m.l.0.q.weight"].shape, [64, 32]);
        assert_eq!(t["m.l.0.o.weight"].shape, [32, 64]);
        assert_eq!(t["m.l.0.e.gate_up_proj"].shape, [4, 96, 48]);
        assert_eq!(t["m.l.0.e.down_proj"].shape, [4, 48, 48]);
        assert_eq!(f.parts["m.l.0.o.weight"].kind, 1);
        assert!(f.parts["m.l.0.e.down_proj"].in_major && !f.parts["m.l.0.e.gate_up_proj"].in_major);
        assert!(f.dropped.contains(&"m.l.0.k.k_scale".to_string()));
        // blocks along the output axis: refused
        let mut bad: BTreeMap<String, TensorInfo> = BTreeMap::new();
        for x in [ti("e.gate_up_proj", "U8", &[2, 24, 96]), ti("e.gate_up_proj_weight_scale", "F8_E4M3", &[2, 48, 6]), ti("e.gate_up_proj_weight_scale_2", "F32", &[])] {
            bad.insert(x.name.clone(), x);
        }
        assert!(normalize(&mut bad).is_err());
    }

    #[test]
    fn finds_fp8_weights() {
        let mut t: BTreeMap<String, TensorInfo> = BTreeMap::new();
        for x in [
            ti("a.in_proj.weight", "F8_E4M3", &[32, 64]),
            ti("a.in_proj.weight_scale", "BF16", &[32, 1]),
            ti("p.ng.shard_0.weight", "F8_E4M3", &[100, 16]),
            ti("p.ng.shard_1.weight", "F8_E4M3", &[100, 16]),
            ti("p.ng.weight_scale", "F32", &[1]),
            ti("p.ng.input_scale", "F32", &[1]),
            ti("b.x.weight", "F8_E4M3", &[8, 16]),
            // an NVFP4 matrix next to them
            ti("m.q.weight", "U8", &[64, 16]),
            ti("m.q.weight_scale", "F8_E4M3", &[64, 2]),
            ti("m.q.weight_scale_2", "F32", &[]),
        ] {
            t.insert(x.name.clone(), x);
        }
        let f = normalize(&mut t).unwrap();
        let keys: Vec<&str> = t.keys().map(|s| s.as_str()).collect();
        assert_eq!(keys, ["a.in_proj.weight", "b.x.weight", "m.q.weight", "p.ng.shard_0.weight", "p.ng.shard_1.weight"]);
        assert_eq!(t["a.in_proj.weight"].dtype, "FP8");
        assert_eq!(t["m.q.weight"].dtype, "NVFP4");
        assert_eq!((f.f8["a.in_proj.weight"].mode, f.f8["a.in_proj.weight"].s_dtype), (2, 1));
        assert_eq!((f.f8["p.ng.shard_1.weight"].mode, f.f8["p.ng.shard_1.weight"].s_dtype), (1, 0));
        assert_eq!(f.f8["b.x.weight"].mode, 0);
        // a per-row scale
        let p = &f.f8["a.in_proj.weight"];
        let codes: Vec<u8> = (0..32 * 64).map(|i| i as u8).collect();
        let sc: Vec<u8> = (0..32u16).flat_map(|r| (0x3f80u16 + r).to_le_bytes()).collect();
        let b = f8_blob(p, &codes, &sc, 3, 2).unwrap();
        let v = cube_vault::fp8::F8::parse(&b).unwrap();
        assert_eq!(v.parts(), (&codes[3 * 64..5 * 64], &sc[6..10]));
    }

    #[test]
    fn input_major_rows_are_the_transposed_bytes() {
        // 1 matrix, out 2, in 32: codes [in/2=16][out=2], scales [in/16=2][out=2]
        let p = NvfPart {
            codes: ti("c", "U8", &[1, 16, 2]),
            scale: ti("s", "F8_E4M3", &[1, 2, 2]),
            global: ti("g", "F32", &[]),
            kind: 0,
            in_major: true,
            lead: 1,
            out: 2,
            inn: 32,
            srows: 2,
            scols: 2,
        };
        let codes: Vec<u8> = (0..32).collect();
        let scales = vec![10, 11, 20, 21];
        let (c, s) = row_bytes(&p, &codes, &scales, 1, 1).unwrap();
        assert_eq!(c, (0..16).map(|a| (2 * a + 1) as u8).collect::<Vec<_>>());
        assert_eq!(s, vec![11, 21]);
    }
}
