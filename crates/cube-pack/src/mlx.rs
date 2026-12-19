//! MLX affine-quantized checkpoints (mlx-lm `quantize`, mode "affine"): a quantized matrix `X` is three tensors,
//! `X.weight` (U32, codes packed 32/bits per word), `X.scales` and `X.biases` (BF16, one per group of `group_size`).
//! Stacked experts (`switch_mlp.*`) carry a leading expert axis. Group size and bits come from the config's
//! `quantization` block (per-module overrides first); bits are also checked against the tensor shapes.

use crate::safetensors::{Checkpoint, TensorInfo};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

pub struct Mlx<'a> {
    ck: &'a Checkpoint,
    q: Option<Value>,
}

/// One quantized matrix of the checkpoint: names and its logical shape.
pub struct QMat<'a> {
    pub w: &'a TensorInfo,
    pub s: &'a TensorInfo,
    pub b: &'a TensorInfo,
    pub bits: u32,
    pub gs: usize,
    /// u32 words per row
    pub words: usize,
    /// groups per row
    pub ng: usize,
    /// logical columns (ng * gs)
    pub cols: usize,
    /// rows over all leading axes
    pub rows: usize,
}

impl<'a> Mlx<'a> {
    pub fn new(ck: &'a Checkpoint) -> Mlx<'a> {
        let q = ck.config.get("quantization").or_else(|| ck.config.get("quantization_config")).cloned();
        Mlx { ck, q }
    }
    /// Is this checkpoint MLX-quantized at all?
    pub fn any(&self) -> bool {
        self.ck.tensors.keys().any(|n| n.ends_with(".scales"))
    }
    fn base(n: &str) -> Option<&str> {
        n.strip_suffix(".weight")
    }
    /// `X.scales` / `X.biases` that belong to a quantized `X.weight` (consumed with it).
    pub fn is_side(&self, n: &str) -> bool {
        let b = n.strip_suffix(".scales").or_else(|| n.strip_suffix(".biases"));
        b.map_or(false, |b| self.ck.tensors.contains_key(&format!("{b}.weight")))
    }
    pub fn is_quant(&self, n: &str) -> bool {
        Self::base(n).map_or(false, |b| self.ck.tensors.contains_key(&format!("{b}.scales")) && self.ck.tensors.contains_key(&format!("{b}.biases")))
    }
    /// The per-module override for `base`, else the defaults: (group_size, bits)
    fn params(&self, base: &str) -> (Option<usize>, Option<u32>) {
        let Some(q) = &self.q else { return (None, None) };
        // (group size, bits) of the module's override, else the defaults
        let get = |v: &Value| (v.get("group_size").and_then(|x| x.as_u64()).map(|x| x as usize), v.get("bits").and_then(|x| x.as_u64()).map(|x| x as u32));
        let mut keys = vec![base.to_string()];
        if let Some(s) = base.strip_prefix("language_model.") {
            keys.push(s.to_string());
        }
        for k in &keys {
            if let Some(o) = q.get(k) {
                if o.is_object() {
                    return get(o);
                }
            }
        }
        get(q)
    }
    pub fn qmat(&self, wname: &str) -> Result<QMat<'a>> {
        let base = Self::base(wname).with_context(|| format!("{wname}: not a .weight"))?;
        let w = self.ck.get(wname)?;
        let s = self.ck.get(&format!("{base}.scales"))?;
        let b = self.ck.get(&format!("{base}.biases"))?;
        ensure!(w.dtype == "U32", "{wname}: quantized codes must be U32, found {}", w.dtype);
        ensure!(s.dtype == "BF16" && b.dtype == "BF16", "{base}: scales/biases must be BF16 ({} / {})", s.dtype, b.dtype);
        ensure!(s.shape == b.shape, "{base}: scales {:?} vs biases {:?}", s.shape, b.shape);
        ensure!(w.shape.len() == s.shape.len() && w.shape[..w.shape.len() - 1] == s.shape[..s.shape.len() - 1], "{base}: codes {:?} vs scales {:?}", w.shape, s.shape);
        let words = *w.shape.last().unwrap();
        let ng = *s.shape.last().unwrap();
        let (gs_cfg, bits_cfg) = self.params(base);
        // bits * cols = 32 * words, cols = ng * gs
        let gs = match gs_cfg {
            Some(g) => g,
            None => {
                let b = bits_cfg.context("no group_size / bits in the config's quantization block")? as usize;
                ensure!((32 * words) % (b * ng) == 0, "{base}: cannot infer the group size");
                32 * words / (b * ng)
            }
        };
        let cols = ng * gs;
        ensure!((32 * words) % cols == 0, "{base}: {words} words for {cols} columns");
        let bits = (32 * words / cols) as u32;
        if let Some(bc) = bits_cfg {
            ensure!(bc == bits, "{base}: shapes say {bits} bits, the config {bc}");
        }
        if !(2..=8).contains(&bits) {
            bail!("{base}: {bits}-bit MLX codes are not supported (2..8)");
        }
        let rows = w.numel() / words;
        Ok(QMat { w, s, b, bits, gs, words, ng, cols, rows })
    }
    /// Logical shape of a tensor: a quantized `.weight` gets its real column count.
    pub fn shape(&self, t: &TensorInfo) -> Result<Vec<usize>> {
        if self.is_quant(&t.name) {
            let q = self.qmat(&t.name)?;
            let mut s = t.shape.clone();
            *s.last_mut().unwrap() = q.cols;
            Ok(s)
        } else {
            Ok(t.shape.clone())
        }
    }
    /// The release's bytes of rows [r0, r0 + n) (over all leading axes): (codes, scales, biases).
    pub fn parts(&self, q: &QMat, r0: usize, n: usize) -> Result<(&'a [u8], &'a [u8], &'a [u8])> {
        ensure!(r0 + n <= q.rows, "{}: rows {r0}..{} of {}", q.w.name, r0 + n, q.rows);
        let (cw, sw) = (4 * q.words, 2 * q.ng);
        Ok((&self.ck.bytes(q.w)[r0 * cw..(r0 + n) * cw], &self.ck.bytes(q.s)[r0 * sw..(r0 + n) * sw], &self.ck.bytes(q.b)[r0 * sw..(r0 + n) * sw]))
    }
    /// An MLXA blob of rows [r0, r0 + n).
    pub fn blob(&self, q: &QMat, r0: usize, n: usize) -> Result<Vec<u8>> {
        let (c, s, b) = self.parts(q, r0, n)?;
        cube_vault::mlxa::blob(q.bits, q.gs, n, q.cols, c, s, b)
    }
}
