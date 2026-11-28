//! Rank-1 weight patches (`--patch file.wpat`): matrix W of layer l acts as W - u w^T, applied after the matvec
//! (y -= u (w . x), before the bias), so the vault stays bit-exact. Same file format and arithmetic as the C engine's
//! make_engine_patch.py: 'WPAT', u32 count, then per patch i32 layer, i32 k, i32 out_dim, i32 in_dim,
//! f32 u[out_dim], f32 w[in_dim]. k: 0 q, 1 k, 2 v, 3 o, 4 gate, 5 up, 6 down (dense MLP).

use anyhow::{bail, ensure, Context, Result};
use cube_vault::meta::ModelMeta;
use std::path::Path;

pub const MATS: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

#[derive(Clone, Debug)]
pub struct Patch {
    pub l: usize,
    pub k: usize,
    pub u: Vec<f32>,
    pub w: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Patches {
    pub list: Vec<Patch>,
    pub source: String,
}

/// (out_dim, in_dim) of matrix k
pub fn dims(m: &ModelMeta, k: usize) -> (usize, usize) {
    let (q, kv) = (m.heads * m.head_dim, m.kv_heads * m.head_dim);
    let od = [q, kv, kv, m.hidden, m.inter, m.inter, m.hidden];
    let id = [m.hidden, m.hidden, m.hidden, q, m.hidden, m.hidden, m.inter];
    (od[k], id[k])
}

impl Patches {
    pub fn load(path: &Path, m: &ModelMeta) -> Result<Patches> {
        let b = std::fs::read(path).with_context(|| format!("cannot read patch file {}", path.display()))?;
        ensure!(b.len() >= 8 && &b[..4] == b"WPAT", "{} is not a patch file (no WPAT header)", path.display());
        let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let mut o = 8usize;
        let i32_at = |o: usize| -> Result<i32> { Ok(i32::from_le_bytes(b.get(o..o + 4).context("patch file truncated")?.try_into().unwrap())) };
        let f32s = |o: usize, c: usize| -> Result<Vec<f32>> {
            let s = b.get(o..o + 4 * c).context("patch file truncated")?;
            Ok(s.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect())
        };
        let mut list = Vec::with_capacity(n);
        for _ in 0..n {
            let (l, k, od, id) = (i32_at(o)?, i32_at(o + 4)?, i32_at(o + 8)?, i32_at(o + 12)?);
            o += 16;
            if l < 0 || l as usize >= m.layers || !(0..=6).contains(&k) {
                bail!("patch does not match this model's shapes (layer {l}, matrix {k})");
            }
            let (eod, eid) = dims(m, k as usize);
            if od as usize != eod || id as usize != eid {
                bail!("patch does not match this model's shapes ({} of layer {l} is {eod}x{eid}, the patch says {od}x{id})", MATS[k as usize]);
            }
            let u = f32s(o, eod)?;
            o += 4 * eod;
            let w = f32s(o, eid)?;
            o += 4 * eid;
            list.push(Patch { l: l as usize, k: k as usize, u, w });
        }
        Ok(Patches { list, source: path.display().to_string() })
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// y (n x od) -= u (w . x) for every patch of (l, k); x is n x id. Arithmetic as in the C engine: the dot product
    /// in f64, rounded to f32, then y[r] -= s * u[r] in f32.
    pub fn apply(&self, l: usize, k: usize, x: &[f32], y: &mut [f32], n: usize) {
        for p in self.list.iter().filter(|p| p.l == l && p.k == k) {
            let (id, od) = (p.w.len(), p.u.len());
            for t in 0..n {
                let xs = &x[t * id..(t + 1) * id];
                let mut d = 0f64;
                for j in 0..id {
                    d += p.w[j] as f64 * xs[j] as f64;
                }
                let s = d as f32;
                let ys = &mut y[t * od..(t + 1) * od];
                for r in 0..od {
                    ys[r] -= s * p.u[r];
                }
            }
        }
    }

    /// write a patch file (tests, tools)
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut b = b"WPAT".to_vec();
        b.extend((self.list.len() as u32).to_le_bytes());
        for p in &self.list {
            for v in [p.l as i32, p.k as i32, p.u.len() as i32, p.w.len() as i32] {
                b.extend(v.to_le_bytes());
            }
            for v in p.u.iter().chain(&p.w) {
                b.extend(v.to_le_bytes());
            }
        }
        std::fs::write(path, b)?;
        Ok(())
    }
}
