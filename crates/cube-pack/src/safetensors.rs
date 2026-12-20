//! Minimal safetensors reader (memory-mapped, one shard at a time is enough for the packer).

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<usize>().max(if self.shape.is_empty() { 1 } else { 0 })
    }
    /// rows, cols of the 2-D view (leading dimension, product of the rest)
    pub fn matrix(&self) -> (usize, usize) {
        let rows = self.shape[0];
        (rows, self.shape[1..].iter().product())
    }
}

pub struct Checkpoint {
    pub dir: PathBuf,
    pub files: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub config: serde_json::Value,
    /// NVFP4 matrices (logical name -> parts) and the tensors folded into them or dropped (`crate::nvfp4`)
    pub nvf: crate::nvfp4::Found,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint> {
        // `cube download` marks a folder complete only once every file is in and hash-checked
        if let Ok(t) = std::fs::read_to_string(dir.join(".cube_download.json")) {
            if let Ok(st) = serde_json::from_str::<serde_json::Value>(&t) {
                ensure!(
                    st["complete"] != serde_json::Value::Bool(false),
                    "{}: its download is not finished (stopped in {}) - run the download again; it continues where it stopped",
                    dir.display(),
                    st["partial"].as_object().filter(|m| !m.is_empty()).map_or("between files".to_string(), |m| m.keys().cloned().collect::<Vec<_>>().join(", "))
                );
            }
        }
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json missing")?).with_context(|| format!("{}: not valid JSON", dir.join("config.json").display()))?;
        let idx = dir.join("model.safetensors.index.json");
        let mut names: Vec<String> = if idx.exists() {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx)?).with_context(|| format!("{}: not valid JSON", idx.display()))?;
            let mut s: Vec<String> = v["weight_map"].as_object().context("weight_map")?.values().filter_map(|x| x.as_str().map(String::from)).collect();
            s.sort();
            s.dedup();
            s
        } else {
            let mut s: Vec<String> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string()))
                .filter(|n| n.ends_with(".safetensors"))
                .collect();
            s.sort();
            s
        };
        ensure!(!names.is_empty(), "no .safetensors files in {}", dir.display());
        let mut files = Vec::new();
        let mut maps = Vec::new();
        let mut tensors = BTreeMap::new();
        for (fi, n) in names.drain(..).enumerate() {
            let p = dir.join(&n);
            let f = std::fs::File::open(&p).with_context(|| format!("cannot open {}", p.display()))?;
            let m = unsafe { Mmap::map(&f)? };
            ensure!(m.len() >= 8, "{n}: too short");
            let hl = u64::from_le_bytes(m[0..8].try_into()?) as usize;
            let hdr: serde_json::Value = serde_json::from_slice(&m[8..8 + hl])?;
            let data0 = 8 + hl;
            for (k, v) in hdr.as_object().context("bad header")? {
                if k == "__metadata__" {
                    continue;
                }
                let o = v["data_offsets"].as_array().context("data_offsets")?;
                let (s, e) = (o[0].as_u64().unwrap() as usize, o[1].as_u64().unwrap() as usize);
                tensors.insert(
                    k.clone(),
                    TensorInfo {
                        name: k.clone(),
                        dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                        shape: v["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                        file: fi,
                        start: data0 + s,
                        end: data0 + e,
                    },
                );
            }
            files.push(p);
            maps.push(m);
        }
        let nvf = crate::nvfp4::normalize(&mut tensors)?;
        let ck = Checkpoint { dir: dir.to_path_buf(), files, maps, tensors, config, nvf };
        // a gpt-oss stack's `nvfp4_layout` ([E, out, in]) must agree with the shapes read from the codes and scales
        for (n, p) in &ck.nvf.parts {
            if let Some(l) = ck.nvf.side.get(&format!("{n}.nvfp4_layout")) {
                let v: Vec<i32> = ck.bytes(l).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                ensure!(v == [p.lead as i32, p.out as i32, p.inn as i32], "{n}: nvfp4_layout {v:?}, but the codes say [{}, {}, {}]", p.lead, p.out, p.inn);
            }
        }
        Ok(ck)
    }

    /// Is this logical tensor an NVFP4 matrix (or stack)?
    /// NVFP4 or FP8: a matrix kept as released (an `NVF4` / `F8E4` blob)
    pub fn is_lowbit(&self, t: &TensorInfo) -> bool {
        t.dtype == "NVFP4" || t.dtype == "FP8"
    }
    /// The vault store name of a kept-as-released matrix
    pub fn lowbit_store(&self, t: &TensorInfo) -> &'static str {
        if t.dtype == "FP8" {
            "fp8"
        } else {
            "nvf4"
        }
    }
    /// Blob of rows [r0, r0 + n) of an NVFP4 / FP8 matrix (rows over the whole stack for a stacked tensor)
    pub fn lowbit_blob(&self, t: &TensorInfo, r0: usize, n: usize) -> Result<Vec<u8>> {
        if t.dtype == "FP8" {
            let p = self.nvf.f8.get(&t.name).with_context(|| format!("{}: not an FP8 tensor", t.name))?;
            let sc = p.scale.as_ref().map_or(&[][..], |s| self.bytes(s));
            return crate::nvfp4::f8_blob(p, self.bytes(t), sc, r0, n);
        }
        self.nvf4_blob(t, r0, n)
    }
    pub fn is_nvf4(&self, t: &TensorInfo) -> bool {
        t.dtype == "NVFP4"
    }

    /// An NVF4 blob of rows [r0, r0 + n) of an NVFP4 tensor (rows over all leading axes, output-major)
    pub fn nvf4_blob(&self, t: &TensorInfo, r0: usize, n: usize) -> Result<Vec<u8>> {
        let p = self.nvf.parts.get(&t.name).with_context(|| format!("{}: not an NVFP4 tensor", t.name))?;
        crate::nvfp4::blob(p, self.bytes(&p.codes), self.bytes(&p.scale), self.bytes(&p.global), r0, n)
    }

    /// The release's bytes of rows [r0, r0 + n) of an NVFP4 tensor: (codes, scales, per-tensor scale), for verify-source
    pub fn nvf4_parts(&self, name: &str, r0: usize, n: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, &crate::nvfp4::NvfPart)> {
        let p = self.nvf.parts.get(name).with_context(|| format!("{name}: not an NVFP4 tensor"))?;
        let (c, s) = crate::nvfp4::row_bytes(p, self.bytes(&p.codes), self.bytes(&p.scale), r0, n)?;
        Ok((c, s, crate::nvfp4::global_bytes(p, self.bytes(&p.global), r0 / p.out.max(1))?, p))
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} missing"))
    }
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.maps[t.file][t.start..t.end]
    }

    /// bf16 bits of a matrix; F16/F32 only when `convert` (rounded to nearest even, NaN -> 0x7FC0: lossy)
    pub fn bf16_bits(&self, t: &TensorInfo, convert: bool) -> Result<Vec<u16>> {
        let b = self.bytes(t);
        match t.dtype.as_str() {
            "BF16" => Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
            "F16" | "F32" if convert => Ok(self.f32(t)?.into_iter().map(f32_to_bf16).collect()),
            "NVFP4" => bail!("{} is NVFP4: this part of the packer has no NVFP4 path for it", t.name),
            d => bail!("{} is {d}: matrices must be BF16 to stay lossless (convert = rounding to bf16, lossy)", t.name),
        }
    }

    /// raw bf16 bits of elements [start, start + n) of a BF16 tensor (row-major), without reading the rest
    pub fn bf16_range(&self, t: &TensorInfo, start: usize, n: usize) -> Result<Vec<u16>> {
        ensure!(t.dtype == "BF16", "{} is {}: expected BF16", t.name, t.dtype);
        ensure!(start + n <= t.numel(), "{}: elements {start}..{} out of range", t.name, start + n);
        Ok(self.bytes(t)[2 * start..2 * (start + n)].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// values of an I64 tensor (exact)
    pub fn i64s(&self, t: &TensorInfo) -> Result<Vec<i64>> {
        ensure!(t.dtype == "I64", "{} is {}: expected I64", t.name, t.dtype);
        Ok(self.bytes(t).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let b = self.bytes(t);
        Ok(match t.dtype.as_str() {
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            d => bail!("{}: unsupported dtype {d}", t.name),
        })
    }
}

pub fn f32_to_bf16(f: f32) -> u16 {
    if f.is_nan() {
        return 0x7FC0;
    }
    let u = f.to_bits() as u64;
    ((u + ((u >> 16) & 1) + 0x7FFF) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
