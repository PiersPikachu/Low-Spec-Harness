//! `F8E4`: an FP8 E4M3 matrix kept exactly as released (ModelOpt FP8, compressed-tensors `float-quantized`, the FP8
//! n-gram tables of NVIDIA's Qwen4 NVFP4 release).
//!
//! Every weight is one `float8_e4m3fn` byte; the value is `fp8 * scale`, with no scale, one scale for the tensor (a
//! release may share one between tensors, as the n-gram shards do), or one per row (compressed-tensors per channel).
//! `fp8 * scale` is one rounding in f32; a row's dot product is `scale * sum_j fp8_j x_j`.
//!
//! Blob (little endian, 16-byte header): `"F8E4", u32 rows, u32 cols, u8 mode (0 none, 1 per tensor, 2 per row),
//! u8 s_dtype (0 f32, 1 bf16), u16 0`, then the scales as released (`mode` 1: one, 2: `rows`; 4 or 2 bytes each),
//! zero padding to a multiple of 4, then `codes [rows][cols]`.

use anyhow::{bail, ensure, Result};

pub const MAGIC: &[u8; 4] = b"F8E4";
pub const HDR: usize = 16;

pub fn is_f8(blob: &[u8]) -> bool {
    blob.len() >= 4 && &blob[0..4] == MAGIC
}

/// FP8 E4M3 as f32 (the table in `nvf4`).
#[inline]
pub fn e4m3(b: u8) -> f32 {
    crate::nvf4::E4M3[b as usize]
}

fn scale_bytes(mode: u8, s_dtype: u8, rows: usize) -> usize {
    let w = if s_dtype == 1 { 2 } else { 4 };
    let n = match mode {
        0 => 0,
        1 => 1,
        _ => rows,
    };
    (n * w + 3) & !3
}

/// Build a blob from the release's bytes: `codes` rows x cols, `scales` the scale bytes (empty, one, or one per row).
pub fn blob(mode: u8, s_dtype: u8, rows: usize, cols: usize, codes: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    ensure!(mode <= 2 && s_dtype <= 1, "F8E4: mode {mode} / scale dtype {s_dtype}");
    ensure!(codes.len() == rows * cols, "FP8 codes: {} bytes, expected {}", codes.len(), rows * cols);
    let w = if s_dtype == 1 { 2 } else { 4 };
    let want = match mode {
        0 => 0,
        1 => w,
        _ => rows * w,
    };
    ensure!(scales.len() == want, "FP8 scales: {} bytes, expected {want}", scales.len());
    let sb = scale_bytes(mode, s_dtype, rows);
    let mut b = Vec::with_capacity(HDR + sb + codes.len());
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    b.extend_from_slice(&(cols as u32).to_le_bytes());
    b.push(mode);
    b.push(s_dtype);
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(scales);
    b.resize(HDR + sb, 0);
    b.extend_from_slice(codes);
    Ok(b)
}

#[derive(Clone, Copy)]
pub struct F8<'a> {
    pub rows: usize,
    pub cols: usize,
    pub mode: u8,
    pub s_dtype: u8,
    scales: &'a [u8],
    codes: &'a [u8],
}

fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl<'a> F8<'a> {
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        ensure!(blob.len() >= HDR && is_f8(blob), "not an F8E4 blob");
        let rows = u32at(blob, 4) as usize;
        let cols = u32at(blob, 8) as usize;
        let (mode, s_dtype) = (blob[12], blob[13]);
        if mode > 2 || s_dtype > 1 {
            bail!("F8E4: unknown mode {mode} / scale dtype {s_dtype}");
        }
        let sb = scale_bytes(mode, s_dtype, rows);
        ensure!(blob.len() >= HDR + sb + rows * cols, "F8E4 blob truncated");
        let w = if s_dtype == 1 { 2 } else { 4 };
        let sl = match mode {
            0 => 0,
            1 => w,
            _ => rows * w,
        };
        Ok(F8 { rows, cols, mode, s_dtype, scales: &blob[HDR..HDR + sl], codes: &blob[HDR + sb..HDR + sb + rows * cols] })
    }
    #[inline]
    pub fn row_codes(&self, r: usize) -> &'a [u8] {
        &self.codes[r * self.cols..(r + 1) * self.cols]
    }
    /// Row r's scale (1.0 without one).
    #[inline]
    pub fn scale(&self, r: usize) -> f32 {
        let i = match self.mode {
            0 => return 1.0,
            1 => 0,
            _ => r,
        };
        if self.s_dtype == 1 {
            f32::from_bits((u16::from_le_bytes([self.scales[2 * i], self.scales[2 * i + 1]]) as u32) << 16)
        } else {
            f32::from_le_bytes(self.scales[4 * i..4 * i + 4].try_into().unwrap())
        }
    }
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let s = self.scale(r);
        for (o, &q) in out.iter_mut().zip(self.row_codes(r)) {
            *o = if self.mode == 0 { e4m3(q) } else { e4m3(q) * s };
        }
    }
    pub fn dequant(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequant_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
    /// The release's bytes: (codes, scale bytes)
    pub fn parts(&self) -> (&'a [u8], &'a [u8]) {
        (self.codes, self.scales)
    }
}

/// Row r from a blob read in pieces: (offset of row r's codes, its length, offset of its scale bytes, their length).
pub fn row_offsets(hdr: &[u8], r: usize) -> (usize, usize, usize, usize) {
    let rows = u32at(hdr, 4) as usize;
    let cols = u32at(hdr, 8) as usize;
    let (mode, s_dtype) = (hdr[12], hdr[13]);
    let w = if s_dtype == 1 { 2 } else { 4 };
    let (so, sl) = match mode {
        0 => (HDR, 0),
        1 => (HDR, w),
        _ => (HDR + r * w, w),
    };
    (HDR + scale_bytes(mode, s_dtype, rows) + r * cols, cols, so, sl)
}

/// Dequantize one row from its codes and its scale bytes (`hdr` = the blob's first 16 bytes).
pub fn dequant_parts(hdr: &[u8], codes: &[u8], sc: &[u8], out: &mut [f32]) {
    let (mode, s_dtype) = (hdr[12], hdr[13]);
    let s = match (mode, s_dtype) {
        (0, _) => 1.0,
        (_, 1) => f32::from_bits((u16::from_le_bytes([sc[0], sc[1]]) as u32) << 16),
        _ => f32::from_le_bytes(sc[0..4].try_into().unwrap()),
    };
    for (o, &q) in out.iter_mut().zip(codes) {
        *o = if mode == 0 { e4m3(q) } else { e4m3(q) * s };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_round_trip() {
        let codes: Vec<u8> = (0..3 * 8).map(|i| (i * 5 % 0x7e) as u8).collect();
        let none = blob(0, 0, 3, 8, &codes, &[]).unwrap();
        let tens = blob(1, 0, 3, 8, &codes, &0.25f32.to_le_bytes()).unwrap();
        let rows: Vec<u8> = [0x3f80u16, 0x4000, 0x3f00].iter().flat_map(|x| x.to_le_bytes()).collect(); // bf16 1, 2, 0.5
        let per = blob(2, 1, 3, 8, &codes, &rows).unwrap();
        assert_eq!(per.len() % 4, 0);
        let (n, t, p) = (F8::parse(&none).unwrap(), F8::parse(&tens).unwrap(), F8::parse(&per).unwrap());
        for r in 0..3 {
            for j in 0..8 {
                let v = e4m3(codes[r * 8 + j]);
                assert_eq!(n.dequant()[r * 8 + j], v);
                assert_eq!(t.dequant()[r * 8 + j], v * 0.25);
                assert_eq!(p.dequant()[r * 8 + j], v * [1.0, 2.0, 0.5][r]);
            }
            let mut o = vec![0f32; 8];
            let (co, cl, so, sl) = row_offsets(&per, r);
            dequant_parts(&per[..HDR], &per[co..co + cl], &per[so..so + sl], &mut o);
            assert_eq!(&o[..], &p.dequant()[r * 8..r * 8 + 8]);
        }
        assert_eq!(p.parts(), (&codes[..], &rows[..]));
    }
}
