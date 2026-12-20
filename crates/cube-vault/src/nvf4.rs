//! `NVF4`: an NVFP4 matrix kept exactly as released (NVIDIA ModelOpt or compressed-tensors `nvfp4-pack-quantized`).
//!
//! Every weight is an FP4 E2M1 code (two per byte, low nibble first, sign in bit 3: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and
//! their negatives); every 16 consecutive weights of a row share an FP8 E4M3 scale `s`; the matrix has one per-tensor
//! scale `g`. The value is
//! * ModelOpt (`weight`, `weight_scale`, `weight_scale_2`): `fp4 * s * g`
//! * compressed-tensors (`weight_packed`, `weight_scale`, `weight_global_scale`): `fp4 * s / g`
//!   (its ModelOpt converter writes `weight_global_scale = 1 / weight_scale_2`).
//!
//! `fp4 * s` is exact in f32 (2 + 4 significant bits), so a dequantized weight has one rounding, at `g`.
//! A row's dot product is `g * sum_b s_b * sum_j fp4_j x_j` (or `/ g`).
//!
//! Blob (little endian, 32-byte header): `"NVF4", u32 rows, u32 cols, u8 kind (0 = multiply by g, 1 = divide by g),
//! u8 g_dtype (0 = f32, 1 = bf16), u16 0, u32 scale_rows, u32 scale_cols, u8 g[4] (as released), u32 0`, then
//! `codes [rows][cols/2]`, `scales [scale_rows][scale_cols]` (FP8 E4M3; a release may pad the scale table beyond
//! `rows x cols/16`: the padding is kept so the bytes stay the release's). `verify-source` compares every byte.

use anyhow::{bail, ensure, Result};

pub const MAGIC: &[u8; 4] = b"NVF4";
pub const HDR: usize = 32;
/// weights per FP8 scale
pub const BLOCK: usize = 16;

/// FP4 E2M1 values by code.
pub const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

pub fn is_nvf4(blob: &[u8]) -> bool {
    blob.len() >= 4 && &blob[0..4] == MAGIC
}

/// FP8 E4M3 (`float8_e4m3fn`: bias 7, no infinities; 0x7f / 0xff are NaN) as f32.
pub const fn e4m3(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 15 && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 {
        // subnormal: m/8 * 2^-6
        return s * m * (1.0 / 512.0);
    }
    // (1 + m/8) * 2^(e-7)
    let mut p = 1.0f32;
    let mut k = e - 7;
    while k > 0 {
        p *= 2.0;
        k -= 1;
    }
    while k < 0 {
        p *= 0.5;
        k += 1;
    }
    s * (1.0 + m / 8.0) * p
}

/// All 256 FP8 E4M3 values.
pub static E4M3: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = e4m3(i as u8);
        i += 1;
    }
    t
};

/// The per-tensor scale as released: raw bytes and dtype -> f32 (bf16 widens exactly).
pub fn global_value(raw: [u8; 4], g_dtype: u8) -> f32 {
    match g_dtype {
        1 => f32::from_bits((u16::from_le_bytes([raw[0], raw[1]]) as u32) << 16),
        _ => f32::from_le_bytes(raw),
    }
}

/// Build a blob from the release's bytes. `codes` = rows x cols/2 bytes (output-major), `scales` = scale_rows x
/// scale_cols bytes, `g` = the per-tensor scale's bytes (4 for f32, 2 for bf16).
#[allow(clippy::too_many_arguments)]
pub fn blob(kind: u8, g_dtype: u8, rows: usize, cols: usize, codes: &[u8], scales: &[u8], scale_rows: usize, scale_cols: usize, g: &[u8]) -> Result<Vec<u8>> {
    ensure!(kind <= 1 && g_dtype <= 1, "NVF4: kind {kind} / scale dtype {g_dtype}");
    ensure!(cols % BLOCK == 0, "NVFP4: {cols} columns is not a multiple of {BLOCK}");
    ensure!(codes.len() == rows * cols / 2, "NVFP4 codes: {} bytes, expected {}", codes.len(), rows * cols / 2);
    ensure!(scale_rows >= rows && scale_cols >= cols / BLOCK, "NVFP4 scales {scale_rows} x {scale_cols} for {rows} x {} blocks", cols / BLOCK);
    ensure!(scales.len() == scale_rows * scale_cols, "NVFP4 scales: {} bytes, expected {}", scales.len(), scale_rows * scale_cols);
    ensure!(g.len() == if g_dtype == 1 { 2 } else { 4 }, "NVFP4 per-tensor scale: {} bytes", g.len());
    let mut raw = [0u8; 4];
    raw[..g.len()].copy_from_slice(g);
    let gv = global_value(raw, g_dtype);
    ensure!(gv.is_finite() && gv != 0.0, "NVFP4 per-tensor scale {gv}");
    let mut b = Vec::with_capacity(HDR + codes.len() + scales.len());
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    b.extend_from_slice(&(cols as u32).to_le_bytes());
    b.push(kind);
    b.push(g_dtype);
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(&(scale_rows as u32).to_le_bytes());
    b.extend_from_slice(&(scale_cols as u32).to_le_bytes());
    b.extend_from_slice(&raw);
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(codes);
    b.extend_from_slice(scales);
    Ok(b)
}

/// A parsed NVF4 blob (borrowing its bytes).
#[derive(Clone, Copy)]
pub struct Nvf4<'a> {
    pub rows: usize,
    pub cols: usize,
    /// FP8 scales per row (cols / 16)
    pub nb: usize,
    /// 0: value = fp4 * s * g; 1: value = fp4 * s / g
    pub kind: u8,
    pub g_dtype: u8,
    pub g_raw: [u8; 4],
    /// the per-tensor scale as f32
    pub g: f32,
    pub scale_rows: usize,
    pub scale_cols: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl<'a> Nvf4<'a> {
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        ensure!(blob.len() >= HDR && is_nvf4(blob), "not an NVF4 blob");
        let rows = u32at(blob, 4) as usize;
        let cols = u32at(blob, 8) as usize;
        let (kind, g_dtype) = (blob[12], blob[13]);
        let scale_rows = u32at(blob, 16) as usize;
        let scale_cols = u32at(blob, 20) as usize;
        let mut g_raw = [0u8; 4];
        g_raw.copy_from_slice(&blob[24..28]);
        if kind > 1 || g_dtype > 1 {
            bail!("NVF4: unknown kind {kind} / scale dtype {g_dtype}");
        }
        ensure!(cols % BLOCK == 0 && scale_rows >= rows && scale_cols >= cols / BLOCK, "NVF4 blob inconsistent");
        let c1 = HDR + rows * cols / 2;
        let s1 = c1 + scale_rows * scale_cols;
        ensure!(blob.len() >= s1, "NVF4 blob truncated");
        Ok(Nvf4 { rows, cols, nb: cols / BLOCK, kind, g_dtype, g_raw, g: global_value(g_raw, g_dtype), scale_rows, scale_cols, codes: &blob[HDR..c1], scales: &blob[c1..s1] })
    }
    /// Row r's codes (cols / 2 bytes).
    #[inline]
    pub fn row_codes(&self, r: usize) -> &'a [u8] {
        &self.codes[r * self.cols / 2..(r + 1) * self.cols / 2]
    }
    /// Row r's FP8 scales (cols / 16 bytes; the padding of a padded table left out).
    #[inline]
    pub fn row_scales(&self, r: usize) -> &'a [u8] {
        &self.scales[r * self.scale_cols..r * self.scale_cols + self.nb]
    }
    /// Apply the per-tensor scale to a row sum (or a dequantized `fp4 * s`): one rounding.
    #[inline]
    pub fn apply_g(&self, v: f32) -> f32 {
        if self.kind == 1 {
            v / self.g
        } else {
            v * self.g
        }
    }
    /// The factor a GPU kernel multiplies by (CT: 1/g, rounded once; the CPU divides exactly).
    pub fn g_mul(&self) -> f32 {
        if self.kind == 1 {
            1.0 / self.g
        } else {
            self.g
        }
    }
    /// Row r dequantized: `fp4 * s` exact, then the per-tensor scale (one rounding).
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let (c, s) = (self.row_codes(r), self.row_scales(r));
        for b in 0..self.nb {
            let sc = E4M3[s[b] as usize];
            for k in 0..BLOCK / 2 {
                let byte = c[b * BLOCK / 2 + k];
                out[b * BLOCK + 2 * k] = self.apply_g(FP4[(byte & 15) as usize] * sc);
                out[b * BLOCK + 2 * k + 1] = self.apply_g(FP4[(byte >> 4) as usize] * sc);
            }
        }
    }
    /// The release's bytes: (codes, scales as stored, per-tensor scale bytes).
    pub fn parts(&self) -> (&'a [u8], &'a [u8], Vec<u8>) {
        let n = if self.g_dtype == 1 { 2 } else { 4 };
        (self.codes, self.scales, self.g_raw[..n].to_vec())
    }
    /// The whole matrix dequantized, row-major.
    pub fn dequant(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequant_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Byte offsets inside the blob of row r: (codes, code bytes, scales, scale bytes) - for reading one row from disk.
pub fn row_offsets(hdr: &[u8], r: usize) -> (usize, usize, usize, usize) {
    let rows = u32at(hdr, 4) as usize;
    let cols = u32at(hdr, 8) as usize;
    let scale_cols = u32at(hdr, 20) as usize;
    let cb = cols / 2;
    (HDR + r * cb, cb, HDR + rows * cb + r * scale_cols, cols / BLOCK)
}

/// Dequantize one row from its parts (`hdr` = the blob's first 32 bytes).
pub fn dequant_parts(hdr: &[u8], codes: &[u8], scales: &[u8], out: &mut [f32]) {
    let cols = u32at(hdr, 8) as usize;
    let (kind, g_dtype) = (hdr[12], hdr[13]);
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&hdr[24..28]);
    let g = global_value(raw, g_dtype);
    for b in 0..cols / BLOCK {
        let sc = E4M3[scales[b] as usize];
        for k in 0..BLOCK / 2 {
            let byte = codes[b * BLOCK / 2 + k];
            for (h, q) in [(0, byte & 15), (1, byte >> 4)] {
                let v = FP4[q as usize] * sc;
                out[b * BLOCK + 2 * k + h] = if kind == 1 { v / g } else { v * g };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_table() {
        assert_eq!(E4M3[0x00], 0.0);
        assert_eq!(E4M3[0x38], 1.0); // e = 7, m = 0
        assert_eq!(E4M3[0x7e], 448.0); // largest finite
        assert_eq!(E4M3[0xfe], -448.0);
        assert_eq!(E4M3[0x01], 2f32.powi(-9)); // smallest subnormal
        assert_eq!(E4M3[0x08], 2f32.powi(-6)); // smallest normal
        assert!(E4M3[0x7f].is_nan() && E4M3[0xff].is_nan());
        assert_eq!(E4M3[0x3c], 1.5);
    }

    #[test]
    fn round_trip_and_values() {
        // 2 rows x 32 cols: codes 0..15 repeated; scales 1.0 and 2.0 (row 0), 0.5 and 448 (row 1); padded scale table
        let (rows, cols) = (2, 32);
        let codes: Vec<u8> = (0..rows * cols / 2).map(|i| ((2 * i) % 16 | ((2 * i + 1) % 16) << 4) as u8).collect();
        let scales = vec![0x38, 0x40, 0xaa, 0xaa, 0xaa, 0x30, 0x7e, 0xbb, 0xbb, 0xbb]; // 2 x 5: 2 scales + 3 padding bytes per row
        let b = blob(0, 0, rows, cols, &codes, &scales, 2, 5, &2.0f32.to_le_bytes()).unwrap();
        let m = Nvf4::parse(&b).unwrap();
        assert_eq!((m.rows, m.cols, m.nb, m.g), (2, 32, 2, 2.0));
        let w = m.dequant();
        // row 0 block 0: scale 1.0, g 2: value = fp4 * 2
        for j in 0..16 {
            assert_eq!(w[j], FP4[j] * 2.0);
        }
        // row 0 block 1: scale E4M3[0x40] = 2.0
        for j in 16..32 {
            assert_eq!(w[j], FP4[j - 16] * 2.0 * 2.0);
        }
        // row 1 block 0: scale E4M3[0x30] = 0.5 (row 1 starts at byte 5 of the padded table)
        assert_eq!(m.row_scales(1), &[0x30, 0x7e]);
        assert_eq!(w[32 + 3], FP4[3] * 0.5 * 2.0);
        assert_eq!(w[32 + 16 + 7], 6.0 * 448.0 * 2.0);
        // compressed-tensors divides by g
        let c = blob(1, 0, rows, cols, &codes, &scales, 2, 5, &4.0f32.to_le_bytes()).unwrap();
        let mc = Nvf4::parse(&c).unwrap();
        assert_eq!(mc.dequant()[5], FP4[5] / 4.0);
        // bf16 per-tensor scale (as some ModelOpt exports have it)
        let h = blob(0, 1, rows, cols, &codes, &scales, 2, 5, &[0x80, 0x3f]).unwrap();
        assert_eq!(Nvf4::parse(&h).unwrap().g, 1.0);
        // one row from its parts = the same values
        let (co, cl, so, sl) = row_offsets(&b, 1);
        let mut out = vec![0f32; cols];
        dequant_parts(&b[..HDR], &b[co..co + cl], &b[so..so + sl], &mut out);
        assert_eq!(&out[..], &w[32..64]);
        let (pc, ps, pg) = m.parts();
        assert_eq!((pc, ps, pg.as_slice()), (&codes[..], &scales[..], &2.0f32.to_le_bytes()[..]));
    }
}
