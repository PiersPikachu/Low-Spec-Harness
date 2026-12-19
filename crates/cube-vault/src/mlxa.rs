//! `MLXA`: an MLX affine-quantized matrix kept exactly as released (`mlx.core.quantize`, mode "affine").
//!
//! A row is cut into groups of `gs` weights (64 in the MLX releases). Each group has a bf16 `scale` and a bf16 `bias`;
//! each weight a `bits`-bit code `q` (2, 4 or 8). The value is `scale * q + bias`, computed in f32.
//!
//! MLX packs the codes of a row least-significant-bit first: 2/4/8-bit codes into u32 words (code j at bit `bits*j mod 32`
//! of word `bits*j / 32`), 3/5/6-bit codes into 3- or 5-byte packs of 8 (or 4) codes. Read as bytes, every one of these
//! is the same LSB-first bit stream (checked on unsloth's 5-bit expert down_proj against the bf16 release), so the
//! words are kept as their bytes and any width 2..8 decodes the same way.
//!
//! Blob (little endian): `"MLXA", u8 bits, u8 log2(gs), u16 0, u32 rows, u32 cols` (16 bytes), then
//! `codes [rows][cols*bits/8]`, `scales [rows][cols/gs] bf16`, `biases [rows][cols/gs] bf16`.
//! Every byte comes from the checkpoint unchanged (`verify-source` compares them), so a vault is exact to the release.

use anyhow::{bail, ensure, Result};

pub const MAGIC: &[u8; 4] = b"MLXA";
pub const HDR: usize = 16;

pub fn is_mlxa(blob: &[u8]) -> bool {
    blob.len() >= 4 && &blob[0..4] == MAGIC
}

#[inline]
pub fn bf16(b: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16)
}

/// Codes of one group (`out.len()` of them, starting byte-aligned) as f32, from an LSB-first bit stream.
#[inline]
pub fn unpack_group(bits: u32, c: &[u8], out: &mut [f32]) {
    match bits {
        4 => {
            for k in 0..out.len() / 2 {
                out[2 * k] = (c[k] & 15) as f32;
                out[2 * k + 1] = (c[k] >> 4) as f32;
            }
        }
        8 => {
            for k in 0..out.len() {
                out[k] = c[k] as f32;
            }
        }
        _ => {
            let mask = (1u32 << bits) - 1;
            for (j, o) in out.iter_mut().enumerate() {
                let b = j * bits as usize;
                let (i, sh) = (b >> 3, b & 7);
                let v = c[i] as u32 | (*c.get(i + 1).unwrap_or(&0) as u32) << 8;
                *o = ((v >> sh) & mask) as f32;
            }
        }
    }
}

/// Bytes of one row's codes.
pub fn code_bytes(cols: usize, bits: u32) -> usize {
    cols * bits as usize / 8
}

/// Byte offsets inside the blob of row r: (codes, scales, biases) and their lengths (codes, scales = biases).
pub fn row_offsets(rows: usize, cols: usize, bits: u32, gs: usize, r: usize) -> (usize, usize, usize, usize, usize) {
    let cb = code_bytes(cols, bits);
    let ng = cols / gs;
    let s0 = HDR + rows * cb;
    let b0 = s0 + rows * ng * 2;
    (HDR + r * cb, cb, s0 + r * ng * 2, b0 + r * ng * 2, ng * 2)
}

/// Build a blob from the release's bytes: `codes` = the u32 words of the rows as bytes, `scales` / `biases` = bf16 bytes.
pub fn blob(bits: u32, gs: usize, rows: usize, cols: usize, codes: &[u8], scales: &[u8], biases: &[u8]) -> Result<Vec<u8>> {
    ensure!((2..=8).contains(&bits), "MLX affine {bits}-bit codes are not supported (2..8)");
    ensure!(gs.is_power_of_two() && gs >= 8 && cols % gs == 0, "group size {gs} for {cols} columns");
    let ng = cols / gs;
    ensure!(codes.len() == rows * code_bytes(cols, bits), "codes: {} bytes, expected {}", codes.len(), rows * code_bytes(cols, bits));
    ensure!(scales.len() == rows * ng * 2 && biases.len() == rows * ng * 2, "scales/biases: {} / {} bytes, expected {}", scales.len(), biases.len(), rows * ng * 2);
    let mut b = Vec::with_capacity(HDR + codes.len() + 2 * scales.len());
    b.extend_from_slice(MAGIC);
    b.push(bits as u8);
    b.push(gs.trailing_zeros() as u8);
    b.extend_from_slice(&0u16.to_le_bytes());
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    b.extend_from_slice(&(cols as u32).to_le_bytes());
    b.extend_from_slice(codes);
    b.extend_from_slice(scales);
    b.extend_from_slice(biases);
    Ok(b)
}

/// One row: `w[j] = scale[g] * q[j] + bias[g]` (f32), from the row's code / scale / bias bytes.
pub fn dequant_parts(bits: u32, gs: usize, codes: &[u8], scales: &[u8], biases: &[u8], w: &mut [f32]) {
    let ng = scales.len() / 2;
    let gb = gs * bits as usize / 8;
    for g in 0..ng {
        let (s, z) = (bf16(scales, g), bf16(biases, g));
        let o = &mut w[g * gs..(g + 1) * gs];
        unpack_group(bits, &codes[g * gb..(g + 1) * gb], o);
        for v in o.iter_mut() {
            *v = s.mul_add(*v, z);
        }
    }
}

pub struct MlxA<'a> {
    pub bits: u32,
    pub gs: usize,
    pub rows: usize,
    pub cols: usize,
    pub ng: usize,
    pub cb: usize,
    codes: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
}

impl<'a> MlxA<'a> {
    pub fn parse(b: &'a [u8]) -> Result<MlxA<'a>> {
        ensure!(is_mlxa(b) && b.len() >= HDR, "not an MLXA blob");
        let bits = b[4] as u32;
        if !(2..=8).contains(&bits) {
            bail!("MLXA: {bits}-bit codes");
        }
        let gs = 1usize << b[5];
        let rows = u32::from_le_bytes(b[8..12].try_into()?) as usize;
        let cols = u32::from_le_bytes(b[12..16].try_into()?) as usize;
        ensure!(cols % gs == 0, "MLXA: {cols} columns, group {gs}");
        let (ng, cb) = (cols / gs, code_bytes(cols, bits));
        let need = HDR + rows * cb + 4 * rows * ng;
        ensure!(b.len() >= need, "MLXA blob of {} bytes, needs {need}", b.len());
        let s0 = HDR + rows * cb;
        let b0 = s0 + 2 * rows * ng;
        Ok(MlxA { bits, gs, rows, cols, ng, cb, codes: &b[HDR..s0], scales: &b[s0..b0], biases: &b[b0..b0 + 2 * rows * ng] })
    }
    pub fn row_codes(&self, r: usize) -> &'a [u8] {
        &self.codes[r * self.cb..(r + 1) * self.cb]
    }
    pub fn row_scales(&self, r: usize) -> &'a [u8] {
        &self.scales[2 * r * self.ng..2 * (r + 1) * self.ng]
    }
    pub fn row_biases(&self, r: usize) -> &'a [u8] {
        &self.biases[2 * r * self.ng..2 * (r + 1) * self.ng]
    }
    /// Row r dequantized into `w` (cols values).
    pub fn row(&self, r: usize, w: &mut [f32]) {
        dequant_parts(self.bits, self.gs, self.row_codes(r), self.row_scales(r), self.row_biases(r), w);
    }
    pub fn decode(&self) -> Vec<f32> {
        let mut w = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.row(r, &mut w[r * self.cols..(r + 1) * self.cols]);
        }
        w
    }
    /// The three byte arrays (codes, scales, biases), for exact comparison with a checkpoint.
    pub fn parts(&self) -> (&'a [u8], &'a [u8], &'a [u8]) {
        (self.codes, self.scales, self.biases)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_4_8_2() {
        for bits in [2u32, 3, 4, 5, 6, 8] {
            let (rows, cols, gs) = (3usize, 128usize, 64usize);
            let cb = code_bytes(cols, bits);
            let codes: Vec<u8> = (0..rows * cb).map(|i| (i * 37 + 11) as u8).collect();
            let sc: Vec<u8> = (0..rows * 2).flat_map(|i| (0x3C00u16 + i as u16).to_le_bytes()).collect();
            let bi: Vec<u8> = (0..rows * 2).flat_map(|i| (0xBC00u16 + i as u16).to_le_bytes()).collect();
            let b = blob(bits, gs, rows, cols, &codes, &sc, &bi).unwrap();
            let m = MlxA::parse(&b).unwrap();
            let (c, s, z) = m.parts();
            assert!(c == &codes[..] && s == &sc[..] && z == &bi[..]);
            let mut w = vec![0f32; cols];
            m.row(1, &mut w);
            // code 5 of row 1 by hand: bits 5*bits.. of the row's LSB-first stream
            let bit = 5 * bits as usize;
            let v = codes[cb + bit / 8] as u32 | (codes[cb + bit / 8 + 1] as u32) << 8;
            let q = ((v >> (bit % 8)) & ((1 << bits) - 1)) as f32;
            let (s1, z1) = (bf16(&sc, 2), bf16(&bi, 2));
            assert_eq!(w[5], s1.mul_add(q, z1));
            let (co, cl, so, bo, sl) = row_offsets(rows, cols, bits, gs, 2);
            assert_eq!(&b[co..co + cl], m.row_codes(2));
            assert_eq!(&b[so..so + sl], m.row_scales(2));
            assert_eq!(&b[bo..bo + sl], m.row_biases(2));
        }
    }
}
