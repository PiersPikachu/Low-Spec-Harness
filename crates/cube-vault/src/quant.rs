//! `QNT1`: grouped symmetric integer quantization of bf16 matrices, the lossy levels q8 / q6 / q5 / q4.
//!
//! Every row is cut into groups of 32 weights. A group gets one f16 scale `d` (rounded UP from `max|w| / qmax`, so no
//! weight is clipped) and each weight one `bits`-bit code `u = q + qmax`, `q = round(w / d)`, `qmax = 2^(bits-1) - 1`.
//! The value is `q * d` (exact in f32: |q| <= 127 needs 7 bits, d 11). Guaranteed bound, checked for every weight when
//! a matrix is encoded: `|w - q * d| <= d / 2`.
//!
//! Size: `bits + 16 / 32` bits per weight (q8 8.5, q6 6.5, q5 5.5, q4 4.5); lossless huff4 is ~10.6.
//!
//! Blob: `"QNT1", u8 bits, u8 log2(group), u16 0, u32 rows, u32 cols`, `f16 scale[rows][ngroups]`, zero pad to 16,
//! codes `[rows][ngroups][4 * bits bytes]`: each group's 32 codes packed least-significant bit first (code j occupies
//! bits j*bits .. j*bits+bits-1 of the group). Columns past `cols` in the last group are code `qmax` (value 0).

use anyhow::{bail, ensure, Result};

pub const MAGIC: &[u8; 4] = b"QNT1";
pub const GROUP: usize = 32;
const HDR: usize = 16;

/// Bits per code for a level name ("q8", "q6", "q5", "q4").
pub fn level_bits(level: &str) -> Result<u32> {
    Ok(match level {
        "q8" => 8,
        "q6" => 6,
        "q5" => 5,
        "q4" => 4,
        l => bail!("unknown level {l} (q8, q6, q5, q4)"),
    })
}

pub fn is_quant(blob: &[u8]) -> bool {
    blob.len() >= 4 && &blob[0..4] == MAGIC
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 31) as u32;
    let m = (h & 1023) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: m * 2^-24
            let v = m as f32 * 2f32.powi(-24);
            return if s != 0 { -v } else { v };
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// The smallest f16 >= x (x >= 0, finite, <= 65504).
pub fn f16_round_up(x: f64) -> Result<u16> {
    ensure!(x >= 0.0 && x <= 65504.0, "scale {x} outside the f16 range");
    // all positive f16 bit patterns are ordered like their values: binary search
    let (mut lo, mut hi) = (0u16, 0x7BFFu16);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (f16_to_f32(mid) as f64) < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

fn bf16(w: u16) -> f64 {
    f32::from_bits((w as u32) << 16) as f64
}

/// Error of one encoded matrix against its source.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuantStats {
    /// largest |w - value| over the matrix
    pub max_abs_err: f64,
    /// largest |w - value| / (d / 2) over the matrix: <= 1 is the guarantee
    pub max_err_over_bound: f64,
    /// ||W - W_q|| / ||W|| (Frobenius)
    pub rel_rmse: f64,
}

/// Encode a row-major bf16 matrix. Checks the bound for every weight before returning.
pub fn encode(w: &[u16], rows: usize, cols: usize, bits: u32) -> Result<(Vec<u8>, QuantStats)> {
    ensure!(w.len() == rows * cols, "matrix size {} != {rows} x {cols}", w.len());
    ensure!((2..=8).contains(&bits), "bits {bits} not in 2..=8");
    let qmax = (1i64 << (bits - 1)) - 1;
    let ng = cols.div_ceil(GROUP);
    let gb = 4 * bits as usize; // bytes per group of 32 codes
    let p_codes = (HDR + 2 * rows * ng + 15) & !15;
    let mut blob = vec![0u8; p_codes + rows * ng * gb];
    blob[0..4].copy_from_slice(MAGIC);
    blob[4] = bits as u8;
    blob[5] = GROUP.trailing_zeros() as u8;
    blob[8..12].copy_from_slice(&(rows as u32).to_le_bytes());
    blob[12..16].copy_from_slice(&(cols as u32).to_le_bytes());
    let (mut num, mut den) = (0f64, 0f64);
    let mut st = QuantStats::default();
    for r in 0..rows {
        for g in 0..ng {
            let c0 = g * GROUP;
            let c1 = (c0 + GROUP).min(cols);
            let row = &w[r * cols..(r + 1) * cols];
            let mut amax = 0f64;
            for &x in &row[c0..c1] {
                let v = bf16(x);
                ensure!(v.is_finite(), "non-finite weight at row {r}");
                amax = amax.max(v.abs());
            }
            let dh = f16_round_up(amax / qmax as f64)?;
            let d = f16_to_f32(dh) as f64;
            let si = HDR + 2 * (r * ng + g);
            blob[si..si + 2].copy_from_slice(&dh.to_le_bytes());
            let gbase = p_codes + (r * ng + g) * gb;
            let (mut acc, mut nb, mut p) = (0u64, 0u32, gbase);
            for j in 0..GROUP {
                let q = if c0 + j < c1 && d > 0.0 {
                    let v = bf16(row[c0 + j]);
                    let q = (v / d).round() as i64;
                    ensure!(q.abs() <= qmax, "code {q} out of range (row {r})");
                    let val = (q as f32 * d as f32) as f64; // the value the engine computes with (exact in f32)
                    let err = (v - val).abs();
                    ensure!(err <= d / 2.0, "bound violated at row {r} col {}: |{v} - {val}| > {}", c0 + j, d / 2.0);
                    st.max_abs_err = st.max_abs_err.max(err);
                    st.max_err_over_bound = st.max_err_over_bound.max(err / (d / 2.0));
                    num += err * err;
                    den += v * v;
                    q
                } else {
                    0
                };
                acc |= ((q + qmax) as u64) << nb;
                nb += bits;
                while nb >= 8 {
                    blob[p] = acc as u8;
                    p += 1;
                    acc >>= 8;
                    nb -= 8;
                }
            }
            debug_assert_eq!(p, gbase + gb);
        }
    }
    st.rel_rmse = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
    Ok((blob, st))
}

/// A parsed `QNT1` blob (borrowed).
pub struct Quant<'a> {
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub ng: usize,
    scales: &'a [u8],
    codes: &'a [u8],
}

impl<'a> Quant<'a> {
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        ensure!(blob.len() >= HDR && is_quant(blob), "not a QNT1 blob");
        let bits = blob[4] as u32;
        ensure!((2..=8).contains(&bits) && 1usize << blob[5] == GROUP, "QNT1: unsupported bits {bits} / group 2^{}", blob[5]);
        let rows = u32::from_le_bytes(blob[8..12].try_into()?) as usize;
        let cols = u32::from_le_bytes(blob[12..16].try_into()?) as usize;
        let ng = cols.div_ceil(GROUP);
        let p_codes = (HDR + 2 * rows * ng + 15) & !15;
        let n = rows * ng * 4 * bits as usize;
        ensure!(blob.len() >= p_codes + n, "QNT1 blob truncated");
        Ok(Quant { rows, cols, bits, ng, scales: &blob[HDR..HDR + 2 * rows * ng], codes: &blob[p_codes..p_codes + n] })
    }

    pub fn scale(&self, r: usize, g: usize) -> f32 {
        let i = 2 * (r * self.ng + g);
        f16_to_f32(u16::from_le_bytes([self.scales[i], self.scales[i + 1]]))
    }

    /// Dequantize row `r` into `out` (len >= ngroups * 32; columns past `cols` get 0).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let gb = 4 * self.bits as usize;
        decode_row_parts(self.bits, &self.scales[2 * r * self.ng..2 * (r + 1) * self.ng], &self.codes[r * self.ng * gb..(r + 1) * self.ng * gb], out);
    }

    /// The scale bytes and code bytes of row `r` (for `decode_row_parts`).
    pub fn row_parts(&self, r: usize) -> (&'a [u8], &'a [u8]) {
        let gb = 4 * self.bits as usize;
        (&self.scales[2 * r * self.ng..2 * (r + 1) * self.ng], &self.codes[r * self.ng * gb..(r + 1) * self.ng * gb])
    }
}

/// Byte offsets of row `r`'s scales and codes inside a QNT1 blob with this header (rows, cols, bits): lets a caller read
/// one row from disk (the embedding lookup).
pub fn row_offsets(rows: usize, cols: usize, bits: u32, r: usize) -> (usize, usize, usize, usize) {
    let ng = cols.div_ceil(GROUP);
    let gb = 4 * bits as usize;
    let p_codes = (HDR + 2 * rows * ng + 15) & !15;
    (HDR + 2 * r * ng, 2 * ng, p_codes + r * ng * gb, ng * gb)
}

/// Codes of one group of 32 (`4 * bits` bytes, LSB first) -> signed values `u - qmax`.
#[inline]
pub fn group_codes(bits: u32, c: &[u8], q: &mut [i32; GROUP]) {
    let qmax = (1i32 << (bits - 1)) - 1;
    match bits {
        8 => {
            for j in 0..32 {
                q[j] = c[j] as i32 - qmax;
            }
        }
        4 => {
            for k in 0..16 {
                q[2 * k] = (c[k] & 15) as i32 - qmax;
                q[2 * k + 1] = (c[k] >> 4) as i32 - qmax;
            }
        }
        6 => {
            // 4 codes per 3 bytes
            for k in 0..8 {
                let v = c[3 * k] as u32 | (c[3 * k + 1] as u32) << 8 | (c[3 * k + 2] as u32) << 16;
                for i in 0..4 {
                    q[4 * k + i] = ((v >> (6 * i)) & 63) as i32 - qmax;
                }
            }
        }
        5 => {
            // 8 codes per 5 bytes
            for k in 0..4 {
                let b = &c[5 * k..5 * k + 5];
                let v = b[0] as u64 | (b[1] as u64) << 8 | (b[2] as u64) << 16 | (b[3] as u64) << 24 | (b[4] as u64) << 32;
                for i in 0..8 {
                    q[8 * k + i] = ((v >> (5 * i)) & 31) as i32 - qmax;
                }
            }
        }
        _ => {
            let mask = (1u64 << bits) - 1;
            let (mut acc, mut nb, mut p) = (0u64, 0u32, 0usize);
            for j in 0..GROUP {
                while nb < bits {
                    acc |= (c[p] as u64) << nb;
                    p += 1;
                    nb += 8;
                }
                q[j] = (acc & mask) as i32 - qmax;
                acc >>= bits;
                nb -= bits;
            }
        }
    }
}

/// One row from its scale bytes (2 per group) and code bytes (4*bits per group) -> `out[0 .. ngroups*32]`.
pub fn decode_row_parts(bits: u32, scales: &[u8], codes: &[u8], out: &mut [f32]) {
    let gb = 4 * bits as usize;
    let ng = scales.len() / 2;
    let mut q = [0i32; GROUP];
    for g in 0..ng {
        let d = f16_to_f32(u16::from_le_bytes([scales[2 * g], scales[2 * g + 1]]));
        group_codes(bits, &codes[g * gb..(g + 1) * gb], &mut q);
        let o = &mut out[g * GROUP..(g + 1) * GROUP];
        for j in 0..GROUP {
            o[j] = q[j] as f32 * d;
        }
    }
}

impl<'a> Quant<'a> {

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        let mut w = vec![0f32; self.ng * GROUP];
        for r in 0..self.rows {
            self.row(r, &mut w);
            out[r * self.cols..(r + 1) * self.cols].copy_from_slice(&w[..self.cols]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s >> 12;
        *s ^= *s << 25;
        *s ^= *s >> 27;
        s.wrapping_mul(2685821657736338717)
    }

    #[test]
    fn f16_round_up_is_smallest_upper_bound() {
        for &x in &[0.0, 1e-9, 5.96e-8, 6.1e-5, 0.000123, 0.5, 1.0, 1.0001, 3.14159, 65504.0] {
            let h = f16_round_up(x).unwrap();
            assert!(f16_to_f32(h) as f64 >= x);
            if h > 0 {
                assert!((f16_to_f32(h - 1) as f64) < x, "{x}");
            }
        }
    }

    #[test]
    fn group_decoders_match_the_bit_reader() {
        let mut s = 3u64;
        for bits in 2..=8u32 {
            for _ in 0..200 {
                let c: Vec<u8> = (0..4 * bits as usize).map(|_| rng(&mut s) as u8).collect();
                let mut q = [0i32; GROUP];
                group_codes(bits, &c, &mut q);
                let (mut acc, mut nb, mut p) = (0u64, 0u32, 0usize);
                for j in 0..GROUP {
                    while nb < bits {
                        acc |= (c[p] as u64) << nb;
                        p += 1;
                        nb += 8;
                    }
                    assert_eq!(q[j], (acc & ((1 << bits) - 1)) as i32 - ((1 << (bits - 1)) - 1), "bits {bits} code {j}");
                    acc >>= bits;
                    nb -= bits;
                }
            }
        }
    }

    #[test]
    fn roundtrip_and_bound() {
        let mut s = 7u64;
        for &(r, c) in &[(1, 1), (3, 31), (5, 32), (7, 33), (4, 100), (16, 256)] {
            let w: Vec<u16> = (0..r * c)
                .map(|i| {
                    let x = rng(&mut s);
                    let f = ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * if i % 97 == 0 { 3.0 } else { 0.05 };
                    (f.to_bits() >> 16) as u16
                })
                .collect();
            for bits in [8, 6, 5, 4] {
                let (b, st) = encode(&w, r, c, bits).unwrap();
                assert!(st.max_err_over_bound <= 1.0);
                let q = Quant::parse(&b).unwrap();
                let dec = q.decode();
                for i in 0..r * c {
                    let (row, col) = (i / c, i % c);
                    let d = q.scale(row, col / GROUP) as f64;
                    assert!((bf16(w[i]) - dec[i] as f64).abs() <= d / 2.0, "{r}x{c} q{bits} at {i}");
                }
            }
        }
    }
}
