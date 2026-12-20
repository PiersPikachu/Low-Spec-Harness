//! Numeric kernels. Every reduction uses the same operation order as `nvme_engine_u.c` built with `-march=native
//! -ffp-contract=off` (its AVX2 paths), so results are bit-identical to the C engine wherever both use the same libm:
//!
//! * bf16 matrix x vector: 8 lane accumulators, multiply then add (no FMA), tail into lane 0,
//!   `((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))`
//! * MXFP4 matrix x vector: per 32-block `d = w0*x0; d = fma(w1,x1,d); ...` over 8 lanes, `acc = fma(scale, d, acc)`,
//!   horizontal sum `((l0+l4)+(l1+l5))+((l2+l6)+(l3+l7))`
//! * RMSNorm sums squares in f64

use cube_vault::huff4::{Huff4, LMAX};
use cube_vault::mxf::Mxf;
use cube_vault::quant::Quant;
use cube_vault::mlxa::MlxA;
use cube_vault::fp8::F8;
use cube_vault::nvf4::Nvf4;
use cube_vault::rans4::Rans4;
use cube_vault::Codec;
use rayon::prelude::*;

/// `out[t] = dot8(w, x[t*cols..])` for n tokens; bit-identical to n dot8 calls (blocked over tokens with AVX2).
#[inline]
pub fn dot8_n(w: &[f32], x: &[f32], cols: usize, n: usize, out: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    return crate::simd::dot8_n(w, x, cols, n, out);
    #[allow(unreachable_code)]
    for t in 0..n {
        out[t] = dot8_scalar(w, &x[t * cols..t * cols + w.len()]);
    }
}

/// 8-lane dot product in the C engine's order.
#[inline]
pub fn dot8(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    return crate::simd::dot8(w, x);
    #[allow(unreachable_code)]
    dot8_scalar(w, x)
}

pub fn dot8_scalar(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len();
    let x = &x[..n];
    let mut a = [0f32; 8];
    let (wc, xc) = (w.chunks_exact(8), x.chunks_exact(8));
    let (wr, xr) = (wc.remainder(), xc.remainder());
    for (wv, xv) in wc.zip(xc) {
        for l in 0..8 {
            a[l] += wv[l] * xv[l];
        }
    }
    for j in 0..wr.len() {
        a[0] += wr[j] * xr[j];
    }
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

#[inline]
#[allow(dead_code)]
fn bf16_to_f32_parts(e: u8, sm: u8) -> f32 {
    f32::from_bits((((sm as u32) & 0x80) << 24) | ((e as u32) << 23) | (((sm as u32) & 0x7F) << 16))
}

/// Multi-symbol table: 12-bit window -> up to 3 exponent symbols. entry = syms(24) | bits_used(4)<<24 | count(2)<<28
pub fn build_lut3(lut: &[u16]) -> Vec<u32> {
    let mask = (1u32 << LMAX) - 1;
    (0..1u32 << LMAX)
        .map(|v| {
            let (mut bits, mut used, mut cnt, mut syms) = (v, 0u32, 0u32, 0u32);
            while cnt < 3 {
                let e = lut[(bits & mask) as usize] as u32;
                let l = e >> 8;
                if l == 0 || used + l > LMAX {
                    break;
                }
                syms |= (e & 255) << (8 * cnt);
                cnt += 1;
                used += l;
                bits >>= l;
            }
            if cnt == 0 {
                syms = 0;
                used = 1;
                cnt = 1;
            }
            syms | (used << 24) | (cnt << 28)
        })
        .collect()
}

#[inline(always)]
fn rd32(b: &[u8], p: usize) -> u32 {
    match b.get(p..p + 4) {
        Some(s) => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        None => {
            let mut t = [0u8; 4];
            for i in 0..4 {
                t[i] = b.get(p + i).copied().unwrap_or(0);
            }
            u32::from_le_bytes(t)
        }
    }
}

/// Decode the 4 interleaved exponent streams of one huffman4 row into `eb` (4 arrays of `cap` bytes; stream k holds
/// columns j % 4 == k), two multi-symbol lookups per stream per refill — the C engine's `dec4`.
#[inline]
fn dec4(l3: &[u32], es: &[u8], o4: [u32; 4], cols: usize, eb: &mut [u8], cap: usize) {
    assert!(l3.len() == 1 << LMAX && eb.len() >= 4 * cap && cap >= (cols >> 2) + 8);
    // every stream pointer advances at most 4 bytes per 2 symbols: with this margin no read leaves `es`
    let lim = cols / 2 + 16;
    if o4.iter().any(|&o| o as usize + lim > es.len()) {
        return dec4_checked(l3, es, o4, cols, eb, cap);
    }
    let mask = (1u64 << LMAX) - 1;
    let nn = [(cols + 3) >> 2, (cols + 2) >> 2, (cols + 1) >> 2, cols >> 2];
    unsafe {
        let pe = es.as_ptr();
        let po = eb.as_mut_ptr();
        let pl = l3.as_ptr();
        let mut p = [pe.add(o4[0] as usize), pe.add(o4[1] as usize), pe.add(o4[2] as usize), pe.add(o4[3] as usize)];
        let mut b = [0u64; 4];
        let mut c = [0u32; 4];
        let mut q = [0usize; 4];
        macro_rules! rf {
            ($k:expr) => {
                if c[$k] < 24 {
                    b[$k] |= ((p[$k] as *const u32).read_unaligned().to_le() as u64) << c[$k];
                    p[$k] = p[$k].add(4);
                    c[$k] += 32;
                }
            };
        }
        macro_rules! lk {
            ($k:expr) => {{
                let t = *pl.add((b[$k] & mask) as usize);
                (po.add($k * cap + q[$k]) as *mut u32).write_unaligned(t.to_le());
                let u = (t >> 24) & 15;
                b[$k] >>= u;
                c[$k] -= u;
                q[$k] += ((t >> 28) & 3) as usize;
            }};
        }
        while q[0] < nn[0] && q[1] < nn[1] && q[2] < nn[2] && q[3] < nn[3] {
            rf!(0);
            rf!(1);
            rf!(2);
            rf!(3);
            lk!(0);
            lk!(1);
            lk!(2);
            lk!(3);
            lk!(0);
            lk!(1);
            lk!(2);
            lk!(3);
        }
        // constant indices only: a variable index would keep b/c/p/q in memory for the whole loop
        while q[0] < nn[0] {
            rf!(0);
            lk!(0);
        }
        while q[1] < nn[1] {
            rf!(1);
            lk!(1);
        }
        while q[2] < nn[2] {
            rf!(2);
            lk!(2);
        }
        while q[3] < nn[3] {
            rf!(3);
            lk!(3);
        }
    }
}

/// bounds-checked `dec4` (malformed offsets cannot read outside the blob)
#[inline(never)]
fn dec4_checked(l3: &[u32], es: &[u8], o4: [u32; 4], cols: usize, eb: &mut [u8], cap: usize) {
    let mask = (1u64 << LMAX) - 1;
    let nn = [(cols + 3) >> 2, (cols + 2) >> 2, (cols + 1) >> 2, cols >> 2];
    let mut p = [o4[0] as usize, o4[1] as usize, o4[2] as usize, o4[3] as usize];
    let mut b = [0u64; 4];
    let mut c = [0u32; 4];
    let mut q = [0usize; 4];
    macro_rules! rf {
        ($k:expr) => {
            if c[$k] < 24 {
                b[$k] |= (rd32(es, p[$k]) as u64) << c[$k];
                p[$k] += 4;
                c[$k] += 32;
            }
        };
    }
    macro_rules! lk {
        ($k:expr) => {{
            let t = l3[(b[$k] & mask) as usize];
            let o = $k * cap + q[$k];
            eb[o..o + 4].copy_from_slice(&t.to_le_bytes());
            let u = (t >> 24) & 15;
            b[$k] >>= u;
            c[$k] -= u;
            q[$k] += ((t >> 28) & 3) as usize;
        }};
    }
    while q[0] < nn[0] && q[1] < nn[1] && q[2] < nn[2] && q[3] < nn[3] {
        rf!(0);
        rf!(1);
        rf!(2);
        rf!(3);
        lk!(0);
        lk!(1);
        lk!(2);
        lk!(3);
        lk!(0);
        lk!(1);
        lk!(2);
        lk!(3);
    }
    for k in 0..4 {
        while q[k] < nn[k] {
            rf!(k);
            lk!(k);
        }
    }
}

/// bf16 weights of one huffman4 row from the 4 exponent arrays and the sign+mantissa bytes
#[inline]
#[allow(dead_code)]
fn assemble_huff(eb: &[u8], cap: usize, sm: &[u8], w: &mut [f32]) {
    let cols = w.len();
    let (e0, rest) = eb.split_at(cap);
    let (e1, rest) = rest.split_at(cap);
    let (e2, e3) = rest.split_at(cap);
    let full = cols / 4;
    for i in 0..full {
        let j = 4 * i;
        w[j] = bf16_to_f32_parts(e0[i], sm[j]);
        w[j + 1] = bf16_to_f32_parts(e1[i], sm[j + 1]);
        w[j + 2] = bf16_to_f32_parts(e2[i], sm[j + 2]);
        w[j + 3] = bf16_to_f32_parts(e3[i], sm[j + 3]);
    }
    for j in 4 * full..cols {
        let e = [e0, e1, e2, e3][j & 3][j >> 2];
        w[j] = bf16_to_f32_parts(e, sm[j]);
    }
}

/// rANS table: slot -> sym | (freq-1)<<8 | (slot-cum)<<20 (M = 2^12)
pub fn rans_tab(freq: &[u32; 256]) -> Vec<u32> {
    let mut t = vec![0u32; 4096];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freq[s];
        for k in 0..f {
            t[(cum + k) as usize] = s as u32 | ((f.wrapping_sub(1) & 4095) << 8) | (k << 20);
        }
        cum += f;
    }
    t
}

/// Decode `nr` rows of one rans4 row block, the 4 chains interleaved (the C engine's `rans_rows`).
#[inline]
fn rans_rows(tab: &[u32], cs: &[u8], o4: [usize; 4], cols: usize, nr: usize, e: &mut [u8]) {
    // each step renormalises by at most 2 bytes: with this margin no read leaves `cs`
    let lim = 4 + nr * cols.div_ceil(4) * 2 + 8;
    if tab.len() == 4096 && e.len() >= nr * cols && o4.iter().all(|&o| o + lim <= cs.len()) {
        rans_rows_g::<false>(tab, cs, o4, cols, nr, e)
    } else {
        rans_rows_g::<true>(tab, cs, o4, cols, nr, e)
    }
}

#[inline(always)]
fn rans_rows_g<const CHECKED: bool>(tab: &[u32], cs: &[u8], o4: [usize; 4], cols: usize, nr: usize, e: &mut [u8]) {
    let mut x = [rd32(cs, o4[0]), rd32(cs, o4[1]), rd32(cs, o4[2]), rd32(cs, o4[3])];
    let mut p = [o4[0] + 4, o4[1] + 4, o4[2] + 4, o4[3] + 4];
    macro_rules! step {
        ($k:expr, $dst:expr) => {{
            let t = if CHECKED { tab[(x[$k] & 4095) as usize] } else { unsafe { *tab.get_unchecked((x[$k] & 4095) as usize) } };
            $dst = t as u8;
            x[$k] = (((t >> 8) & 4095) + 1).wrapping_mul(x[$k] >> 12).wrapping_add(t >> 20);
            while x[$k] < (1 << 23) {
                let byte = if CHECKED { cs.get(p[$k]).copied().unwrap_or(0) } else { unsafe { *cs.get_unchecked(p[$k]) } };
                x[$k] = (x[$k] << 8) | byte as u32;
                p[$k] += 1;
                if CHECKED && p[$k] > cs.len() + 8 {
                    break;
                }
            }
        }};
    }
    for r in 0..nr {
        let er = &mut e[r * cols..(r + 1) * cols];
        let mut j = 0;
        while j + 4 <= cols {
            step!(0, er[j]);
            step!(1, er[j + 1]);
            step!(2, er[j + 2]);
            step!(3, er[j + 3]);
            j += 4;
        }
        // tail (cols % 4 columns): constant chain indices keep the states in registers
        let tail = cols - j;
        if tail > 0 {
            step!(0, er[j]);
        }
        if tail > 1 {
            step!(1, er[j + 1]);
        }
        if tail > 2 {
            step!(2, er[j + 2]);
        }
    }
}

/// A weight matrix as stored in a vault.
pub enum Mat<'a> {
    Huff(Huff4<'a>),
    Rans(Rans4<'a>),
    Mxf(Mxf<'a>),
    /// size level (QNT1, lossy): grouped integer codes + f16 scales
    Quant(Quant<'a>),
    /// MLX affine codes + bf16 scales / biases, exactly as released (MLXA)
    Mlx(MlxA<'a>),
    /// NVFP4 codes + FP8 block scales + the per-tensor scale, exactly as released (NVF4)
    Nvf(Nvf4<'a>),
    /// FP8 E4M3 codes + no / one / per-row scale, exactly as released (F8E4)
    F8(F8<'a>),
}

/// A sub-blob as a matrix: QNT1 / MXF4 / MXF2 are told by their magic, anything else is the vault's weight codec.
pub fn mat_of(codec: Codec, b: &[u8]) -> anyhow::Result<Mat<'_>> {
    Ok(match b.get(0..4) {
        Some(m) if m == cube_vault::quant::MAGIC => Mat::Quant(Quant::parse(b)?),
        Some(m) if m == cube_vault::mlxa::MAGIC => Mat::Mlx(MlxA::parse(b)?),
        Some(m) if m == cube_vault::nvf4::MAGIC => Mat::Nvf(Nvf4::parse(b)?),
        Some(m) if m == cube_vault::fp8::MAGIC => Mat::F8(F8::parse(b)?),
        Some(b"MXF4") | Some(b"MXF2") => Mat::Mxf(Mxf::parse(b)?),
        _ => match codec {
            Codec::Huff4 => Mat::Huff(Huff4::parse(b)?),
            Codec::Rans4 => Mat::Rans(Rans4::parse(b)?),
        },
    })
}

/// Rows computed into `tmp` (row-major, `rows x n`), then scattered into `y` (`n x rows`).
fn scatter(tmp: &[f32], y: &mut [f32], rows: usize, n: usize) {
    for r in 0..rows {
        for t in 0..n {
            y[t * rows + r] = tmp[r * n + t];
        }
    }
}

impl<'a> Mat<'a> {
    pub fn rows(&self) -> usize {
        match self {
            Mat::Huff(h) => h.rows,
            Mat::Rans(r) => r.rows,
            Mat::Mxf(m) => m.rows,
            Mat::Quant(q) => q.rows,
            Mat::Mlx(m) => m.rows,
            Mat::Nvf(m) => m.rows,
            Mat::F8(m) => m.rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Mat::Huff(h) => h.cols,
            Mat::Rans(r) => r.cols,
            Mat::Mxf(m) => m.cols,
            Mat::Quant(q) => q.cols,
            Mat::Mlx(m) => m.cols,
            Mat::Nvf(m) => m.cols,
            Mat::F8(m) => m.cols,
        }
    }

    /// `Y[t][r] = sum_j W[r][j] * X[t][j]` for `n` vectors (`X` is `n x cols`, `Y` is `n x rows`).
    /// The whole matrix as f32 rows (bf16 huffman4 / rans4 only: exact)
    pub fn dense_f32(&self) -> Option<Vec<f32>> {
        let (rows, cols) = (self.rows(), self.cols());
        let mut out = vec![0f32; rows * cols];
        match self {
            Mat::Huff(h) => {
                let l3 = build_lut3(h.lut());
                let es = h.es();
                let cap = (cols >> 2) + 16;
                out.par_chunks_mut(cols).enumerate().for_each_init(
                    || vec![0u8; 4 * cap],
                    |eb, (r, w)| {
                        dec4(&l3, es, h.row_offsets(r), cols, eb, cap);
                        assemble_huff(eb, cap, h.sm_row(r), w);
                    },
                );
            }
            Mat::Rans(rr) => {
                let tab = rans_tab(&rr.freq);
                let cs = rr.chains();
                let rb = rr.r;
                out.par_chunks_mut(rb * cols).enumerate().for_each_init(
                    || vec![0u8; rb * cols],
                    |e, (b, w)| {
                        let r0 = b * rb;
                        let nr = (rows - r0).min(rb);
                        rans_rows(&tab, cs, rr.block_offsets(b), cols, nr, e);
                        for i in 0..nr {
                            let sm = rr.sm_row(r0 + i);
                            for j in 0..cols {
                                w[i * cols + j] = bf16_to_f32_parts(e[i * cols + j], sm[j]);
                            }
                        }
                    },
                );
            }
            _ => return None,
        }
        Some(out)
    }

    pub fn mv(&self, x: &[f32], y: &mut [f32], n: usize) {
        let (rows, cols) = (self.rows(), self.cols());
        assert!(x.len() >= n * cols && y.len() >= n * rows);
        let mut tmp = if n == 1 { Vec::new() } else { vec![0f32; rows * n] };
        {
            let out: &mut [f32] = if n == 1 { &mut y[..rows] } else { &mut tmp };
            match self {
                Mat::Huff(h) => {
                    let l3 = build_lut3(h.lut());
                    let es = h.es();
                    let cap = (cols >> 2) + 16;
                    out.par_chunks_mut(n).enumerate().with_min_len(8).for_each_init(
                        || (vec![0u8; 4 * cap], vec![0f32; cols]),
                        |(eb, w), (r, o)| {
                            dec4(&l3, es, h.row_offsets(r), cols, eb, cap);
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                            {
                                if n == 1 {
                                    o[0] = crate::simd::dot_huff(eb, cap, h.sm_row(r), x);
                                    return;
                                }
                                crate::simd::assemble_huff(eb, cap, h.sm_row(r), w);
                            }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                            assemble_huff(eb, cap, h.sm_row(r), w);
                            dot8_n(w, x, cols, n, o);
                        },
                    );
                }
                Mat::Rans(rr) => {
                    assert!(rr.mbits == 12, "rans4: the engine needs M = 2^12");
                    let tab = rans_tab(&rr.freq);
                    let cs = rr.chains();
                    let rb = rr.r;
                    out.par_chunks_mut(rb * n).enumerate().for_each_init(
                        || (vec![0u8; rb * cols], vec![0f32; cols]),
                        |(e, w), (b, o)| {
                            let r0 = b * rb;
                            let nr = (rows - r0).min(rb);
                            rans_rows(&tab, cs, rr.block_offsets(b), cols, nr, e);
                            for i in 0..nr {
                                let sm = rr.sm_row(r0 + i);
                                let er = &e[i * cols..(i + 1) * cols];
                                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                                {
                                    if n == 1 {
                                        o[i] = crate::simd::dot_rows(er, sm, x);
                                        continue;
                                    }
                                    crate::simd::assemble_rows(er, sm, w);
                                }
                                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                                for j in 0..cols {
                                    w[j] = bf16_to_f32_parts(er[j], sm[j]);
                                }
                                dot8_n(w, x, cols, n, &mut o[i * n..(i + 1) * n]);
                            }
                        },
                    );
                }
                Mat::Mxf(m) => mxf_rows(m, x, out, n),
                Mat::Mlx(m) => mlx_rows(m, x, out, n),
                Mat::Nvf(m) => nvf_rows(m, x, out, n),
                Mat::F8(m) => {
                    // the row's FP8 values (exact in f32), the 8-lane dot product, times the row's scale
                    out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
                        || vec![0f32; cols],
                        |w, (r, o)| {
                            for (v, &c) in w.iter_mut().zip(m.row_codes(r)) {
                                *v = cube_vault::nvf4::E4M3[c as usize];
                            }
                            dot8_n(w, x, cols, n, o);
                            if m.mode != 0 {
                                let s = m.scale(r);
                                for v in o.iter_mut() {
                                    *v *= s;
                                }
                            }
                        },
                    );
                }
                Mat::Quant(q) => {
                    // dequantize the row (value = code * scale, exactly what the vault stores) and take the same
                    // 8-lane dot product as the bf16 paths
                    let w_len = q.ng * cube_vault::quant::GROUP;
                    out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
                        || vec![0f32; w_len],
                        |w, (r, o)| {
                            q.row(r, w);
                            dot8_n(&w[..cols], x, cols, n, o);
                        },
                    );
                }
            }
        }
        if n > 1 {
            scatter(&tmp, y, rows, n);
        }
    }
}

/// NVFP4 rows: per 16 weights `w = fp4 * s` (exact), `acc += w * x`; the row sum times (or over) the per-tensor scale.
/// AVX2 + FMA + SSSE3: the 16 codes of a block expand to bytes (`unpacklo` of low / high nibbles), `pshufb` maps them
/// to 2 x FP4 as int8, and two 8-lane FMAs per vector take the dot product (the scale carries the factor 0.5).
pub fn nvf_rows(m: &Nvf4, x: &[f32], out: &mut [f32], n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
                || vec![0f32; 8 * n],
                |acc, (r, o)| unsafe { nvf_row_avx2(m, r, x, n, acc, o) },
            );
            return;
        }
    }
    nvf_rows_scalar(m, x, out, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nvf_row_avx2(m: &Nvf4, r: usize, x: &[f32], n: usize, acc: &mut [f32], o: &mut [f32]) {
    use std::arch::x86_64::*;
    let (c, sc) = (m.row_codes(r), m.row_scales(r));
    let cols = m.cols;
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let nib = _mm_set1_epi8(0x0f);
    let cp = c.as_ptr();
    // the 16 weights of block b as 2 x FP4 (int8 -> f32), times s/2
    let block = |b: usize| -> (__m256, __m256) {
        let v = _mm_loadl_epi64(cp.add(8 * b) as *const __m128i);
        let lo = _mm_and_si128(v, nib);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), nib);
        let q = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        let s = _mm256_set1_ps(0.5 * cube_vault::nvf4::E4M3[*sc.get_unchecked(b) as usize]);
        let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), s);
        let w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), s);
        (w0, w1)
    };
    let hsum = |a: __m256| -> f32 {
        let h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)))
    };
    if n == 1 {
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let xp = x.as_ptr();
        for b in 0..m.nb {
            let (w0, w1) = block(b);
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(16 * b)), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(16 * b + 8)), a1);
        }
        o[0] = m.apply_g(hsum(_mm256_add_ps(a0, a1)));
        return;
    }
    for v in acc.iter_mut() {
        *v = 0.0;
    }
    for b in 0..m.nb {
        let (w0, w1) = block(b);
        for t in 0..n {
            let ap = acc.as_mut_ptr().add(8 * t);
            let xp = x.as_ptr().add(t * cols + 16 * b);
            let a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), _mm256_loadu_ps(ap));
            _mm256_storeu_ps(ap, _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), a));
        }
    }
    for t in 0..n {
        o[t] = m.apply_g(hsum(_mm256_loadu_ps(acc.as_ptr().add(8 * t))));
    }
}

/// NVFP4 rows, portable: per block `s * sum(fp4 * x)` in 8 lanes, the row sum times (or over) the per-tensor scale.
pub fn nvf_rows_scalar(m: &Nvf4, x: &[f32], out: &mut [f32], n: usize) {
    let cols = m.cols;
    out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
        || vec![0f32; 16],
        |q, (r, o)| {
            let (c, sc) = (m.row_codes(r), m.row_scales(r));
            for v in o.iter_mut() {
                *v = 0.0;
            }
            for b in 0..m.nb {
                for k in 0..8 {
                    let byte = c[8 * b + k];
                    q[2 * k] = cube_vault::nvf4::FP4[(byte & 15) as usize];
                    q[2 * k + 1] = cube_vault::nvf4::FP4[(byte >> 4) as usize];
                }
                let s = cube_vault::nvf4::E4M3[sc[b] as usize];
                for t in 0..n {
                    let xb = &x[t * cols + 16 * b..t * cols + 16 * b + 16];
                    let mut l = [0f32; 8];
                    for j in 0..8 {
                        l[j] = q[j].mul_add(xb[j], l[j]);
                        l[j] = q[j + 8].mul_add(xb[j + 8], l[j]);
                    }
                    let d = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
                    o[t] = s.mul_add(d, o[t]);
                }
            }
            for v in o.iter_mut() {
                *v = m.apply_g(*v);
            }
        },
    );
}

/// MLX affine rows. AVX2 + FMA + BMI2: `pdep` spreads 8 codes of any width into 8 bytes, then per 8 weights
/// `w = s * q + z` and `acc += w * x` (two FMAs, one horizontal sum per row and vector).
fn mlx_rows(m: &MlxA, x: &[f32], out: &mut [f32], n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if m.gs % 8 == 0 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("bmi2") {
            out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
                || vec![0f32; 8 * n],
                |acc, (r, o)| unsafe { mlx_row_avx2(m, r, x, n, acc, o) },
            );
            return;
        }
    }
    mlx_rows_scalar(m, x, out, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn mlx_row_avx2(m: &MlxA, r: usize, x: &[f32], n: usize, acc: &mut [f32], o: &mut [f32]) {
    use std::arch::x86_64::*;
    let (c, sc, bi) = (m.row_codes(r), m.row_scales(r), m.row_biases(r));
    let (cols, gs, bits) = (m.cols, m.gs, m.bits as usize);
    let mask: u64 = 0x0101_0101_0101_0101u64 * ((1u64 << bits) - 1);
    let clen = c.len();
    let cp = c.as_ptr();
    // 8 codes = `bits` bytes at byte offset k*bits; an 8-byte unaligned load unless that would run past the row
    let load = |k: usize| -> u64 {
        let off = k * bits;
        if off + 8 <= clen {
            std::ptr::read_unaligned(cp.add(off) as *const u64)
        } else {
            let mut t = [0u8; 8];
            t[..clen - off].copy_from_slice(&c[off..]);
            u64::from_le_bytes(t)
        }
    };
    let spread = |raw: u64| -> __m256 {
        let b = if bits == 8 { raw } else { _pdep_u64(raw, mask) };
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(b as i64)))
    };
    if n == 1 {
        let mut a = _mm256_setzero_ps();
        let xp = x.as_ptr();
        for g in 0..cols / gs {
            let (s, z) = (_mm256_set1_ps(cube_vault::mlxa::bf16(sc, g)), _mm256_set1_ps(cube_vault::mlxa::bf16(bi, g)));
            let k0 = g * gs / 8;
            for k in k0..k0 + gs / 8 {
                let w = _mm256_fmadd_ps(spread(load(k)), s, z);
                a = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(8 * k)), a);
            }
        }
        let h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        o[0] = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
        return;
    }
    for v in acc.iter_mut() {
        *v = 0.0;
    }
    for g in 0..cols / gs {
        let (s, z) = (_mm256_set1_ps(cube_vault::mlxa::bf16(sc, g)), _mm256_set1_ps(cube_vault::mlxa::bf16(bi, g)));
        let k0 = g * gs / 8;
        for k in k0..k0 + gs / 8 {
            let w = _mm256_fmadd_ps(spread(load(k)), s, z);
            for t in 0..n {
                let ap = acc.as_mut_ptr().add(8 * t);
                _mm256_storeu_ps(ap, _mm256_fmadd_ps(w, _mm256_loadu_ps(x.as_ptr().add(t * cols + 8 * k)), _mm256_loadu_ps(ap)));
            }
        }
    }
    for t in 0..n {
        o[t] = acc[8 * t..8 * t + 8].iter().sum();
    }
}

/// MLX affine rows, portable: per group g, `scale * sum(q * x) + bias * sum(x)`; sum(x) per group once per call.
fn mlx_rows_scalar(m: &MlxA, x: &[f32], out: &mut [f32], n: usize) {
    let (cols, gs, ng, bits) = (m.cols, m.gs, m.ng, m.bits);
    let mut xs = vec![0f32; n * ng];
    for t in 0..n {
        for g in 0..ng {
            let xb = &x[t * cols + g * gs..t * cols + (g + 1) * gs];
            let mut l = [0f32; 8];
            for k in (0..gs).step_by(8) {
                for j in 0..8 {
                    l[j] += xb[k + j];
                }
            }
            xs[t * ng + g] = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
        }
    }
    out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
        || vec![0f32; gs],
        |q, (r, o)| {
            let (c, sc, bi) = (m.row_codes(r), m.row_scales(r), m.row_biases(r));
            for v in o.iter_mut() {
                *v = 0.0;
            }
            let gb = gs * bits as usize / 8;
            for g in 0..ng {
                cube_vault::mlxa::unpack_group(bits, &c[g * gb..(g + 1) * gb], q);
                let (s, z) = (cube_vault::mlxa::bf16(sc, g), cube_vault::mlxa::bf16(bi, g));
                for t in 0..n {
                    let xb = &x[t * cols + g * gs..t * cols + (g + 1) * gs];
                    let mut l = [0f32; 8];
                    for k in (0..gs).step_by(8) {
                        for j in 0..8 {
                            l[j] = q[k + j].mul_add(xb[k + j], l[j]);
                        }
                    }
                    let d = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
                    o[t] += s.mul_add(d, z * xs[t * ng + g]);
                }
            }
        },
    );
}

/// 2 x FP4 value (exact integers 0, +-1, +-2, +-3, +-4, +-6, +-8, +-12); the scale carries the factor 0.5.
const FP4X2: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];

fn mxf_rows(m: &Mxf, x: &[f32], out: &mut [f32], n: usize) {
    let (cols, nb) = (m.cols, m.nb);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
            || (vec![0u8; nb], crate::simd::zero_acc(n)),
            |(sc, acc), (r, o)| {
                m.row_scales(r, sc);
                crate::simd::mxf_row(m.row_blocks(r), sc, x, cols, n, acc, o);
            },
        );
        return;
    }
    #[allow(unreachable_code)]
    out.par_chunks_mut(n).enumerate().with_min_len(16).for_each_init(
        || (vec![0u8; nb], vec![[0f32; 8]; n]),
        |(sc, acc), (r, o)| {
            m.row_scales(r, sc);
            let bl = m.row_blocks(r);
            for a in acc.iter_mut() {
                *a = [0f32; 8];
            }
            let mut w = [0f32; 32];
            for b in 0..nb {
                let q = &bl[b * 16..b * 16 + 16];
                for j in 0..16 {
                    w[2 * j] = FP4X2[(q[j] & 15) as usize];
                    w[2 * j + 1] = FP4X2[(q[j] >> 4) as usize];
                }
                let scl = ldexp_half(sc[b]);
                for t in 0..n {
                    let xb = &x[t * cols + b * 32..t * cols + b * 32 + 32];
                    let a = &mut acc[t];
                    for l in 0..8 {
                        let mut d = w[l] * xb[l];
                        d = w[8 + l].mul_add(xb[8 + l], d);
                        d = w[16 + l].mul_add(xb[16 + l], d);
                        d = w[24 + l].mul_add(xb[24 + l], d);
                        a[l] = scl.mul_add(d, a[l]);
                    }
                }
            }
            for t in 0..n {
                let a = &acc[t];
                o[t] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
            }
        },
    );
}

/// `ldexpf(0.5, s - 127)`, exact (including the subnormal range).
#[inline]
pub(crate) fn ldexp_half(s: u8) -> f32 {
    let e = s as i32 - 128;
    if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else {
        f32::from_bits(1u32 << (e + 149).max(0))
    }
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0f64;
    for &v in x {
        ss += v as f64 * v as f64;
    }
    let inv = 1.0f32 / ((ss / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = w[i] * (x[i] * inv);
    }
}

pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0f64;
    for &v in x.iter() {
        ss += v as f64 * v as f64;
    }
    let inv = 1.0f32 / ((ss / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = w[i] * (x[i] * inv);
    }
}

#[inline]
pub fn rope_head(v: &mut [f32], cs: &[f32], sn: &[f32]) {
    let half = cs.len();
    for i in 0..half {
        let (x0, x1) = (v[i], v[i + half]);
        v[i] = x0 * cs[i] - x1 * sn[i];
        v[i + half] = x1 * cs[i] + x0 * sn[i];
    }
}

/// f32 -> IEEE half, round to nearest even (what `_mm256_cvtps_ph(x, 0)` does)
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xFF) as i32;
    let m = x & 0x7F_FFFF;
    if e == 255 {
        return sign | 0x7C00 | if m != 0 { 0x200 | (m >> 13) as u16 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let mm = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let rem = mm & ((1u32 << shift) - 1);
        let mut r = mm >> shift;
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    let rem = m & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut e2: i32 = 113;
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
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip_matches_rne() {
        for bits in (0u32..=0xFFFF_FFFF).step_by(65_521) {
            let f = f32::from_bits(bits);
            if f.is_nan() {
                continue;
            }
            let h = f32_to_f16(f);
            let back = f16_to_f32(h);
            // the nearest representable half: no other half is closer
            if back.is_finite() && f.is_finite() {
                let up = f16_to_f32(h.wrapping_add(1));
                let dn = f16_to_f32(h.wrapping_sub(1));
                let d = (back as f64 - f as f64).abs();
                assert!(d <= (up as f64 - f as f64).abs() || !up.is_finite(), "{f} -> {h:#x}");
                assert!(d <= (dn as f64 - f as f64).abs() || !dn.is_finite() || h & 0x7FFF == 0, "{f} -> {h:#x}");
            }
        }
    }
    #[test]
    fn dot8_simd_matches_scalar() {
        let mut st = 12345u64;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32 / 16777216.0 - 0.5) * 3.0
        };
        for n in [1usize, 7, 8, 9, 31, 1000, 1027] {
            let w: Vec<f32> = (0..n).map(|_| r()).collect();
            let x: Vec<f32> = (0..n).map(|_| r()).collect();
            assert_eq!(dot8(&w, &x).to_bits(), dot8_scalar(&w, &x).to_bits(), "n={n}");
        }
    }
    #[test]
    fn ldexp_half_exact() {
        for s in 0..=255u8 {
            let want = 0.5f64 * 2f64.powi(s as i32 - 127);
            assert_eq!(ldexp_half(s) as f64, want, "s={s}");
        }
    }
}

#[cfg(test)]
mod dot8_n_tests {
    use super::*;

    #[test]
    fn blocked_equals_per_token_bit_for_bit() {
        let mut s = 99u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.0
        };
        for &cols in &[1usize, 7, 8, 9, 63, 64, 1000, 5120] {
            for &n in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25] {
                let w: Vec<f32> = (0..cols).map(|_| r()).collect();
                let x: Vec<f32> = (0..n * cols).map(|_| r()).collect();
                let mut out = vec![0f32; n];
                dot8_n(&w, &x, cols, n, &mut out);
                for t in 0..n {
                    let one = dot8(&w, &x[t * cols..(t + 1) * cols]);
                    assert_eq!(out[t].to_bits(), one.to_bits(), "cols {cols} n {n} token {t}");
                }
            }
        }
    }
}

#[cfg(test)]
mod f8_tests {
    use super::*;

    #[test]
    fn f8_rows_match_a_float64_reference() {
        let (rows, cols) = (29, 72);
        let mut seed = 3u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 33
        };
        // finite E4M3 codes (0x7f / 0xff are NaN)
        let codes: Vec<u8> = (0..rows * cols).map(|_| (next() % 0x7f) as u8 | ((next() & 1) as u8) << 7).collect();
        let rs: Vec<u8> = (0..rows).flat_map(|r| (0x3c00u16 + 7 * r as u16).to_le_bytes()).collect();
        for (mode, sd, sc) in [(0u8, 0u8, vec![]), (1, 0, 0.037f32.to_le_bytes().to_vec()), (2, 1, rs.clone())] {
            let b = cube_vault::fp8::blob(mode, sd, rows, cols, &codes, &sc).unwrap();
            let m = F8::parse(&b).unwrap();
            for n in [1usize, 3] {
                let x: Vec<f32> = (0..n * cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut y = vec![0f32; n * rows];
                Mat::F8(m).mv(&x, &mut y, n);
                let (mut e, mut nn) = (0f64, 0f64);
                for t in 0..n {
                    for r in 0..rows {
                        let s: f64 = (0..cols).map(|j| cube_vault::nvf4::E4M3[codes[r * cols + j] as usize] as f64 * x[t * cols + j] as f64).sum::<f64>() * m.scale(r) as f64;
                        e += (y[t * rows + r] as f64 - s).powi(2);
                        nn += s * s;
                    }
                }
                assert!((e / nn).sqrt() < 1e-6, "mode {mode} n {n}");
            }
        }
    }
}

#[cfg(test)]
mod nvf_tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    #[test]
    fn nvf_rows_match_a_float64_reference() {
        let (rows, cols) = (37, 160);
        let mut seed = 7u64;
        let codes: Vec<u8> = (0..rows * cols / 2).map(|_| lcg(&mut seed) as u8).collect();
        // scales in the normal E4M3 range (no NaN codes), padded table (12 columns for 10 blocks)
        let scales: Vec<u8> = (0..rows * 12).map(|_| (0x08 + lcg(&mut seed) % 0x70) as u8).collect();
        for (kind, g) in [(0u8, 0.0123f32), (1u8, 81.25f32)] {
            let b = cube_vault::nvf4::blob(kind, 0, rows, cols, &codes, &scales, rows, 12, &g.to_le_bytes()).unwrap();
            let m = Nvf4::parse(&b).unwrap();
            let w = m.dequant();
            for n in [1usize, 5] {
                let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut want = vec![0f64; n * rows];
                for t in 0..n {
                    for r in 0..rows {
                        // exact fp4 * s, then the per-tensor scale, in f64
                        let mut s = 0f64;
                        for j in 0..cols {
                            let byte = codes[r * cols / 2 + j / 2];
                            let q = cube_vault::nvf4::FP4[if j % 2 == 0 { byte & 15 } else { byte >> 4 } as usize] as f64;
                            s += q * cube_vault::nvf4::E4M3[scales[r * 12 + j / 16] as usize] as f64 * x[t * cols + j] as f64;
                        }
                        want[t * rows + r] = if kind == 1 { s / g as f64 } else { s * g as f64 };
                        // the dequantized row agrees with the reference to f32 rounding
                        let dq: f64 = (0..cols).map(|j| w[r * cols + j] as f64 * x[t * cols + j] as f64).sum();
                        assert!((dq - want[t * rows + r]).abs() <= 1e-5 * (1.0 + want[t * rows + r].abs()));
                    }
                }
                for path in 0..2 {
                    let mut y = vec![0f32; n * rows];
                    if path == 0 {
                        Mat::Nvf(m).mv(&x, &mut y, n);
                    } else {
                        let mut tmp = vec![0f32; rows * n];
                        nvf_rows_scalar(&m, &x, &mut tmp, n);
                        scatter(&tmp, &mut y, rows, n);
                    }
                    let (mut e, mut nn) = (0f64, 0f64);
                    for i in 0..n * rows {
                        e += (y[i] as f64 - want[i]).powi(2);
                        nn += want[i].powi(2);
                    }
                    let rel = (e / nn).sqrt();
                    assert!(rel < 1e-6, "kind {kind} n {n} path {path}: relL2 {rel}");
                }
            }
        }
    }
}
