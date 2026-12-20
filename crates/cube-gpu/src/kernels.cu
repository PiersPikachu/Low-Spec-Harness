// kernels.cu - the GPU engine's kernels (ported from engine/gpu/gpu_engine.cu and gpu_experts.cu of the C harness).
// Weights stay compressed in VRAM (huffman4 or rans4 blobs, exactly the vault's bytes); every matvec decodes them on the fly.
// Written for both nvcc --ptx (build time) and NVRTC (run time): no includes, plain extern "C" entry points.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define LMAX 12
#define NBMAX 16

__device__ __forceinline__ u32 ld4(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
__device__ __forceinline__ float bf(u32 sy, u32 e) { return __uint_as_float((((sy & 0x80u) << 8) | ((e & 255u) << 7) | (sy & 0x7Fu)) << 16); }

// ---------------------------------------------------------------- huffman4
// Y[t][r] (+)= bias[r] + sum_j W[r][j] * X[t][j] for t < n (n <= NB); 4 threads per row (one per interleaved exponent stream),
// each weight decoded once for all n vectors
template <int NB> __device__ void mvb_huff(const u8 *es, const u32 *off, const u8 *sm, const u16 *glut, int rows, int cols,
                                           const float *__restrict__ x, float *__restrict__ y, const float *__restrict__ bias, int acc, int n) {
    __shared__ u16 lut[1 << LMAX];
    for (int i = threadIdx.x; i < (1 << LMAX); i += blockDim.x) lut[i] = glut[i];
    __syncthreads();
    int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3; bool live = r < rows; float s[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) s[t] = 0.f;
    if (live) {
        u32 pos = off[4 * (u64)r + k]; u64 a = 0; int nb = 0; const u8 *smr = sm + (u64)r * cols; u32 nxt = ld4(es + pos); pos += 4;
        for (int j = k; j < cols; j += 4) {
            if (nb < 12) { a |= (u64)nxt << nb; nb += 32; nxt = ld4(es + pos); pos += 4; }
            u32 e = lut[a & 4095]; int l = e >> 8; a >>= l; nb -= l;
            float w = bf(smr[j], e);
#pragma unroll
            for (int t = 0; t < NB; t++) if (t < n) s[t] += w * x[(u64)t * cols + j];
        }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) { float o = v + (bias ? bias[r] : 0.f); u64 yi = (u64)t * rows + r; if (acc) y[yi] += o; else y[yi] = o; }
    }
}
extern "C" __global__ void __launch_bounds__(64) mvb_huff1(const u8 *es, const u32 *off, const u8 *sm, const u16 *lut, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_huff<1>(es, off, sm, lut, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_huff4(const u8 *es, const u32 *off, const u8 *sm, const u16 *lut, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_huff<4>(es, off, sm, lut, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_huff16(const u8 *es, const u32 *off, const u8 *sm, const u16 *lut, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_huff<NBMAX>(es, off, sm, lut, rows, cols, x, y, bias, acc, n); }

// Prompts through the matrix offload: a huffman4 matrix decoded once into bf16 (exact: the vault's weights are bf16),
// then multiplied by many tokens. Layout per row and lane k (the 4 interleaved streams): W[(r*4 + k)*L + i] = w(r, k + 4i),
// L = cols/4 - each thread of the fused kernel reads its own column sequence. mvb_tile / mvb_dense run mvb_huff's
// arithmetic step for step (same 4 threads per row, same column order, same products and lane sums), so their results
// are bit-identical to mvb_huff for any number of tokens.
extern "C" __global__ void __launch_bounds__(64) unpack_huff(const u8 *es, const u32 *off, const u8 *sm, const u16 *glut, int rows, int cols, u16 *W) {
    __shared__ u16 lut[1 << LMAX];
    for (int i = threadIdx.x; i < (1 << LMAX); i += blockDim.x) lut[i] = glut[i];
    __syncthreads();
    int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3, L = cols >> 2;
    if (r >= rows) return;
    u32 pos = off[4 * (u64)r + k]; u64 a = 0; int nb = 0; const u8 *smr = sm + (u64)r * cols; u32 nxt = ld4(es + pos); pos += 4;
    u16 *wr = W + ((u64)r * 4 + k) * L;
    for (int j = k, i = 0; j < cols; j += 4, i++) {
        if (nb < 12) { a |= (u64)nxt << nb; nb += 32; nxt = ld4(es + pos); pos += 4; }
        u32 e = lut[a & 4095]; int l = e >> 8; a >>= l; nb -= l;
        u32 sy = smr[j];
        wr[i] = (u16)(((sy & 0x80u) << 8) | ((e & 255u) << 7) | (sy & 0x7Fu));
    }
}
template <int NB> __device__ void mvb_dense(const u16 *W, int rows, int cols, const float *__restrict__ x, float *__restrict__ y, const float *__restrict__ bias, int acc, int n) {
    int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3, L = cols >> 2; bool live = r < rows; float s[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) s[t] = 0.f;
    if (live) {
        const u16 *wr = W + ((u64)r * 4 + k) * L;
        for (int j = k, i = 0; j < cols; j += 4, i++) {
            float w = __uint_as_float((u32)wr[i] << 16);
#pragma unroll
            for (int t = 0; t < NB; t++) if (t < n) s[t] += w * x[(u64)t * cols + j];
        }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) { float o = v + (bias ? bias[r] : 0.f); u64 yi = (u64)t * rows + r; if (acc) y[yi] += o; else y[yi] = o; }
    }
}
extern "C" __global__ void __launch_bounds__(64) mvb_dense32(const u16 *W, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_dense<32>(W, rows, cols, x, y, bias, acc, n); }

// The same products for up to TT tokens, tiled: 32 rows per block (128 threads), the tokens' columns staged in shared
// memory per lane (xs[k][t][i] = x[t][jc + k + 4i]) so 32 rows share each load; each thread walks its columns in the
// same order as mvb_huff (4 per step, one product each). Needs cols % 16 == 0.
#define TT 64
#define TC 128
extern "C" __global__ void __launch_bounds__(128) mvb_tile(const u16 *W, int rows, int cols, const float *__restrict__ x, float *__restrict__ y, int n) {
    __shared__ __align__(16) float xs[4][TT][TC / 4];
    int r = blockIdx.x * 32 + (threadIdx.x >> 2), k = threadIdx.x & 3, L = cols >> 2; bool live = r < rows; float s[TT];
#pragma unroll
    for (int t = 0; t < TT; t++) s[t] = 0.f;
    const u16 *wr = W + ((u64)(live ? r : 0) * 4 + k) * L;
    for (int jc = 0; jc < cols; jc += TC) {
        int w = min(TC, cols - jc);
        __syncthreads();
        for (int idx = threadIdx.x; idx < TT * TC; idx += blockDim.x) {
            int t = idx / TC, c = idx % TC;
            xs[c & 3][t][c >> 2] = (t < n && c < w) ? x[(u64)t * cols + jc + c] : 0.f;
        }
        __syncthreads();
        if (live) {
            int cnt = w >> 2, i0 = jc >> 2;
            for (int i = 0; i < cnt; i += 4) {
                float w0 = __uint_as_float((u32)wr[i0 + i] << 16), w1 = __uint_as_float((u32)wr[i0 + i + 1] << 16);
                float w2 = __uint_as_float((u32)wr[i0 + i + 2] << 16), w3 = __uint_as_float((u32)wr[i0 + i + 3] << 16);
#pragma unroll
                for (int t = 0; t < TT; t++) {
                    if (t < n) {
                        float4 xv = *(const float4 *)&xs[k][t][i];
                        s[t] += w0 * xv.x; s[t] += w1 * xv.y; s[t] += w2 * xv.z; s[t] += w3 * xv.w;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) y[(u64)t * rows + r] = v;
    }
}

// Variants of mvb_tile for `cube gpubench` (same arithmetic, same bits): RB rows per block (RB*4 threads), up to T tokens
// per launch; each lane's column block padded by 4 floats so the 4 lanes' 16-byte loads fall in different banks.
template <int T, int RB> __device__ void mvb_tilev(const u16 *W, int rows, int cols, const float *__restrict__ x, float *__restrict__ y, int n) {
    __shared__ __align__(16) float xs[4 * (T * (TC / 4) + 4)];
    const int LS = T * (TC / 4) + 4;
    int r = blockIdx.x * RB + (threadIdx.x >> 2), k = threadIdx.x & 3, L = cols >> 2; bool live = r < rows; float s[T];
#pragma unroll
    for (int t = 0; t < T; t++) s[t] = 0.f;
    const u16 *wr = W + ((u64)(live ? r : 0) * 4 + k) * L;
    for (int jc = 0; jc < cols; jc += TC) {
        int w = min(TC, cols - jc);
        __syncthreads();
        for (int idx = threadIdx.x; idx < T * TC; idx += blockDim.x) {
            int t = idx / TC, c = idx % TC;
            xs[(c & 3) * LS + t * (TC / 4) + (c >> 2)] = (t < n && c < w) ? x[(u64)t * cols + jc + c] : 0.f;
        }
        __syncthreads();
        if (live) {
            int cnt = w >> 2, i0 = jc >> 2;
            const float *xl = xs + k * LS;
            for (int i = 0; i < cnt; i += 4) {
                float w0 = __uint_as_float((u32)wr[i0 + i] << 16), w1 = __uint_as_float((u32)wr[i0 + i + 1] << 16);
                float w2 = __uint_as_float((u32)wr[i0 + i + 2] << 16), w3 = __uint_as_float((u32)wr[i0 + i + 3] << 16);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    if (t < n) {
                        float4 xv = *(const float4 *)&xl[t * (TC / 4) + i];
                        s[t] += w0 * xv.x; s[t] += w1 * xv.y; s[t] += w2 * xv.z; s[t] += w3 * xv.w;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) y[(u64)t * rows + r] = v;
    }
}
extern "C" __global__ void __launch_bounds__(128) tile64r32(const u16 *W, int rows, int cols, const float *x, float *y, int n) { mvb_tilev<64, 32>(W, rows, cols, x, y, n); }
extern "C" __global__ void __launch_bounds__(256) tile64r64(const u16 *W, int rows, int cols, const float *x, float *y, int n) { mvb_tilev<64, 64>(W, rows, cols, x, y, n); }
extern "C" __global__ void __launch_bounds__(256) tile32r64(const u16 *W, int rows, int cols, const float *x, float *y, int n) { mvb_tilev<32, 64>(W, rows, cols, x, y, n); }
extern "C" __global__ void __launch_bounds__(256) tile16r64(const u16 *W, int rows, int cols, const float *x, float *y, int n) { mvb_tilev<16, 64>(W, rows, cols, x, y, n); }

// one embedding row, 4 threads (one per stream)
extern "C" __global__ void embed_huff(const u8 *es, const u32 *off, const u8 *sm, const u16 *lut, int cols, int tok, float *out) {
    int k = threadIdx.x; u32 pos = off[4 * (u64)tok + k]; u64 a = 0; int nb = 0; const u8 *smr = sm + (u64)tok * cols;
    for (int j = k; j < cols; j += 4) {
        while (nb < 12) { a |= (u64)es[pos++] << nb; nb += 8; }
        u32 e = lut[a & 4095]; int l = e >> 8; a >>= l; nb -= l;
        out[j] = bf(smr[j], e);
    }
}

// ---------------------------------------------------------------- rans4: M = 2^12, tab[slot] = sym | (freq-1)<<8 | (slot-cum)<<20
#define RANS_STEP(xs, p, tab, e) { u32 t_ = tab[xs & 4095u]; e = t_ & 255u; xs = (((t_ >> 8) & 4095u) + 1u) * (xs >> 12) + (t_ >> 20); while (xs < (1u << 23)) xs = (xs << 8) | *p++; }
template <int NB> __device__ void mvb_rans(const u8 *cs, const u32 *off, const u8 *sm, const u32 *gtab, int rows, int cols, int R,
                                           const float *__restrict__ x, float *__restrict__ y, const float *__restrict__ bias, int acc, int n) {
    __shared__ u32 tab[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) tab[i] = gtab[i];
    __syncthreads();
    int chain = blockIdx.x * blockDim.x + threadIdx.x, blk = chain >> 2, k = chain & 3, nblk = (rows + R - 1) / R;
    bool live = blk < nblk; int r0 = blk * R, nr = live ? min(R, rows - r0) : 0; const u8 *p = cs; u32 xs = 0;
    if (live) { p = cs + off[4 * (u64)blk + k]; xs = ld4(p); p += 4; }
    for (int i = 0; i < R; i++) {                      // same trip count for every lane: the shuffles below need the whole warp
        float s[NB];
#pragma unroll
        for (int t = 0; t < NB; t++) s[t] = 0.f;
        if (i < nr) {
            const u8 *smr = sm + (u64)(r0 + i) * cols;
            for (int j = k; j < cols; j += 4) {
                u32 e; RANS_STEP(xs, p, tab, e)
                float w = bf(smr[j], e);
#pragma unroll
                for (int t = 0; t < NB; t++) if (t < n) s[t] += w * x[(u64)t * cols + j];
            }
        }
#pragma unroll
        for (int t = 0; t < NB; t++) {
            float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (i < nr && k == 0 && t < n) { int r = r0 + i; float o = v + (bias ? bias[r] : 0.f); u64 yi = (u64)t * rows + r; if (acc) y[yi] += o; else y[yi] = o; }
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) mvb_rans1(const u8 *cs, const u32 *off, const u8 *sm, const u32 *tab, int rows, int cols, int R, const float *x, float *y, const float *bias, int acc, int n) { mvb_rans<1>(cs, off, sm, tab, rows, cols, R, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(128) mvb_rans4(const u8 *cs, const u32 *off, const u8 *sm, const u32 *tab, int rows, int cols, int R, const float *x, float *y, const float *bias, int acc, int n) { mvb_rans<4>(cs, off, sm, tab, rows, cols, R, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(128) mvb_rans16(const u8 *cs, const u32 *off, const u8 *sm, const u32 *tab, int rows, int cols, int R, const float *x, float *y, const float *bias, int acc, int n) { mvb_rans<NBMAX>(cs, off, sm, tab, rows, cols, R, x, y, bias, acc, n); }

// embedding row `tok`: the 4 chains of its row block decode up to and including that row
extern "C" __global__ void embed_rans(const u8 *cs, const u32 *off, const u8 *sm, const u32 *tab, int cols, int R, int tok, float *out) {
    int k = threadIdx.x, blk = tok / R, i0 = tok - blk * R;
    const u8 *p = cs + off[4 * (u64)blk + k]; u32 xs = ld4(p); p += 4;
    const u8 *smr = sm + (u64)tok * cols;
    for (int i = 0; i <= i0; i++)
        for (int j = k; j < cols; j += 4) { u32 e; RANS_STEP(xs, p, tab, e) if (i == i0) out[j] = bf(smr[j], e); }
}

// ---------------------------------------------------------------- the rest of a decoder layer
__device__ float block_sum(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31; __syncthreads(); if (l == 0) red[w] = v; __syncthreads();
    float t = 0.f; for (int i = 0; i < (blockDim.x >> 5); i++) t += red[i]; return t;
}
__device__ float block_max(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31; __syncthreads(); if (l == 0) red[w] = v; __syncthreads();
    float t = -1e30f; for (int i = 0; i < (blockDim.x >> 5); i++) t = fmaxf(t, red[i]); return t;
}

// RMSNorm of the blockIdx.x-th group of n values; out may alias x
extern "C" __global__ void rms(const float *x, const float *w, float *out, int n, float eps) {
    __shared__ float red[32]; const float *xx = x + (u64)blockIdx.x * n; float *oo = out + (u64)blockIdx.x * n; float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xx[i] * xx[i];
    ss = block_sum(ss, red); float inv = 1.0f / sqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) oo[i] = w[i] * (xx[i] * inv);
}

// rotate q in place; rotate k into the cache slot; copy v into the cache slot (blocks 0..nh-1: q heads, nh..: kv heads)
extern "C" __global__ void rope(float *Q, const float *K, const float *V, float *kc, float *vc, const float *cs, const float *sn, int nh, int hd) {
    int h = blockIdx.x, half = hd >> 1;
    if (h < nh) { float *q = Q + h * hd; for (int i = threadIdx.x; i < half; i += blockDim.x) { float a = q[i], b = q[i + half], c = cs[i], s = sn[i]; q[i] = a * c - b * s; q[i + half] = b * c + a * s; } }
    else { int kh = h - nh; const float *k = K + kh * hd; float *ko = kc + kh * hd, *vo = vc + kh * hd; const float *v = V + kh * hd;
        for (int i = threadIdx.x; i < half; i += blockDim.x) { float a = k[i], b = k[i + half], c = cs[i], s = sn[i]; ko[i] = a * c - b * s; ko[i + half] = b * c + a * s; }
        for (int d = threadIdx.x; d < hd; d += blockDim.x) vo[d] = v[d]; }
}

// one block per query head: causal softmax(q.k/sqrt(hd)) @ v over npos cached positions; scores in global scratch (any length)
extern "C" __global__ void attn(const float *Q, const float *kc, const float *vc, float *ATT, float *scr, int nh, int nkv, int hd, int npos, float scale) {
    __shared__ float red[32];
    int h = blockIdx.x, kvh = h / (nh / nkv), kvd = nkv * hd; const float *q = Q + h * hd; float *sc = scr + (u64)h * npos; float mx = -1e30f;
    for (int t = threadIdx.x; t < npos; t += blockDim.x) { const float *k = kc + (u64)t * kvd + kvh * hd; float d = 0.f; for (int i = 0; i < hd; i++) d += q[i] * k[i]; d *= scale; sc[t] = d; mx = fmaxf(mx, d); }
    mx = block_max(mx, red); float sum = 0.f;
    for (int t = threadIdx.x; t < npos; t += blockDim.x) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
    sum = block_sum(sum, red); __syncthreads(); float inv = 1.0f / sum;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { float a = 0.f; for (int t = 0; t < npos; t++) a += sc[t] * vc[(u64)t * kvd + kvh * hd + d]; ATT[h * hd + d] = a * inv; }
}

// Attention of n tokens over listed KV slots (prefill, plain decode and tree passes of the matrix offload): block = one
// (token, head), 128 threads. K, V: slots x kvd; klist[koff[t]..koff[t+1]): token t's slots in order (the cache, then its
// own ancestors / earlier tokens). Every step runs in an order fixed by that list alone (strided per-thread sums, the same
// block reductions), so a token's result does not depend on the other tokens of the launch. At most ATT_MAXK keys.
#define ATT_MAXK 8192
extern "C" __global__ void __launch_bounds__(128) attn_list(const float *Q, const float *K, const float *V, const u32 *klist, const u32 *koff, float *O, int nh, int nkv, int hd, float scale) {
    __shared__ float sc[ATT_MAXK];
    __shared__ float qs[256];
    __shared__ float red[32];
    int t = blockIdx.x / nh, h = blockIdx.x % nh, kvh = h / (nh / nkv), kvd = nkv * hd;
    const float *q = Q + ((u64)t * nh + h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[d] = q[d];
    __syncthreads();
    u32 k0 = koff[t], nk = koff[t + 1] - k0; float mx = -1e30f;
    for (u32 i = threadIdx.x; i < nk; i += blockDim.x) {
        const float *kk = K + (u64)klist[k0 + i] * kvd + kvh * hd; float s = 0.f;
        for (int d = 0; d < hd; d++) s += qs[d] * kk[d];
        s *= scale; sc[i] = s; mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red); float sum = 0.f;
    for (u32 i = threadIdx.x; i < nk; i += blockDim.x) { float e = expf(sc[i] - mx); sc[i] = e; sum += e; }
    sum = block_sum(sum, red); __syncthreads(); float inv = 1.0f / sum;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        for (u32 i = 0; i < nk; i++) a += sc[i] * V[(u64)klist[k0 + i] * kvd + kvh * hd + d];
        O[((u64)t * nh + h) * hd + d] = a * inv;
    }
}

extern "C" __global__ void silu_mul(float *g, const float *u, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float a = g[i]; g[i] = a / (1.0f + expf(-a)) * u[i]; } }

// ---------------------------------------------------------------- gpt-oss MXFP4 experts (VRAM tier)
// one warp per output row; each lane reads one 32-bit word (8 FP4 codes) at a time (coalesced); FP4 table in shared memory;
// MXF4 (scales as released) or MXF2 (2-bit packed scales + exception rows); up to 8 token vectors per pass
extern "C" __global__ void mxf4(const u8 *sub, int rows, int cols, const float *__restrict__ X, float *__restrict__ Y, int m) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) { const float F[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f}; lut[threadIdx.x] = F[threadIdx.x]; }
    __syncthreads();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols / 32, nw = cols / 8; const u8 *S = sub + 12 + (u64)row * nb;
    const u32 *Wd = (const u32 *)(sub + 12 + (u64)rows * nb + (u64)row * nb * 16);
    int mx2 = sub[3] == '2'; u32 desc = 0; const u8 *pk = 0, *ex = 0;
    if (mx2) { u32 pb = *(const u32 *)(sub + 12), boff = *(const u32 *)(sub + 20);
        desc = ((const u32 *)(sub + 24))[row]; pk = sub + 24 + 4 * (u64)rows + (u64)row * pb;
        ex = sub + 24 + 4 * (u64)rows + (u64)rows * pb + (u64)(desc & 0x7fffffffu) * nb;
        Wd = (const u32 *)(sub + boff + (u64)row * nb * 16); }
    for (int t0 = 0; t0 < m; t0 += 8) {
        int tn = m - t0 < 8 ? m - t0 : 8; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int wi = lane; wi < nw; wi += 32) {
            int bi = wi >> 2; int e8 = !mx2 ? (int)__ldg(S + bi) : (desc >> 31) ? (int)__ldg(ex + bi) : (int)(desc & 255u) + ((__ldg(pk + (bi >> 2)) >> ((bi & 3) * 2)) & 3);
            u32 v = __ldg(Wd + wi); float sc = ldexpf(1.0f, e8 - 127); float w[8];
#pragma unroll
            for (int j = 0; j < 4; j++) { u32 byte = (v >> (8 * j)) & 255u; w[2 * j] = lut[byte & 15u]; w[2 * j + 1] = lut[byte >> 4]; }
            for (int t = 0; t < tn; t++) {
                const float4 *xx = (const float4 *)(X + (u64)(t0 + t) * cols + (u64)wi * 8); float4 a = xx[0], b = xx[1];
                float s = w[0] * a.x; s = fmaf(w[1], a.y, s); s = fmaf(w[2], a.z, s); s = fmaf(w[3], a.w, s);
                s = fmaf(w[4], b.x, s); s = fmaf(w[5], b.y, s); s = fmaf(w[6], b.z, s); s = fmaf(w[7], b.w, s);
                acc[t] = fmaf(sc, s, acc[t]);
            }
        }
        for (int t = 0; t < tn; t++) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (lane == 0) Y[(u64)(t0 + t) * rows + row] = v;
        }
    }
}
// clamped SwiGLU of interleaved gate/up (+ bias)
extern "C" __global__ void act_gptoss(const float *GU, const float *bgu, float *A, int m, int I, float lim, float al) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= m * I) return;
    int t = i / I, j = i % I; const float *g = GU + (u64)t * 2 * I;
    float gt = g[2 * j] + bgu[2 * j], up = g[2 * j + 1] + bgu[2 * j + 1];
    gt = fminf(gt, lim); up = fminf(fmaxf(up, -lim), lim);
    A[i] = (up + 1.0f) * (gt / (1.0f + expf(-al * gt)));
}
extern "C" __global__ void add_bias(float *D, const float *b, int m, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < m * n) D[i] += b[i % n]; }

/* ---------- rank-1 weight patches: Y (n x od) -= u (w . x) for X (n x id); one block of 256 per token for the dot */
extern "C" __global__ void patch_dot(const float *w, const float *X, float *D, int id) {
    __shared__ double sh[256];
    const float *x = X + (size_t)blockIdx.x * id;
    double s = 0;
    for (int j = threadIdx.x; j < id; j += blockDim.x) s += (double)w[j] * (double)x[j];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) D[blockIdx.x] = (float)sh[0];
}
extern "C" __global__ void patch_axpy(const float *u, const float *D, float *Y, int od, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)od * n) {
        int t = (int)(i / od), r = (int)(i % od);
        Y[i] -= D[t] * u[r];
    }
}

// ---------------------------------------------------------------- KV device: decode attention over KEEL codes (split-K)
// One token's attention over a layer's full KV, flash-decoding style: the keys are cut into splits; a block per
// (split, KV head) walks its split in tiles of KT keys, keeps an online softmax per query head of the group (G <= GMAX)
// and writes (max, sum, unnormalized output) for the split; kv_reduce merges the splits per query head.
// Coded rows (KEEL, keel.rs): per row and KV head one fp16 scale s and one Lloyd-Max level index per value (keys 4-bit,
// values VB-bit, packed little-end first). Key = RoPE_p(H(s * lambda[c]) / sqrt(HD) + mu_k) - H the Sylvester Hadamard
// (its own inverse) - decoded once per tile and shared by the G query heads. Values stay in the Hadamard domain: the
// split output sum_p w_p s_p lambda[c_p] is turned back once per head in kv_reduce (H(acc)/sqrt(HD) + sum_p w_p * mu_v),
// so a value costs one multiply per element. Exact rows (sinks, hot window, or everything in f16 mode): IEEE fp16 rows
// as the CPU cache has them. Index j of a part maps to position j < ns ? j : lo + (j - ns).
#define KT 32
#define GMAX 8
__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

template <int HD, int HALF, int CODED, int VB>
__device__ void kv_part(const u8 *__restrict__ kc, const u8 *__restrict__ vc, const u16 *__restrict__ ks, const u16 *__restrict__ vs,
                        const u16 *__restrict__ kx, const u16 *__restrict__ vx, const float *__restrict__ lam, const float *__restrict__ muk,
                        const float *__restrict__ cosT, const float *__restrict__ sinT, const float *__restrict__ q,
                        float *pacc, float *pm, float *pl, int nkv, int G, int nidx, int ns, int lo, int split, int part0, float scale) {
    constexpr int NT = 128, R = HD / 32, RS = NT / HD, NA = GMAX / RS, HR = HALF / 32;
    __shared__ float Qs[GMAX][HD];
    __shared__ float Ks[KT][HD + 1];
    __shared__ float Vs[KT][HD + 1];
    __shared__ float Sc[GMAX][KT];
    __shared__ float Mx[GMAX], Lx[GMAX], Ax[GMAX];
    __shared__ float lk[16], lv[16];
    const int kvh = blockIdx.x % nkv, sp = blockIdx.x / nkv, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int jb = sp * split, je = min(jb + split, nidx), dd = tid % HD, gq = tid / HD;
    for (int i = tid; i < G * HD; i += NT) Qs[i / HD][i % HD] = q[(u64)kvh * G * HD + i] * scale;
    if (tid < 16) { lk[tid] = lam[tid]; lv[tid] = lam[16 + tid]; }
    if (tid < GMAX) { Mx[tid] = -1e30f; Lx[tid] = 0.f; Ax[tid] = 1.f; }
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; i++) acc[i] = 0.f;
    __syncthreads();
    for (int jt = jb; jt < je; jt += KT) {
        const int nk = min(KT, je - jt);
        // 1: the tile's keys (post-RoPE) into Ks, its values (Hadamard domain when coded) into Vs - one warp per key
        for (int kk = warp; kk < KT; kk += NT / 32) {
            float x[R], y[R];
            const int j = jt + kk, pos = j < ns ? j : lo + (j - ns);
            if (kk >= nk) {
#pragma unroll
                for (int r = 0; r < R; r++) { x[r] = 0.f; y[r] = 0.f; }
            } else if (CODED) {
                const u64 row = (u64)pos * nkv + kvh;
                const float s = h2f(ks[row]), sv = h2f(vs[row]);
                constexpr int PB = 8 / VB, VM = (1 << VB) - 1;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const int e = lane + 32 * r;
                    x[r] = s * lk[(kc[row * (HD / 2) + (e >> 1)] >> ((e & 1) * 4)) & 15];
                    y[r] = sv * lv[(vc[row * (HD / PB) + e / PB] >> ((e % PB) * VB)) & VM];
                }
#pragma unroll
                for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
                    for (int r = 0; r < R; r++) { const float p = __shfl_xor_sync(0xffffffffu, x[r], h); x[r] = (lane & h) ? p - x[r] : x[r] + p; }
                }
#pragma unroll
                for (int h = 1; h < R; h <<= 1) {
#pragma unroll
                    for (int r = 0; r < R; r++) if (!(r & h)) { const float a = x[r], b = x[r + h]; x[r] = a + b; x[r + h] = a - b; }
                }
                const float nrm = rsqrtf((float)HD);
#pragma unroll
                for (int r = 0; r < R; r++) x[r] = x[r] * nrm + muk[kvh * HD + lane + 32 * r];
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    const int i = lane + 32 * r;
                    const float c = cosT[(u64)pos * HALF + i], sn = sinT[(u64)pos * HALF + i], a = x[r], b = x[r + HR];
                    x[r] = a * c - b * sn;
                    x[r + HR] = b * c + a * sn;
                }
            } else {
                const u64 o = ((u64)pos * nkv + kvh) * HD;
#pragma unroll
                for (int r = 0; r < R; r++) { x[r] = h2f(kx[o + lane + 32 * r]); y[r] = h2f(vx[o + lane + 32 * r]); }
            }
#pragma unroll
            for (int r = 0; r < R; r++) { Ks[kk][lane + 32 * r] = x[r]; Vs[kk][lane + 32 * r] = y[r]; }
        }
        __syncthreads();
        // 2: scores of the G heads x KT keys (16 threads per head)
        {
            const int g = tid >> 4;
            if (g < G)
                for (int kk = tid & 15; kk < KT; kk += 16) {
                    float s = 0.f;
#pragma unroll 16
                    for (int d = 0; d < HD; d++) s += Qs[g][d] * Ks[kk][d];
                    Sc[g][kk] = s;
                }
        }
        __syncthreads();
        // 3: online softmax per head (a warp per head, a lane per key)
        for (int g = warp; g < G; g += NT / 32) {
            const bool ok = lane < nk;
            const float s = Sc[g][lane], mo = Mx[g], mn = fmaxf(mo, wmax(ok ? s : -1e30f));
            const float p = ok ? expf(s - mn) : 0.f, sum = wsum(p);
            Sc[g][lane] = p;
            if (lane == 0) { const float a = expf(mo - mn); Ax[g] = a; Lx[g] = Lx[g] * a + sum; Mx[g] = mn; }
        }
        __syncthreads();
        // 4: values
#pragma unroll
        for (int i = 0; i < NA; i++) {
            const int g = gq + RS * i;
            if (g < G) {
                float a = acc[i] * Ax[g];
                for (int kk = 0; kk < nk; kk++) a += Sc[g][kk] * Vs[kk][dd];
                acc[i] = a;
            }
        }
        __syncthreads();
    }
    const int nh = nkv * G, part = part0 + sp;
#pragma unroll
    for (int i = 0; i < NA; i++) {
        const int g = gq + RS * i;
        if (g < G) pacc[((u64)part * nh + kvh * G + g) * HD + dd] = acc[i];
    }
    if (tid < G) { pm[(u64)part * nh + kvh * G + tid] = Mx[tid]; pl[(u64)part * nh + kvh * G + tid] = Lx[tid]; }
}
#define KVPART_ARGS const u8 *kc, const u8 *vc, const u16 *ks, const u16 *vs, const u16 *kx, const u16 *vx, const float *lam, const float *muk, const float *cosT, const float *sinT, const float *q, float *pacc, float *pm, float *pl, int nkv, int G, int nidx, int ns, int lo, int split, int part0, float scale
#define KVPART_PASS kc, vc, ks, vs, kx, vx, lam, muk, cosT, sinT, q, pacc, pm, pl, nkv, G, nidx, ns, lo, split, part0, scale
extern "C" __global__ void __launch_bounds__(128) kv_keel64_v2(KVPART_ARGS) { kv_part<64, 32, 1, 2>(KVPART_PASS); }
extern "C" __global__ void __launch_bounds__(128) kv_keel64_v4(KVPART_ARGS) { kv_part<64, 32, 1, 4>(KVPART_PASS); }
extern "C" __global__ void __launch_bounds__(128) kv_f16_64(KVPART_ARGS) { kv_part<64, 32, 0, 4>(KVPART_PASS); }

// Merge the splits of one query head: coded parts [0, nc) (Hadamard domain: one inverse transform + the mean term),
// exact parts [nc, nc + ne), and the learned sink logit (gpt-oss) in the denominator - as the CPU engine's attend.
// fold: V rows are in the Hadamard domain already (H folded into W_v / W_o): no inverse transform, the output stays there
// and the value mean (muv, in that domain) is added with the coded rows' share of the softmax mass (the sink takes none).
template <int HD>
__device__ void kv_reduce(const float *pacc, const float *pm, const float *pl, int nc, int ne, const float *muv, const float *sinks, int has_sinks, float *out, int nkv, int G, int fold) {
    __shared__ float a[HD];
    const int hh = blockIdx.x, nh = nkv * G, kvh = hh / G, d = threadIdx.x;
    float Mc = -1e30f, Lc = 0.f, ac = 0.f, Me = -1e30f, Le = 0.f, ae = 0.f;
    for (int i = 0; i < nc; i++) Mc = fmaxf(Mc, pm[(u64)i * nh + hh]);
    for (int i = 0; i < nc; i++) { const float w = expf(pm[(u64)i * nh + hh] - Mc); Lc += w * pl[(u64)i * nh + hh]; ac += w * pacc[((u64)i * nh + hh) * HD + d]; }
    if (fold) {
        ac = nc > 0 ? ac + Lc * muv[kvh * HD + d] : 0.f;
    } else {
        a[d] = ac;
        for (int h = 1; h < HD; h <<= 1) {
            __syncthreads();
            const float x = a[d], p = a[d ^ h];
            __syncthreads();
            a[d] = (d & h) ? p - x : x + p;
        }
        __syncthreads();
        ac = nc > 0 ? a[d] * rsqrtf((float)HD) + Lc * muv[kvh * HD + d] : 0.f;
    }
    for (int i = nc; i < nc + ne; i++) Me = fmaxf(Me, pm[(u64)i * nh + hh]);
    for (int i = nc; i < nc + ne; i++) { const float w = expf(pm[(u64)i * nh + hh] - Me); Le += w * pl[(u64)i * nh + hh]; ae += w * pacc[((u64)i * nh + hh) * HD + d]; }
    float M = fmaxf(Mc, Me);
    if (has_sinks) M = fmaxf(M, sinks[hh]);
    const float wc = expf(Mc - M), we = expf(Me - M);
    const float L = Lc * wc + Le * we + (has_sinks ? expf(sinks[hh] - M) : 0.f);
    out[(u64)hh * HD + d] = (ac * wc + ae * we) / L;
}
extern "C" __global__ void __launch_bounds__(64) kv_reduce64(const float *pacc, const float *pm, const float *pl, int nc, int ne, const float *muv, const float *sinks, int has_sinks, float *out, int nkv, int G, int fold) {
    kv_reduce<64>(pacc, pm, pl, nc, ne, muv, sinks, has_sinks, out, nkv, G, fold);
}

// Prompt attention over exact fp16 rows (slot = position): a block per (KV head, tile of 128/G tokens), a thread per
// (token, query head) holding its query and output in registers; the K/V tile in shared memory is read by all threads
// (broadcast), so each row is read once per token tile instead of once per token. Causal: token t sees positions <= p0+t.
template <int HD>
__device__ void kv_prefill(const u16 *__restrict__ kx, const u16 *__restrict__ vx, const float *__restrict__ q, float *out, const float *sinks, int has_sinks,
                           int nkv, int G, int p0, int n, float scale) {
    constexpr int NT = 128;
    __shared__ float Ks[KT][HD];
    __shared__ float Vs[KT][HD];
    const int QT = NT / G, kvh = blockIdx.x % nkv, tb = blockIdx.x / nkv, tid = threadIdx.x;
    const int tok = tb * QT + tid / G, g = tid % G, hh = kvh * G + g, nh = nkv * G;
    const bool live = tid < QT * G && tok < n;
    const int p = p0 + tok, pmax = p0 + min(n, (tb + 1) * QT) - 1;
    float qr[HD], acc[HD], m = -1e30f, l = 0.f;
#pragma unroll
    for (int d = 0; d < HD; d++) { qr[d] = live ? q[((u64)tok * nh + hh) * HD + d] * scale : 0.f; acc[d] = 0.f; }
    for (int kt = 0; kt <= pmax; kt += KT) {
        __syncthreads();
        for (int i = tid; i < KT * HD; i += NT) {
            const int kk = i / HD, d = i % HD, pos = kt + kk;
            const u64 o = ((u64)pos * nkv + kvh) * HD + d;
            Ks[kk][d] = pos <= pmax ? h2f(kx[o]) : 0.f;
            Vs[kk][d] = pos <= pmax ? h2f(vx[o]) : 0.f;
        }
        __syncthreads();
        if (!live) continue;
        const int nk = min(KT, p - kt + 1);
        if (nk <= 0) continue;
        float s[KT], mx = m;
#pragma unroll
        for (int kk = 0; kk < KT; kk++) {
            float t = 0.f;
#pragma unroll
            for (int d = 0; d < HD; d++) t += qr[d] * Ks[kk][d];
            s[kk] = t;
            if (kk < nk) mx = fmaxf(mx, t);
        }
        const float a = expf(m - mx);
        l *= a;
#pragma unroll
        for (int d = 0; d < HD; d++) acc[d] *= a;
#pragma unroll
        for (int kk = 0; kk < KT; kk++) {
            const float w = kk < nk ? expf(s[kk] - mx) : 0.f;
            l += w;
#pragma unroll
            for (int d = 0; d < HD; d++) acc[d] += w * Vs[kk][d];
        }
        m = mx;
    }
    if (!live) return;
    float M = m, L;
    if (has_sinks) M = fmaxf(M, sinks[hh]);
    const float w = expf(m - M);
    L = l * w + (has_sinks ? expf(sinks[hh] - M) : 0.f);
#pragma unroll
    for (int d = 0; d < HD; d++) out[((u64)tok * nh + hh) * HD + d] = acc[d] * w / L;
}
extern "C" __global__ void __launch_bounds__(128) kv_prefill64(const u16 *kx, const u16 *vx, const float *q, float *out, const float *sinks, int has_sinks, int nkv, int G, int p0, int n, float scale) {
    kv_prefill<64>(kx, vx, q, out, sinks, has_sinks, nkv, G, p0, n, scale);
}

// ---------------------------------------------------------------- KV device: post-RoPE KEEL decode on tensor cores
// Keys coded after RoPE (keel.rs KeelCfg::post): y = H (k_post - R_p mu), so q.k_post = (H q).(s lambda[c]) + q.(R_p mu).
// The host hands over per query head Hq*scale and the mean coefficients [A_i | B_i]*scale (q.(R_p mu) =
// sum_i A_i C_i(p) + B_i S_i(p), C/S the engine's RoPE table); the kernel never transforms or rotates a key.
// A warp takes 16 keys at a time: codes -> lambda (fp16) -> mma.m16n8k16 (M = 16 keys, K = 16 dims, N = the 8 query
// heads of the group), rows scaled by s_t; the mean term is a second mma against [C(p) | S(p)], whose rows come from one
// table read per tile and an angle-step recurrence. Online softmax per head in registers; P' = P * s_v (fp16) and
// O^T += V^T P'^T by mma with V as raw lambda (Hadamard domain: kv_reduce turns it back, adds the mean). Warps keep their
// own softmax state and are merged at the end, so a split = 4 warps x (split / 64) tiles and no block barrier in the loop.
#define KP_STR 72
__device__ __forceinline__ u16 f2h(float a) { u16 x; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(x) : "f"(a)); return x; }
__device__ __forceinline__ u32 pack_h2(u16 lo_, u16 hi_) { return (u32)lo_ | ((u32)hi_ << 16); }
__device__ __forceinline__ void mma16816(float *c, const u32 *a, const u32 *b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

template <int VB>
__device__ void kv_keelp(const u8 *__restrict__ kc, const u8 *__restrict__ vc, const u16 *__restrict__ ks, const u16 *__restrict__ vs,
                         const float *__restrict__ lam, const float *__restrict__ cosT, const float *__restrict__ sinT,
                         const float *__restrict__ stepT, const u32 *__restrict__ hqc, float *pacc, float *pm, float *pl,
                         int nkv, int nidx, int lo, int split, int part0) {
    constexpr int HD = 64, G = 8, HALF = 32, NW = 4;
    __shared__ u16 Kt[NW][16][KP_STR];
    __shared__ u16 Ct[NW][16][KP_STR];
    __shared__ u16 Vt[NW][16][KP_STR];
    __shared__ u16 Pt[NW][16][G];
    __shared__ float lk[16], lv[16], stc[16][HALF], sts[16][HALF];
    __shared__ float Mw[NW][G], Lw[NW][G], Aw[NW][HD][G];
    const int kvh = blockIdx.x % nkv, sp = blockIdx.x / nkv, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int jb = sp * split, je = min(jb + split, nidx);
    if (tid < 16) { lk[tid] = lam[tid]; lv[tid] = lam[16 + tid]; }
    for (int i = tid; i < 16 * HALF; i += 128) { stc[i / HALF][i % HALF] = stepT[i]; sts[i / HALF][i % HALF] = stepT[16 * HALF + i]; }
    // B operands for the whole split: Hq (dims x heads) and the mean coefficients, k-step by k-step
    u32 bq[4][2], bm[4][2];
    {
        const u32 *hb = hqc + (u64)(kvh * G + g) * HD;   // 128 halves per head: Hq*scale, then [A | B]*scale
#pragma unroll
        for (int k = 0; k < 4; k++) {
            bq[k][0] = hb[k * 8 + t]; bq[k][1] = hb[k * 8 + t + 4];
            bm[k][0] = hb[32 + k * 8 + t]; bm[k][1] = hb[32 + k * 8 + t + 4];
        }
    }
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    __syncthreads();
    for (int j0 = jb + w * 16; j0 < je; j0 += NW * 16) {
        const int nk = min(16, je - j0);
        // 1. this tile's key and value codes -> lambda as fp16, two lanes per key (32 dims each)
        {
            const int key = lane >> 1, hh = lane & 1, d0 = hh * 32;
            if (key < nk) {
                const u64 row = (u64)(lo + j0 + key) * nkv + kvh;
                const u8 *kp = kc + row * (HD / 2) + hh * 16;
#pragma unroll
                for (int b = 0; b < 16; b++) {
                    const u32 x = kp[b];
                    Kt[w][key][d0 + 2 * b] = f2h(lk[x & 15]);
                    Kt[w][key][d0 + 2 * b + 1] = f2h(lk[x >> 4]);
                }
                constexpr int PB = 8 / VB, VM = (1 << VB) - 1;
                const u8 *vp = vc + row * (HD / PB) + hh * (32 / PB);
#pragma unroll
                for (int b = 0; b < 32 / PB; b++) {
                    const u32 x = vp[b];
#pragma unroll
                    for (int e = 0; e < PB; e++) Vt[w][key][d0 + b * PB + e] = f2h(lv[(x >> (e * VB)) & VM]);
                }
            } else {
#pragma unroll
                for (int d = 0; d < 32; d++) { Kt[w][key][d0 + d] = 0; Vt[w][key][d0 + d] = 0; }
            }
        }
        // 2. [C(p) | S(p)] for the tile's 16 positions: one table read per pair, then rotate by j steps
        {
            const int p0 = lo + j0, i = lane;
            const float c0 = cosT[(u64)p0 * HALF + i], s0 = sinT[(u64)p0 * HALF + i];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                Ct[w][j][i] = f2h(c0 * stc[j][i] - s0 * sts[j][i]);
                Ct[w][j][HALF + i] = f2h(s0 * stc[j][i] + c0 * sts[j][i]);
            }
        }
        const bool v0 = g < nk, v8 = g + 8 < nk;
        const u64 r0 = (u64)(lo + j0 + g) * nkv + kvh, r8 = (u64)(lo + j0 + g + 8) * nkv + kvh;
        const float sk0 = v0 ? h2f(ks[r0]) : 0.f, sk8 = v8 ? h2f(ks[r8]) : 0.f;
        const float sv0 = v0 ? h2f(vs[r0]) : 0.f, sv8 = v8 ? h2f(vs[r8]) : 0.f;
        __syncwarp();
        // 3. scores: s_t * (codes . Hq) + [C|S] . [A|B]
        float sc[4] = {0.f, 0.f, 0.f, 0.f}, sm[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int col = k * 16 + 2 * t;
            u32 a[4];
            a[0] = *(const u32 *)&Kt[w][g][col];     a[1] = *(const u32 *)&Kt[w][g + 8][col];
            a[2] = *(const u32 *)&Kt[w][g][col + 8]; a[3] = *(const u32 *)&Kt[w][g + 8][col + 8];
            mma16816(sc, a, bq[k]);
            a[0] = *(const u32 *)&Ct[w][g][col];     a[1] = *(const u32 *)&Ct[w][g + 8][col];
            a[2] = *(const u32 *)&Ct[w][g][col + 8]; a[3] = *(const u32 *)&Ct[w][g + 8][col + 8];
            mma16816(sm, a, bm[k]);
        }
        float x[4];
        x[0] = v0 ? sk0 * sc[0] + sm[0] : -1e30f; x[1] = v0 ? sk0 * sc[1] + sm[1] : -1e30f;
        x[2] = v8 ? sk8 * sc[2] + sm[2] : -1e30f; x[3] = v8 ? sk8 * sc[3] + sm[3] : -1e30f;
        // 4. online softmax for heads 2t (e = 0) and 2t+1 (e = 1): the tile's keys live on lanes with the same t
        float alpha[2], pv[4];
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float mx = fmaxf(x[e], x[2 + e]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mn = fmaxf(m[e], mx);
            pv[e] = v0 ? expf(x[e] - mn) : 0.f;
            pv[2 + e] = v8 ? expf(x[2 + e] - mn) : 0.f;
            float sum = pv[e] + pv[2 + e];
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            alpha[e] = expf(m[e] - mn);
            l[e] = l[e] * alpha[e] + sum;
            m[e] = mn;
        }
        Pt[w][g][2 * t] = f2h(pv[0] * sv0);     Pt[w][g][2 * t + 1] = f2h(pv[1] * sv0);
        Pt[w][g + 8][2 * t] = f2h(pv[2] * sv8); Pt[w][g + 8][2 * t + 1] = f2h(pv[3] * sv8);
        __syncwarp();
        // 5. O^T (dims x heads) += V^T (dims x keys) . P'^T (keys x heads)
        u32 b[2];
        b[0] = pack_h2(Pt[w][2 * t][g], Pt[w][2 * t + 1][g]);
        b[1] = pack_h2(Pt[w][2 * t + 8][g], Pt[w][2 * t + 9][g]);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            const int d = mt * 16 + g;
            acc[mt][0] *= alpha[0]; acc[mt][1] *= alpha[1]; acc[mt][2] *= alpha[0]; acc[mt][3] *= alpha[1];
            u32 a[4];
            a[0] = pack_h2(Vt[w][2 * t][d], Vt[w][2 * t + 1][d]);
            a[1] = pack_h2(Vt[w][2 * t][d + 8], Vt[w][2 * t + 1][d + 8]);
            a[2] = pack_h2(Vt[w][2 * t + 8][d], Vt[w][2 * t + 9][d]);
            a[3] = pack_h2(Vt[w][2 * t + 8][d + 8], Vt[w][2 * t + 9][d + 8]);
            mma16816(acc[mt], a, b);
        }
        __syncwarp();
    }
    // merge the 4 warps' softmax states into one partial per head
    if (g == 0) { Mw[w][2 * t] = m[0]; Mw[w][2 * t + 1] = m[1]; Lw[w][2 * t] = l[0]; Lw[w][2 * t + 1] = l[1]; }
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        const int d = mt * 16 + g;
        Aw[w][d][2 * t] = acc[mt][0]; Aw[w][d][2 * t + 1] = acc[mt][1];
        Aw[w][d + 8][2 * t] = acc[mt][2]; Aw[w][d + 8][2 * t + 1] = acc[mt][3];
    }
    __syncthreads();
    const int nh = nkv * G, part = part0 + sp;
    for (int i = tid; i < HD * G; i += 128) {
        const int d = i / G, h = i % G;
        float M = -1e30f;
#pragma unroll
        for (int q = 0; q < NW; q++) M = fmaxf(M, Mw[q][h]);
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < NW; q++) a += Aw[q][d][h] * expf(Mw[q][h] - M);
        pacc[((u64)part * nh + kvh * G + h) * HD + d] = a;
        if (d == 0) {
            float L = 0.f;
#pragma unroll
            for (int q = 0; q < NW; q++) L += Lw[q][h] * expf(Mw[q][h] - M);
            pm[(u64)part * nh + kvh * G + h] = M;
            pl[(u64)part * nh + kvh * G + h] = L;
        }
    }
}
#define KVP_ARGS const u8 *kc, const u8 *vc, const u16 *ks, const u16 *vs, const float *lam, const float *cosT, const float *sinT, const float *stepT, const u32 *hqc, float *pacc, float *pm, float *pl, int nkv, int nidx, int lo, int split, int part0
#define KVP_PASS kc, vc, ks, vs, lam, cosT, sinT, stepT, hqc, pacc, pm, pl, nkv, nidx, lo, split, part0
extern "C" __global__ void __launch_bounds__(128) kv_keelp64_v2(KVP_ARGS) { kv_keelp<2>(KVP_PASS); }
extern "C" __global__ void __launch_bounds__(128) kv_keelp64_v4(KVP_ARGS) { kv_keelp<4>(KVP_PASS); }

// ---------------------------------------------------------------- layer-major rebuild (rebuild.rs)
// The whole prompt stays in VRAM and the model is walked one layer at a time: every matrix product is an fp16 tensor-core
// GEMM with fp32 accumulation (activations rounded to fp16; weights decoded to fp16 once per layer, or per expert with the
// MXFP4 block scale folded in), attention is flash attention over the layer's fp16 K/V with the learned sinks, and the
// experts run one at a time over all the tokens routed to them (ascending expert id, as the CPU engine sums them).
__device__ __forceinline__ u32 rb_saddr(const void *p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
// 16 bytes global -> shared, asynchronously; bytes = 0 fills zeros (rows past the end)
__device__ __forceinline__ void rb_cp16(void *s, const void *g, int bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(rb_saddr(s)), "l"(g), "r"(bytes) : "memory");
#endif
}
// 4 bytes global -> shared, asynchronously (bytes = 0: zeros)
__device__ __forceinline__ void rb_cp4(void *s, const void *g, int bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(rb_saddr(s)), "l"(g), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void rb_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void rb_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void rb_ldsm4(u32 *r, const void *s) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(rb_saddr(s)) : "memory");
#endif
}
__device__ __forceinline__ void rb_ldsm4t(u32 *r, const void *s) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(rb_saddr(s)) : "memory");
#endif
}

// ---------------------------------------------------------------- KV device: KEEL-B decode (post-RoPE keys), v2
// Block = 8 warps = the 8 KV heads of one split of the coded range (gpt-oss: nkv = 8, G = 8). Each warp walks its split in
// 16-key tiles through a KB_NS-stage cp.async ring in shared memory (codes, scales and the tile's RoPE anchor row), so the
// loads run ahead without holding registers. Scores are computed transposed, S^T (heads x keys) = [Hq | A,B] (8 heads,
// padded to 16 rows) . [codes | C(p),S(p)]^T: the accumulator layout of S^T is the B-operand layout of P'^T, so P never
// goes through shared memory. Key operands come from one 256-entry LUT read per code byte (two levels as fp16x2), value
// operands (V^T, dims x keys) from a LUT indexed by the two keys' codes. The mean-term rows C(p0 + j), S(p0 + j) are the
// tile's anchor row rotated by j angle steps in registers. Partials as kv_keelp's (Hadamard domain), merged by kv_reduce.
#define KB_NS 3
template <int VB>
struct KbStage {
    u8 k[16][32];
    u8 v[16][64 * VB / 8];
    u32 sk[16];
    u32 sv[16];
    float c[32];
    float s[32];
};
template <int VB>
__device__ void kv_keelb(const u8 *__restrict__ kc, const u8 *__restrict__ vc, const u16 *__restrict__ ks, const u16 *__restrict__ vs,
                         const float *__restrict__ lam, const float *__restrict__ cosT, const float *__restrict__ sinT,
                         const float *__restrict__ stepT, const u32 *__restrict__ hqc, float *pacc, float *pm, float *pl,
                         int nkv, int nidx, int lo, int split, int part0) {
#if __CUDA_ARCH__ >= 800
    constexpr int HD = 64, G = 8, HALF = 32, VROW = HD * VB / 8;
    __shared__ __align__(16) KbStage<VB> stg[8][KB_NS];
    __shared__ u32 lutk[256];
    __shared__ u32 lutv[VB == 2 ? 16 : 256];
    const int tid = threadIdx.x, lane = tid & 31, kvh = tid >> 5, g = lane >> 2, t = lane & 3;
    const int jb = blockIdx.x * split, je = min(jb + split, nidx);
    lutk[tid] = pack_h2(f2h(lam[tid & 15]), f2h(lam[tid >> 4]));
    if (VB == 2) { if (tid < 16) lutv[tid] = pack_h2(f2h(lam[16 + (tid & 3)]), f2h(lam[16 + (tid >> 2)])); }
    else lutv[tid] = pack_h2(f2h(lam[16 + (tid & 15)]), f2h(lam[16 + (tid >> 4)]));
    // frequencies of this lane's mean-term operand columns, and their angle steps for keys g and g + 8 of a tile
    int fi[8];
#pragma unroll
    for (int f = 0; f < 8; f++) fi[f] = 2 * t + (f & 1) + 8 * ((f >> 1) & 1) + 16 * (f >> 2);
    float stc[2][8], sts[2][8];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int f = 0; f < 8; f++) { stc[r][f] = stepT[(g + 8 * r) * HALF + fi[f]]; sts[r][f] = stepT[16 * HALF + (g + 8 * r) * HALF + fi[f]]; }
    // A operands (rows = heads g; rows g + 8 are padding): H q * scale and the mean coefficients [A | B] * scale
    u32 aq[4][2], am[4][2];
    {
        const u32 *hb = hqc + (u64)(kvh * G + g) * HD;
#pragma unroll
        for (int k = 0; k < 4; k++) { aq[k][0] = hb[k * 8 + t]; aq[k][1] = hb[k * 8 + t + 4]; am[k][0] = hb[32 + k * 8 + t]; am[k][1] = hb[32 + k * 8 + t + 4]; }
    }
    __syncthreads();
    KbStage<VB> *my = stg[kvh];
    const int ntile = je > jb ? (je - jb + 15) / 16 : 0;
    auto issue = [&](int i) {
        KbStage<VB> &S = my[i % KB_NS];
        const int j0 = jb + i * 16, p0 = lo + j0;
        {   // keys: 16 rows x 32 bytes
            const int key = lane >> 1, h = lane & 1, ok = j0 + key < je;
            const u64 row = (u64)(ok ? p0 + key : p0) * nkv + kvh;
            rb_cp16(&S.k[key][h * 16], kc + row * 32 + h * 16, ok ? 16 : 0);
        }
        if (VB == 2) {
            if (lane < 16) { const int ok = j0 + lane < je; const u64 row = (u64)(ok ? p0 + lane : p0) * nkv + kvh; rb_cp16(&S.v[lane][0], vc + row * VROW, ok ? 16 : 0); }
        } else {
            const int key = lane >> 1, h = lane & 1, ok = j0 + key < je;
            const u64 row = (u64)(ok ? p0 + key : p0) * nkv + kvh;
            rb_cp16(&S.v[key][h * 16], vc + row * VROW + h * 16, ok ? 16 : 0);
        }
        {   // scales: the 4-byte word holding this head's fp16 scale
            const int key = lane & 15, ok = j0 + key < je;
            const u64 e = ((u64)(ok ? p0 + key : p0) * nkv + kvh) & ~(u64)1;
            const u16 *src = lane < 16 ? ks + e : vs + e;
            rb_cp4(lane < 16 ? (void *)&S.sk[key] : (void *)&S.sv[key], src, ok ? 4 : 0);
        }
        if (lane < 16) {   // RoPE anchor: cos / sin rows of the tile's first position
            const int h = lane & 7;
            rb_cp16(lane < 8 ? &S.c[h * 4] : &S.s[h * 4], (lane < 8 ? cosT : sinT) + (u64)p0 * HALF + h * 4, 16);
        }
    };
    const float NEG = -1e30f;
    float m = NEG, l = 0.f, acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int sh16 = (kvh & 1) * 16;
#pragma unroll
    for (int i = 0; i < KB_NS - 1; i++) { if (i < ntile) issue(i); rb_commit(); }
    for (int i = 0; i < ntile; i++) {
        if (i + KB_NS - 1 < ntile) issue(i + KB_NS - 1);
        rb_commit();
        rb_wait<KB_NS - 1>();
        __syncwarp();
        const KbStage<VB> &S = my[i % KB_NS];
        const int nk = min(16, je - (jb + i * 16));
        // scores S^T: n-tile nt = keys nt*8 .. nt*8+7; this lane supplies key nt*8 + g
        float sc[2][4], smn[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
            smn[nt][0] = smn[nt][1] = smn[nt][2] = smn[nt][3] = 0.f;
            const int key = nt * 8 + g;
            const uint4 k0 = *(const uint4 *)&S.k[key][0], k1 = *(const uint4 *)&S.k[key][16];
            const u32 kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            // this key's mean-term rows: anchor (p0) rotated by key steps
            u32 cs2[8];
#pragma unroll
            for (int f = 0; f < 8; f += 2) {
                const float c0a = S.c[fi[f]], s0a = S.s[fi[f]], c0b = S.c[fi[f + 1]], s0b = S.s[fi[f + 1]];
                const float ca = c0a * stc[nt][f] - s0a * sts[nt][f], sa = s0a * stc[nt][f] + c0a * sts[nt][f];
                const float cb = c0b * stc[nt][f + 1] - s0b * sts[nt][f + 1], sb = s0b * stc[nt][f + 1] + c0b * sts[nt][f + 1];
                cs2[f >> 1] = pack_h2(f2h(ca), f2h(cb));
                cs2[4 + (f >> 1)] = pack_h2(f2h(sa), f2h(sb));
            }
            const int sh = 8 * t;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const u32 bk[2] = {lutk[(kw[2 * k] >> sh) & 255u], lutk[(kw[2 * k + 1] >> sh) & 255u]};
                const u32 a[4] = {aq[k][0], 0u, aq[k][1], 0u};
                mma16816(sc[nt], a, bk);
                // columns 16k..16k+15: k < 2 -> C of frequencies 16k + (2t, 2t+1, 2t+8, 2t+9); k >= 2 -> S of the same
                const u32 bm[2] = {k < 2 ? cs2[2 * k] : cs2[4 + 2 * (k - 2)], k < 2 ? cs2[2 * k + 1] : cs2[4 + 2 * (k - 2) + 1]};
                const u32 a2[4] = {am[k][0], 0u, am[k][1], 0u};
                mma16816(smn[nt], a2, bm);
            }
        }
        // this lane's scores: head g, keys nt*8 + 2t + e
        float x[2][2];
        float mx = m;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = nt * 8 + 2 * t + e;
                const float skv = h2f((u16)(S.sk[key] >> sh16));
                x[nt][e] = key < nk ? skv * sc[nt][e] + smn[nt][e] : NEG;
                mx = fmaxf(mx, x[nt][e]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float p[2][2], sum = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) { p[nt][e] = nt * 8 + 2 * t + e < nk ? __expf(x[nt][e] - mx) : 0.f; sum += p[nt][e]; }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float alpha = __expf(m - mx);
        l = l * alpha + sum;
        m = mx;
        // P'^T (keys x heads) as the B operand: P * s_v, keys 2t, 2t+1 (n-tile 0) and 8+2t, 9+2t (n-tile 1) of head g
        u32 bp[2];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int k0 = nt * 8 + 2 * t;
            bp[nt] = pack_h2(f2h(p[nt][0] * h2f((u16)(S.sv[k0] >> sh16))), f2h(p[nt][1] * h2f((u16)(S.sv[k0 + 1] >> sh16))));
        }
        // the accumulator columns are heads 2t, 2t+1: their rescale factors live on lanes 4 * head
        const float al0 = __shfl_sync(0xffffffffu, alpha, 8 * t), al1 = __shfl_sync(0xffffffffu, alpha, 8 * t + 4);
        // V^T rows (dims 16mt + g, + 8) for keys 2t, 2t+1, 2t+8, 2t+9
        const int kk[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
        constexpr int VW = VROW / 4;
        u32 vw[4][VW];
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int c = 0; c < VW / 4; c++) {
                const uint4 v0 = *(const uint4 *)&S.v[kk[q]][16 * c];
                vw[q][4 * c] = v0.x; vw[q][4 * c + 1] = v0.y; vw[q][4 * c + 2] = v0.z; vw[q][4 * c + 3] = v0.w;
            }
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            u32 a[4];
            if (VB == 2) {
                const int sh = 8 * (g >> 2) + 2 * (g & 3);
                // a[0]: keys 2t, 2t+1 at dim 16mt+g; a[1]: dim +8; a[2], a[3]: keys 2t+8, 2t+9
                a[0] = lutv[((vw[0][mt] >> sh) & 3u) | (((vw[1][mt] >> sh) & 3u) << 2)];
                a[1] = lutv[((vw[0][mt] >> (sh + 16)) & 3u) | (((vw[1][mt] >> (sh + 16)) & 3u) << 2)];
                a[2] = lutv[((vw[2][mt] >> sh) & 3u) | (((vw[3][mt] >> sh) & 3u) << 2)];
                a[3] = lutv[((vw[2][mt] >> (sh + 16)) & 3u) | (((vw[3][mt] >> (sh + 16)) & 3u) << 2)];
            } else {
                const int sh = 4 * g, w0 = (2 * mt) % VW, w1 = (2 * mt + 1) % VW;
                a[0] = lutv[((vw[0][w0] >> sh) & 15u) | (((vw[1][w0] >> sh) & 15u) << 4)];
                a[1] = lutv[((vw[0][w1] >> sh) & 15u) | (((vw[1][w1] >> sh) & 15u) << 4)];
                a[2] = lutv[((vw[2][w0] >> sh) & 15u) | (((vw[3][w0] >> sh) & 15u) << 4)];
                a[3] = lutv[((vw[2][w1] >> sh) & 15u) | (((vw[3][w1] >> sh) & 15u) << 4)];
            }
            acc[mt][0] *= al0; acc[mt][1] *= al1; acc[mt][2] *= al0; acc[mt][3] *= al1;
            mma16816(acc[mt], a, bp);
        }
        __syncwarp();
    }
    const int nh = nkv * G, part = part0 + blockIdx.x;
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        const int d = mt * 16 + g;
        pacc[((u64)part * nh + kvh * G + 2 * t) * HD + d] = acc[mt][0];
        pacc[((u64)part * nh + kvh * G + 2 * t + 1) * HD + d] = acc[mt][1];
        pacc[((u64)part * nh + kvh * G + 2 * t) * HD + d + 8] = acc[mt][2];
        pacc[((u64)part * nh + kvh * G + 2 * t + 1) * HD + d + 8] = acc[mt][3];
    }
    if (t == 0) { pm[(u64)part * nh + kvh * G + g] = m; pl[(u64)part * nh + kvh * G + g] = l; }
#else
    __trap();
#endif
}
extern "C" __global__ void __launch_bounds__(256, 2) kv_keelb64_v2(KVP_ARGS) { kv_keelb<2>(KVP_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) kv_keelb64_v4(KVP_ARGS) { kv_keelb<4>(KVP_PASS); }

// C (M x N) = A (M x K fp16; row r is A[arow ? arow[r] : r]) . B^T (B: N x K fp16) + bias, fp32 accumulation.
// Block tile 128 x 128 x 32 (8 warps of 64 x 32, two cp.async stages). Epilogue by `mode`:
//   0: C[r][c] = v        1: C[r][c] += v
//   2: gpt-oss gate / up: columns (2j, 2j+1) -> H[r][j] = (clamp(up) + 1) * gate * sigmoid(al * gate), gate <= lim (fp16)
//   3: C[crow[r]][c] += cw[r] * v (an expert's output into the residual stream; one token per row)
// Needs K % 32 == 0, N % 8 == 0, lda and ldb % 8 == 0.
#define HG_M 128
#define HG_N 128
#define HG_K 32
#define HG_S 40
// The GEMM epilogue for an element pair (row r, columns c, c+1), shared by every GEMM kernel so that all of them give the
// same bits (explicit rounding: no contraction differences between kernels)
__device__ __forceinline__ void hg_out(int mode, float v0, float v1, const float *__restrict__ bias, int c, float *C, int ldc, int r, const int *__restrict__ crow,
                                       const float *__restrict__ cw, u16 *H, int ldh, float lim, float al) {
    if (bias) { v0 = __fadd_rn(v0, bias[c]); v1 = __fadd_rn(v1, bias[c + 1]); }
    if (mode == 2) {
        const float gt = fminf(v0, lim), up = fminf(fmaxf(v1, -lim), lim);
        H[(u64)r * ldh + (c >> 1)] = f2h(__fmul_rn(__fadd_rn(up, 1.0f), __fdiv_rn(gt, __fadd_rn(1.0f, expf(__fmul_rn(-al, gt))))));
    } else {
        float *p = C + (u64)(mode == 3 ? crow[r] : r) * ldc + c;
        if (mode == 0) { p[0] = v0; p[1] = v1; }
        else if (mode == 1) { p[0] = __fadd_rn(p[0], v0); p[1] = __fadd_rn(p[1], v1); }
        else { const float wr = cw[r]; p[0] = __fmaf_rn(wr, v0, p[0]); p[1] = __fmaf_rn(wr, v1, p[1]); }
    }
}

// MXFP4 / MXF2 matrix (the vault's sub-blob) row access, as mx_dequant reads it: packed nibble words and block exponents
struct MxR { const u32 *w; const u8 *e; const u8 *pk; u32 desc; int mx2; };
__device__ __forceinline__ MxR mx_row(const u8 *sub, int rows, int cols, int row) {
    MxR r;
    const int nb = cols / 32;
    r.mx2 = sub[3] == '2';
    if (r.mx2) {
        const u32 pb = *(const u32 *)(sub + 12), boff = *(const u32 *)(sub + 20);
        r.desc = ((const u32 *)(sub + 24))[row];
        r.pk = sub + 24 + 4 * (u64)rows + (u64)row * pb;
        r.e = sub + 24 + 4 * (u64)rows + (u64)rows * pb + (u64)(r.desc & 0x7fffffffu) * nb;
        r.w = (const u32 *)(sub + boff + (u64)row * nb * 16);
    } else {
        r.desc = 0;
        r.pk = sub;
        r.e = sub + 12 + (u64)row * nb;
        r.w = (const u32 *)(sub + 12 + (u64)rows * nb + (u64)row * nb * 16);
    }
    return r;
}
__device__ __forceinline__ int mx_e8(const MxR &r, int bi) {
    return r.mx2 ? ((r.desc >> 31) ? (int)r.e[bi] : (int)(r.desc & 255u) + ((r.pk[bi >> 2] >> ((bi & 3) * 2)) & 3)) : (int)r.e[bi];
}
// two adjacent weights (one byte of nibbles) -> fp16x2, exactly as mx_dequant: f2h(lut[nibble] * 2^(e8 - 127))
__device__ __forceinline__ u32 mx_pair(u32 byte, float sc, const float *lut) {
    return pack_h2(f2h(__fmul_rn(lut[byte & 15u], sc)), f2h(__fmul_rn(lut[(byte >> 4) & 15u], sc)));
}
#define MXF4_LUT {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f}

// NVF4 / F8E4 headers (see the NVFP4 section at the end)
__device__ __forceinline__ float e4m3f(u32 b) {
    const u32 e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0u) v = ldexpf((float)m, -9);
    else if (e == 15u && m == 7u) v = __int_as_float(0x7fc00000);
    else v = ldexpf((float)(8u + m), (int)e - 10);
    return (b & 0x80u) ? -v : v;
}
__constant__ float NV_FP4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
struct NvH { const u8 *c; const u8 *s; int scols; float g; int kind; };
__device__ __forceinline__ NvH nv_hdr(const u8 *sub) {
    NvH h;
    const u32 rows = ld4(sub + 4), cols = ld4(sub + 8), graw = ld4(sub + 24);
    h.kind = sub[12];
    h.g = sub[13] ? __uint_as_float((graw & 0xffffu) << 16) : __uint_as_float(graw);
    h.scols = (int)ld4(sub + 20);
    h.c = sub + 32;
    h.s = sub + 32 + (u64)rows * (cols / 2);
    return h;
}
__device__ __forceinline__ float nv_g(const NvH &h, float v) { return h.kind ? __fdiv_rn(v, h.g) : __fmul_rn(v, h.g); }
struct F8H { const u8 *c; const u8 *s; int mode, sbf; };
__device__ __forceinline__ F8H f8_hdr(const u8 *sub) {
    F8H h;
    const u32 rows = ld4(sub + 4);
    h.mode = sub[12];
    h.sbf = sub[13];
    const u32 w = h.sbf ? 2u : 4u, n = h.mode == 0 ? 0u : h.mode == 1 ? 1u : rows;
    h.s = sub + 16;
    h.c = sub + 16 + ((n * w + 3u) & ~3u);
    return h;
}
__device__ __forceinline__ float f8_scale(const F8H &h, int r) {
    if (h.mode == 0) return 1.0f;
    const int i = h.mode == 1 ? 0 : r;
    return h.sbf ? __uint_as_float((u32)(h.s[2 * i] | (h.s[2 * i + 1] << 8)) << 16) : __uint_as_float(ld4(h.s + 4 * i));
}

// MX = 1: B is an MXFP4 / MXF2 sub-blob (N rows x K), decoded into the B tile (one 32-weight block per row and k-tile);
// the fp16 values are mx_dequant's, so the products are hgemm-on-mx_dequant's bit for bit.
template <int MX>
__device__ __forceinline__ void hg_body(const u16 *__restrict__ A, int lda, const int *__restrict__ arow, const void *__restrict__ Bv, int ldb,
                                        int M, int N, int K, float *C, int ldc, const float *__restrict__ bias, int mode,
                                        const int *__restrict__ crow, const float *__restrict__ cw, u16 *H, int ldh, float lim, float al) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) u16 As[2][HG_M * HG_S];
    __shared__ __align__(16) u16 Bs[2][HG_N * HG_S];
    __shared__ float mlut[16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * HG_M, n0 = blockIdx.y * HG_N;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const u16 *B = (const u16 *)Bv;
    const u16 *ag[2], *bg[2];
    int ab[2], bb[2], so[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = tid + i * 256, r = c >> 2, kc = (c & 3) * 8;
        const int gm = m0 + r, gn = n0 + r;
        const int src = gm < M ? (arow ? arow[gm] : gm) : 0;
        ag[i] = A + (u64)src * lda + kc;
        ab[i] = gm < M ? 16 : 0;
        bg[i] = MX ? nullptr : B + (u64)(gn < N ? gn : 0) * ldb + kc;
        bb[i] = gn < N ? 16 : 0;
        so[i] = r * HG_S + kc;
    }
    // MX: thread = (B row tid / 2, half of the 32-weight block); MX = 2 (NVF4): the half is one 16-weight block
    const int mrow = tid >> 1, mh = tid & 1, mgn = n0 + mrow;
    MxR mr;
    NvH nh;
    const u32 *nw = nullptr;
    const u8 *ns = nullptr;
    u32 mw0 = 0, mw1 = 0;
    float msc = 0.f;
    if (MX) {
        if (tid < 16) { const float F[16] = MXF4_LUT; mlut[tid] = F[tid]; }
        if (MX == 2) {
            nh = nv_hdr((const u8 *)Bv);
            if (mgn < N) { nw = (const u32 *)(nh.c + (u64)mgn * (K >> 1)); ns = nh.s + (u64)mgn * nh.scols; }
        } else if (mgn < N) mr = mx_row((const u8 *)Bv, N, K, mgn);
    }
    auto mx_load = [&](int kt) {
        if (mgn < N) {
            if (MX == 2) { mw0 = nw[kt * 4 + mh * 2]; mw1 = nw[kt * 4 + mh * 2 + 1]; msc = e4m3f(ns[kt * 2 + mh]); }
            else { mw0 = mr.w[kt * 4 + mh * 2]; mw1 = mr.w[kt * 4 + mh * 2 + 1]; msc = ldexpf(1.0f, mx_e8(mr, kt) - 127); }
        }
    };
    auto mx_store = [&](u16 *bs) {
        uint4 q0, q1;
        if (mgn < N) {
            q0.x = mx_pair(mw0 & 255u, msc, mlut); q0.y = mx_pair((mw0 >> 8) & 255u, msc, mlut); q0.z = mx_pair((mw0 >> 16) & 255u, msc, mlut); q0.w = mx_pair(mw0 >> 24, msc, mlut);
            q1.x = mx_pair(mw1 & 255u, msc, mlut); q1.y = mx_pair((mw1 >> 8) & 255u, msc, mlut); q1.z = mx_pair((mw1 >> 16) & 255u, msc, mlut); q1.w = mx_pair(mw1 >> 24, msc, mlut);
        } else {
            q0.x = q0.y = q0.z = q0.w = 0u; q1 = q0;
        }
        *(uint4 *)(bs + mrow * HG_S + mh * 16) = q0;
        *(uint4 *)(bs + mrow * HG_S + mh * 16 + 8) = q1;
    };
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    const int nk = K / HG_K;
#pragma unroll
    for (int i = 0; i < 2; i++) { rb_cp16(&As[0][so[i]], ag[i], ab[i]); if (!MX) rb_cp16(&Bs[0][so[i]], bg[i], bb[i]); }
    rb_commit();
    if (MX) {
        __syncthreads();   // mlut
        mx_load(0);
        mx_store(Bs[0]);
    }
    for (int kt = 0; kt < nk; kt++) {
        const int st = kt & 1;
        if (kt + 1 < nk) {
            const int ko = (kt + 1) * HG_K;
#pragma unroll
            for (int i = 0; i < 2; i++) { rb_cp16(&As[st ^ 1][so[i]], ag[i] + ko, ab[i]); if (!MX) rb_cp16(&Bs[st ^ 1][so[i]], bg[i] + ko, bb[i]); }
            if (MX) mx_load(kt + 1);
        }
        rb_commit();
        rb_wait<1>();
        __syncthreads();
        const u16 *as = As[st], *bs = Bs[st];
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            u32 af[4][4], bf2[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; mi++) rb_ldsm4(af[mi], as + (wm + mi * 16 + (lane & 15)) * HG_S + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                u32 r[4];
                rb_ldsm4(r, bs + (wn + nj * 16 + (lane & 7) + ((lane >> 4) << 3)) * HG_S + ks * 16 + ((lane >> 3) & 1) * 8);
                bf2[2 * nj][0] = r[0]; bf2[2 * nj][1] = r[1]; bf2[2 * nj + 1][0] = r[2]; bf2[2 * nj + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) mma16816(acc[mi][ni], af[mi], bf2[ni]);
        }
        __syncthreads();
        if (MX && kt + 1 < nk) mx_store(Bs[st ^ 1]);
    }
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int r = m0 + wm + mi * 16 + g + hf * 8;
            if (r < M) {
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    const int c = n0 + wn + ni * 8 + 2 * t;
                    if (c < N) {
                        float v0 = acc[mi][ni][2 * hf], v1 = acc[mi][ni][2 * hf + 1];
                        if (MX == 2) { v0 = nv_g(nh, v0); v1 = nv_g(nh, v1); }
                        hg_out(mode, v0, v1, bias, c, C, ldc, r, crow, cw, H, ldh, lim, al);
                    }
                }
            }
        }
#else
    __trap();
#endif
}
#define HG_ARGS const u16 *A, int lda, const int *arow, const void *B, int ldb, int M, int N, int K, float *C, int ldc, const float *bias, int mode, const int *crow, const float *cw, u16 *H, int ldh, float lim, float al
#define HG_PASS A, lda, arow, B, ldb, M, N, K, C, ldc, bias, mode, crow, cw, H, ldh, lim, al
extern "C" __global__ void __launch_bounds__(256) hgemm(HG_ARGS) { hg_body<0>(HG_PASS); }
extern "C" __global__ void __launch_bounds__(256) hgemm_mx(HG_ARGS) { hg_body<1>(HG_PASS); }
extern "C" __global__ void __launch_bounds__(256) hgemm_nv(HG_ARGS) { hg_body<2>(HG_PASS); }

// The same products for M <= 16 rows (decode): a warp per 8 output columns walks all of K in k16 steps from 0, the
// order hgemm accumulates each element in (fragments straight from global memory); same epilogue, same bits.
template <int MX>
__device__ __forceinline__ void hv_body(HG_ARGS) {
#if __CUDA_ARCH__ >= 800
    __shared__ float mlut[16];
    if (MX && threadIdx.x < 16) { const float F[16] = MXF4_LUT; mlut[threadIdx.x] = F[threadIdx.x]; }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 4 + w) * 8;
    if (n0 >= N) return;
    const int nb = n0 + g;
    const u16 *a0 = g < M ? A + (u64)(arow ? arow[g] : g) * lda : nullptr;
    const u16 *a1 = g + 8 < M ? A + (u64)(arow ? arow[g + 8] : g + 8) * lda : nullptr;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    NvH nh;
    if (MX == 2) {
        // NVF4: the 32 weights of k-block kb are FP8 blocks 2kb (words 0, 1) and 2kb + 1 (words 2, 3)
        nh = nv_hdr((const u8 *)B);
        const u32 *cwd = (const u32 *)(nh.c + (u64)nb * (K >> 1));
        const u8 *sr = nh.s + (u64)nb * nh.scols;
        const int sh = 8 * t;
#pragma unroll 2
        for (int kb = 0; kb < K / 32; kb++) {
            const u32 w0 = cwd[kb * 4], w1 = cwd[kb * 4 + 1], w2 = cwd[kb * 4 + 2], w3 = cwd[kb * 4 + 3];
            const float s0 = e4m3f(sr[2 * kb]), s1 = e4m3f(sr[2 * kb + 1]);
            const int k = kb * 32 + 2 * t;
            u32 af[4], bf[2];
            af[0] = a0 ? *(const u32 *)(a0 + k) : 0u; af[1] = a1 ? *(const u32 *)(a1 + k) : 0u;
            af[2] = a0 ? *(const u32 *)(a0 + k + 8) : 0u; af[3] = a1 ? *(const u32 *)(a1 + k + 8) : 0u;
            bf[0] = mx_pair((w0 >> sh) & 255u, s0, mlut); bf[1] = mx_pair((w1 >> sh) & 255u, s0, mlut);
            mma16816(acc, af, bf);
            af[0] = a0 ? *(const u32 *)(a0 + k + 16) : 0u; af[1] = a1 ? *(const u32 *)(a1 + k + 16) : 0u;
            af[2] = a0 ? *(const u32 *)(a0 + k + 24) : 0u; af[3] = a1 ? *(const u32 *)(a1 + k + 24) : 0u;
            bf[0] = mx_pair((w2 >> sh) & 255u, s1, mlut); bf[1] = mx_pair((w3 >> sh) & 255u, s1, mlut);
            mma16816(acc, af, bf);
        }
        acc[0] = nv_g(nh, acc[0]); acc[1] = nv_g(nh, acc[1]); acc[2] = nv_g(nh, acc[2]); acc[3] = nv_g(nh, acc[3]);
    } else if (MX) {
        const MxR R = mx_row((const u8 *)B, N, K, nb);
        const int sh = 8 * t;
#pragma unroll 2
        for (int kb = 0; kb < K / 32; kb++) {
            const u32 w0 = R.w[kb * 4], w1 = R.w[kb * 4 + 1], w2 = R.w[kb * 4 + 2], w3 = R.w[kb * 4 + 3];
            const float sc = ldexpf(1.0f, mx_e8(R, kb) - 127);
            const int k = kb * 32 + 2 * t;
            u32 af[4], bf[2];
            af[0] = a0 ? *(const u32 *)(a0 + k) : 0u; af[1] = a1 ? *(const u32 *)(a1 + k) : 0u;
            af[2] = a0 ? *(const u32 *)(a0 + k + 8) : 0u; af[3] = a1 ? *(const u32 *)(a1 + k + 8) : 0u;
            bf[0] = mx_pair((w0 >> sh) & 255u, sc, mlut); bf[1] = mx_pair((w1 >> sh) & 255u, sc, mlut);
            mma16816(acc, af, bf);
            af[0] = a0 ? *(const u32 *)(a0 + k + 16) : 0u; af[1] = a1 ? *(const u32 *)(a1 + k + 16) : 0u;
            af[2] = a0 ? *(const u32 *)(a0 + k + 24) : 0u; af[3] = a1 ? *(const u32 *)(a1 + k + 24) : 0u;
            bf[0] = mx_pair((w2 >> sh) & 255u, sc, mlut); bf[1] = mx_pair((w3 >> sh) & 255u, sc, mlut);
            mma16816(acc, af, bf);
        }
    } else {
        const u16 *b = (const u16 *)B + (u64)nb * ldb;
#pragma unroll 8
        for (int k = 2 * t; k < K; k += 16) {
            u32 af[4], bf[2];
            bf[0] = *(const u32 *)(b + k); bf[1] = *(const u32 *)(b + k + 8);
            af[0] = a0 ? *(const u32 *)(a0 + k) : 0u; af[1] = a1 ? *(const u32 *)(a1 + k) : 0u;
            af[2] = a0 ? *(const u32 *)(a0 + k + 8) : 0u; af[3] = a1 ? *(const u32 *)(a1 + k + 8) : 0u;
            mma16816(acc, af, bf);
        }
    }
    const int c = n0 + 2 * t;
    if (g < M) hg_out(mode, acc[0], acc[1], bias, c, C, ldc, g, crow, cw, H, ldh, lim, al);
    if (g + 8 < M) hg_out(mode, acc[2], acc[3], bias, c, C, ldc, g + 8, crow, cw, H, ldh, lim, al);
#else
    __trap();
#endif
}
extern "C" __global__ void __launch_bounds__(128) hgemv(HG_ARGS) { hv_body<0>(HG_PASS); }
extern "C" __global__ void __launch_bounds__(128) hgemv_mx(HG_ARGS) { hv_body<1>(HG_PASS); }
extern "C" __global__ void __launch_bounds__(128) hgemv_nv(HG_ARGS) { hv_body<2>(HG_PASS); }

// Causal attention over a layer's K / V (fp16 [T][nkv][64]) on tensor cores (flash attention): a block = 16 query
// positions x one KV head; warp w = query head kvh * 8 + w (the GQA group of 8 shares each K / V tile); keys in tiles of 64
// through two cp.async stages; online softmax in base 2 (sl2 = scale * log2 e). window > 0: keys (p - window, p] only.
// The keys are cut at fixed absolute 512-key segments (FA_SEG tiles): each segment's softmax state starts fresh, and the
// segments are merged in ascending order into a state that starts from the learned sink. A token's result depends only
// on its own row, so prefill (fa_prefill: segments walked in turn inside the block) and decode (fa_part: one block per
// segment, fa_merge: the same merge in a second kernel) give the same bits. All state arithmetic is explicitly rounded.
#define FA_S 72
#define FA_SEG 8
#define FA_LOG2E 1.4426950408889634f
__device__ __forceinline__ void fa_kv(u16 *Kn, u16 *Vn, const u16 *__restrict__ Kx, const u16 *__restrict__ Vx, int j, int T, int nkv, int kvh, int tid) {
    for (int c = tid; c < 64 * 8; c += 256) {
        const int r = c >> 3, ch = (c & 7) * 8, key = j * 64 + r;
        const bool ok = key < T;
        const u64 src = ((u64)(ok ? key : 0) * nkv + kvh) * 64 + ch;
        rb_cp16(Kn + r * FA_S + ch, Kx + src, ok ? 16 : 0);
        rb_cp16(Vn + r * FA_S + ch, Vx + src, ok ? 16 : 0);
    }
}
// Q (and its fp16 remainder when SP) of the warp's head for the block's 16 rows (local rows lr0.., < nq) -> fragments
template <bool SP>
__device__ __forceinline__ void fa_q(u16 *stage, const u16 *__restrict__ Q, const u16 *__restrict__ Ql, int lr0, int nq, int nh, int kvh, int tid, int w, int lane, u32 (&qf)[4][4], u32 (&qfl)[4][4]) {
    for (int c = tid; c < 128 * 8; c += 256) {
        const int row = c >> 3, ch = (c & 7) * 8, r = row & 15, hw = row >> 4, lp = lr0 + r;
        const bool ok = lp < nq;
        rb_cp16(stage + row * FA_S + ch, Q + ((u64)(ok ? lp : 0) * nh + kvh * 8 + hw) * 64 + ch, ok ? 16 : 0);
    }
    rb_commit();
    rb_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ks++) rb_ldsm4(qf[ks], stage + (w * 16 + (lane & 15)) * FA_S + ks * 16 + (lane >> 4) * 8);
    __syncthreads();
    if (SP) {
        for (int c = tid; c < 128 * 8; c += 256) {
            const int row = c >> 3, ch = (c & 7) * 8, r = row & 15, hw = row >> 4, lp = lr0 + r;
            const bool ok = lp < nq;
            rb_cp16(stage + row * FA_S + ch, Ql + ((u64)(ok ? lp : 0) * nh + kvh * 8 + hw) * 64 + ch, ok ? 16 : 0);
        }
        rb_commit();
        rb_wait<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ks++) rb_ldsm4(qfl[ks], stage + (w * 16 + (lane & 15)) * FA_S + ks * 16 + (lane >> 4) * 8);
        __syncthreads();
    }
}
// one 64-key tile j of the warp's online softmax: rows g (position qp0) and g + 8 (qp1); a tile fully masked for a row
// leaves its state unchanged
template <bool SP>
__device__ __forceinline__ void fa_tile(const u16 *Ks, const u16 *Vs, const u32 (&qf)[4][4], const u32 (&qfl)[4][4], int j, int qp0, int qp1, int window, float sl2,
                                        float (&mrow)[2], float (&lrow)[2], float (&o)[8][4], int lane, int t) {
    const float NEG = __int_as_float(0xff800000u);
    float s[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ks++)
#pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            u32 r[4];
            rb_ldsm4(r, Ks + (nj * 16 + (lane & 7) + ((lane >> 4) << 3)) * FA_S + ks * 16 + ((lane >> 3) & 1) * 8);
            const u32 b0[2] = {r[0], r[1]}, b1[2] = {r[2], r[3]};
            mma16816(s[2 * nj], qf[ks], b0);
            mma16816(s[2 * nj + 1], qf[ks], b1);
            if (SP) {
                mma16816(s[2 * nj], qfl[ks], b0);
                mma16816(s[2 * nj + 1], qfl[ks], b1);
            }
        }
    float mx0 = mrow[0], mx1 = mrow[1];
#pragma unroll
    for (int ni = 0; ni < 8; ni++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int key = j * 64 + ni * 8 + 2 * t + e;
            const bool ok0 = key <= qp0 && (window <= 0 || key > qp0 - window);
            const bool ok1 = key <= qp1 && (window <= 0 || key > qp1 - window);
            s[ni][e] = ok0 ? __fmul_rn(s[ni][e], sl2) : NEG;
            s[ni][2 + e] = ok1 ? __fmul_rn(s[ni][2 + e], sl2) : NEG;
            mx0 = fmaxf(mx0, s[ni][e]);
            mx1 = fmaxf(mx1, s[ni][2 + e]);
        }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float ms0 = mx0 == NEG ? 0.f : mx0, ms1 = mx1 == NEG ? 0.f : mx1;
    const float a0 = exp2f(__fsub_rn(mrow[0], ms0)), a1 = exp2f(__fsub_rn(mrow[1], ms1));
    mrow[0] = mx0; mrow[1] = mx1;
    lrow[0] = __fmul_rn(lrow[0], a0); lrow[1] = __fmul_rn(lrow[1], a1);
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = __fmul_rn(o[i][0], a0); o[i][1] = __fmul_rn(o[i][1], a0); o[i][2] = __fmul_rn(o[i][2], a1); o[i][3] = __fmul_rn(o[i][3], a1); }
    u32 pa[4][4], pal[4][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        const float e0 = exp2f(__fsub_rn(s[ni][0], ms0)), e1 = exp2f(__fsub_rn(s[ni][1], ms0)), e2 = exp2f(__fsub_rn(s[ni][2], ms1)), e3 = exp2f(__fsub_rn(s[ni][3], ms1));
        const u16 h0 = f2h(e0), h1 = f2h(e1), h2 = f2h(e2), h3 = f2h(e3);
        pa[ni >> 1][(ni & 1) * 2] = pack_h2(h0, h1);
        pa[ni >> 1][(ni & 1) * 2 + 1] = pack_h2(h2, h3);
        if (SP) {
            lrow[0] = __fadd_rn(lrow[0], __fadd_rn(e0, e1));
            lrow[1] = __fadd_rn(lrow[1], __fadd_rn(e2, e3));
            pal[ni >> 1][(ni & 1) * 2] = pack_h2(f2h(__fsub_rn(e0, h2f(h0))), f2h(__fsub_rn(e1, h2f(h1))));
            pal[ni >> 1][(ni & 1) * 2 + 1] = pack_h2(f2h(__fsub_rn(e2, h2f(h2))), f2h(__fsub_rn(e3, h2f(h3))));
        } else {
            lrow[0] = __fadd_rn(lrow[0], __fadd_rn(h2f(h0), h2f(h1)));
            lrow[1] = __fadd_rn(lrow[1], __fadd_rn(h2f(h2), h2f(h3)));
        }
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
        for (int dj = 0; dj < 4; dj++) {
            u32 r[4];
            rb_ldsm4t(r, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FA_S + dj * 16 + (lane >> 4) * 8);
            const u32 b0[2] = {r[0], r[1]}, b1[2] = {r[2], r[3]};
            mma16816(o[2 * dj], pa[kk], b0);
            mma16816(o[2 * dj + 1], pa[kk], b1);
            if (SP) {
                mma16816(o[2 * dj], pal[kk], b0);
                mma16816(o[2 * dj + 1], pal[kk], b1);
            }
        }
}
// merge a segment's state (m per row, a lane's partial l, a lane's o values) into the running state
__device__ __forceinline__ void fa_merge(float (&M)[2], float (&L)[2], float (&O)[8][4], const float (&ms)[2], const float (&ls)[2], const float (&os)[8][4]) {
    const float NEG = __int_as_float(0xff800000u);
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const float mn = fmaxf(M[r], ms[r]), base = mn == NEG ? 0.f : mn;
        const float a = exp2f(__fsub_rn(M[r], base)), b = exp2f(__fsub_rn(ms[r], base));
        L[r] = __fmaf_rn(L[r], a, __fmul_rn(ls[r], b));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            O[i][2 * r] = __fmaf_rn(O[i][2 * r], a, __fmul_rn(os[i][2 * r], b));
            O[i][2 * r + 1] = __fmaf_rn(O[i][2 * r + 1], a, __fmul_rn(os[i][2 * r + 1], b));
        }
        M[r] = mn;
    }
}
template <bool SP>
__device__ __forceinline__ void fa_body(const u16 *__restrict__ Q, const u16 *__restrict__ Ql, const u16 *__restrict__ Kx, const u16 *__restrict__ Vx, u16 *O, u16 *Ol,
                                        const float *__restrict__ sinks, int q0, int nq, int nh, int nkv, int window, float sl2) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) u16 sm[4 * 64 * FA_S];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nqt = gridDim.x / nkv, kvh = blockIdx.x % nkv, qt = nqt - 1 - (int)(blockIdx.x / nkv), hh = kvh * 8 + w;
    // queries: local rows [0, nq) at positions q0.. ; keys: positions [0, q0 + nq)
    const int T = q0 + nq, lr0 = qt * 16, p0 = q0 + lr0;
    const int kend = min(p0 + 16, T) - 1;
    const int kbeg = window > 0 ? max(0, p0 - window + 1) : 0;
    const int jb = kbeg >> 6, je = kend >> 6;
    u16 *K0 = sm, *V0 = sm + 64 * FA_S, *K1 = sm + 2 * 64 * FA_S, *V1 = sm + 3 * 64 * FA_S;
    u32 qf[4][4], qfl[4][4];
    fa_q<SP>(K1, Q, Ql, lr0, nq, nh, kvh, tid, w, lane, qf, qfl);
    fa_kv(K0, V0, Kx, Vx, jb, T, nkv, kvh, tid);
    rb_commit();
    const float NEG = __int_as_float(0xff800000u);
    // the running state starts from the sink; each segment from nothing
    float M[2], L[2], Ot[8][4], mrow[2], lrow[2], o[8][4];
    M[0] = M[1] = sinks ? __fmul_rn(sinks[hh], FA_LOG2E) : NEG;
    L[0] = L[1] = (sinks && t == 0) ? 1.f : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) Ot[i][0] = Ot[i][1] = Ot[i][2] = Ot[i][3] = 0.f;
    const int qp0 = p0 + g, qp1 = p0 + g + 8, lq0 = lr0 + g, lq1 = lr0 + g + 8;
    for (int j = jb; j <= je; j++) {
        const int st = (j - jb) & 1;
        if (j == jb || j % FA_SEG == 0) {
            mrow[0] = mrow[1] = NEG; lrow[0] = lrow[1] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
        }
        if (j < je) fa_kv(st ? K0 : K1, st ? V0 : V1, Kx, Vx, j + 1, T, nkv, kvh, tid);
        rb_commit();
        rb_wait<1>();
        __syncthreads();
        fa_tile<SP>(st ? K1 : K0, st ? V1 : V0, qf, qfl, j, qp0, qp1, window, sl2, mrow, lrow, o, lane, t);
        __syncthreads();
        if (j == je || (j + 1) % FA_SEG == 0) fa_merge(M, L, Ot, mrow, lrow, o);
    }
    float l0 = L[0], l1 = L[1];
    l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 1)); l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
    l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 1)); l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
    const float i0 = l0 > 0.f ? __fdiv_rn(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdiv_rn(1.f, l1) : 0.f;
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        const int d = ni * 8 + 2 * t;
        const float v0 = __fmul_rn(Ot[ni][0], i0), v1 = __fmul_rn(Ot[ni][1], i0), v2 = __fmul_rn(Ot[ni][2], i1), v3 = __fmul_rn(Ot[ni][3], i1);
        const u16 a0 = f2h(v0), a1 = f2h(v1), a2 = f2h(v2), a3 = f2h(v3);
        if (lq0 < nq) *(u32 *)(O + ((u64)lq0 * nh + hh) * 64 + d) = pack_h2(a0, a1);
        if (lq1 < nq) *(u32 *)(O + ((u64)lq1 * nh + hh) * 64 + d) = pack_h2(a2, a3);
        if (SP) {
            if (lq0 < nq) *(u32 *)(Ol + ((u64)lq0 * nh + hh) * 64 + d) = pack_h2(f2h(__fsub_rn(v0, h2f(a0))), f2h(__fsub_rn(v1, h2f(a1))));
            if (lq1 < nq) *(u32 *)(Ol + ((u64)lq1 * nh + hh) * 64 + d) = pack_h2(f2h(__fsub_rn(v2, h2f(a2))), f2h(__fsub_rn(v3, h2f(a3))));
        }
    }
#else
    __trap();
#endif
}
// fp16 Q and P (fast); _x: Q and P split into fp16 hi + lo (2x the tensor work, ~fp32 accuracy), O written as hi + lo
// Q / O: local rows [0, nq), positions q0..; K / V: the layer's rows by absolute position (keys [0, q0 + nq))
extern "C" __global__ void __launch_bounds__(256, 2) fa_prefill(const u16 *Q, const u16 *Ql, const u16 *Kx, const u16 *Vx, u16 *O, u16 *Ol, const float *sinks, int q0, int nq, int nh, int nkv, int window, float sl2) {
    fa_body<false>(Q, Ql, Kx, Vx, O, Ol, sinks, q0, nq, nh, nkv, window, sl2);
}
extern "C" __global__ void __launch_bounds__(256) fa_prefill_x(const u16 *Q, const u16 *Ql, const u16 *Kx, const u16 *Vx, u16 *O, u16 *Ol, const float *sinks, int q0, int nq, int nh, int nkv, int window, float sl2) {
    fa_body<true>(Q, Ql, Kx, Vx, O, Ol, sinks, q0, nq, nh, nkv, window, sl2);
}
// Decode (nq <= 16 rows at q0, fast mode): block = (segment s0 + blockIdx.x / nkv, KV head); the segment's state of each
// row and head goes to Pm (m), Pl (the 4 lanes' partial sums), Po (64 dims), slot (segment index, row, head)
extern "C" __global__ void __launch_bounds__(256) fa_part(const u16 *Q, const u16 *Kx, const u16 *Vx, float *Pm, float *Pl, float *Po, int q0, int nq, int nh, int nkv, int window, float sl2, int s0) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) u16 sm[4 * 64 * FA_S];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int kvh = blockIdx.x % nkv, si = blockIdx.x / nkv, sg = s0 + si, hh = kvh * 8 + w;
    const int T = q0 + nq, p0 = q0, kend = T - 1;
    const int kbeg = window > 0 ? max(0, p0 - window + 1) : 0;
    const int ja = max(kbeg >> 6, sg * FA_SEG), jz = min(kend >> 6, sg * FA_SEG + FA_SEG - 1);
    u16 *K0 = sm, *V0 = sm + 64 * FA_S, *K1 = sm + 2 * 64 * FA_S, *V1 = sm + 3 * 64 * FA_S;
    u32 qf[4][4], qfl[4][4];
    fa_q<false>(K1, Q, Q, 0, nq, nh, kvh, tid, w, lane, qf, qfl);
    const float NEG = __int_as_float(0xff800000u);
    float mrow[2] = {NEG, NEG}, lrow[2] = {0.f, 0.f}, o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    if (ja <= jz) fa_kv(K0, V0, Kx, Vx, ja, T, nkv, kvh, tid);
    rb_commit();
    for (int j = ja; j <= jz; j++) {
        const int st = (j - ja) & 1;
        if (j < jz) fa_kv(st ? K0 : K1, st ? V0 : V1, Kx, Vx, j + 1, T, nkv, kvh, tid);
        rb_commit();
        rb_wait<1>();
        __syncthreads();
        fa_tile<false>(st ? K1 : K0, st ? V1 : V0, qf, qfl, j, p0 + g, p0 + g + 8, window, sl2, mrow, lrow, o, lane, t);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int lq = g + 8 * r;
        if (lq >= nq) continue;
        const u64 b = ((u64)si * 16 + lq) * nh + hh;
        if (t == 0) Pm[b] = mrow[r];
        Pl[b * 4 + t] = lrow[r];
#pragma unroll
        for (int ni = 0; ni < 8; ni++) { Po[b * 64 + ni * 8 + 2 * t] = o[ni][2 * r]; Po[b * 64 + ni * 8 + 2 * t + 1] = o[ni][2 * r + 1]; }
    }
#else
    __trap();
#endif
}
// block (row, head) of the decode rows, thread = dim: merge the nseg segments from the sink state in fa_body's order
extern "C" __global__ void __launch_bounds__(64) fa_merge_k(const float *Pm, const float *Pl, const float *Po, const float *sinks, u16 *O, int nseg, int nh) {
    const int hh = blockIdx.x % nh, lq = blockIdx.x / nh, d = threadIdx.x;
    const float NEG = __int_as_float(0xff800000u);
    float M = sinks ? __fmul_rn(sinks[hh], FA_LOG2E) : NEG, Od = 0.f, L[4] = {sinks ? 1.f : 0.f, 0.f, 0.f, 0.f};
    for (int si = 0; si < nseg; si++) {
        const u64 b = ((u64)si * 16 + lq) * nh + hh;
        const float ms = Pm[b], mn = fmaxf(M, ms), base = mn == NEG ? 0.f : mn;
        const float a = exp2f(__fsub_rn(M, base)), bb = exp2f(__fsub_rn(ms, base));
#pragma unroll
        for (int q = 0; q < 4; q++) L[q] = __fmaf_rn(L[q], a, __fmul_rn(Pl[b * 4 + q], bb));
        Od = __fmaf_rn(Od, a, __fmul_rn(Po[b * 64 + d], bb));
        M = mn;
    }
    const float l = __fadd_rn(__fadd_rn(L[0], L[1]), __fadd_rn(L[2], L[3]));
    const float iv = l > 0.f ? __fdiv_rn(1.f, l) : 0.f;
    O[((u64)lq * nh + hh) * 64 + d] = f2h(__fmul_rn(Od, iv));
}

// Logits on the GPU: Y[v][r] = W[r] . X[v] for v < nv (<= 4); W fp16 [rows][cols <= 2880], X fp32; a warp per row,
// 8 weights per lane step, fixed reduction order
extern "C" __global__ void __launch_bounds__(256) head16(const u16 *__restrict__ W, int rows, int cols, const float *__restrict__ X, float *Y, int nv) {
    __shared__ float xs[4][2880];
    for (int i = threadIdx.x; i < nv * cols; i += 256) xs[i / cols][i % cols] = X[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint4 *wr = (const uint4 *)(W + (u64)r * cols);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = lane; c < cols / 8; c += 32) {
        const uint4 q = wr[c];
        const u32 wv[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float wf = h2f((u16)(wv[e >> 1] >> ((e & 1) * 16)));
#pragma unroll
            for (int v = 0; v < 4; v++) if (v < nv) acc[v] = __fmaf_rn(wf, xs[v][c * 8 + e], acc[v]);
        }
    }
#pragma unroll
    for (int v = 0; v < 4; v++) {
        if (v >= nv) break;
        float a = acc[v];
        for (int o = 16; o; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
        if (lane == 0) Y[(u64)v * rows + r] = a;
    }
}

// RMSNorm of row blockIdx.x (the `rms` kernel's arithmetic) -> fp16 (lo: the fp16 remainder, when given)
extern "C" __global__ void rms_h(const float *x, const float *w, u16 *out, u16 *lo, int n, float eps) {
    __shared__ float red[32];
    const float *xx = x + (u64)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xx[i] * xx[i];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = w[i] * (xx[i] * inv);
        const u16 h = f2h(v);
        out[(u64)blockIdx.x * n + i] = h;
        if (lo) lo[(u64)blockIdx.x * n + i] = f2h(v - h2f(h));
    }
}

// QKV rows (fp32, bias in: n x (nh + 2 nkv) x 64, heads q | k | v) of positions p0.. -> RoPE on q and k (pairs i, i + 32;
// the engine's tables, YaRN scale included) -> fp16 Q at row p - qb, K / V at row p ([..][nkv][64]). One thread per
// (token, head, pair).
extern "C" __global__ void qkv_rope(const float *Y, const float *cs, const float *sn, u16 *Q, u16 *Ql, u16 *K, u16 *V, int n, int p0, int qb, int nh, int nkv) {
    const int nhh = nh + 2 * nkv;
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * nhh * 32) return;
    const int pr = (int)(i & 31), hx = (int)((i >> 5) % nhh), tk = (int)((i >> 5) / nhh), p = p0 + tk;
    const float *y = Y + ((u64)tk * nhh + hx) * 64;
    float x0 = y[pr], x1 = y[pr + 32];
    if (hx < nh + nkv) {
        const float c = cs[(u64)p * 32 + pr], s = sn[(u64)p * 32 + pr];
        const float a = x0 * c - x1 * s, b = x1 * c + x0 * s;
        x0 = a; x1 = b;
    }
    u16 *d = hx < nh ? Q + ((u64)(p - qb) * nh + hx) * 64 : hx < nh + nkv ? K + ((u64)p * nkv + (hx - nh)) * 64 : V + ((u64)p * nkv + (hx - nh - nkv)) * 64;
    const u16 a = f2h(x0), b = f2h(x1);
    d[pr] = a;
    d[pr + 32] = b;
    if (Ql && hx < nh) {
        u16 *dl = Ql + ((u64)(p - qb) * nh + hx) * 64;
        dl[pr] = f2h(x0 - h2f(a));
        dl[pr + 32] = f2h(x1 - h2f(b));
    }
}

// gpt-oss clamped SwiGLU on fp32 gate/up rows (columns 2j, 2j+1, bias added here) -> fp16 hi + lo [n][inter]
extern "C" __global__ void act_split(const float *GU, const float *bias, u16 *H, u16 *Hl, int n, int inter, float lim, float al) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * inter) return;
    const u64 r = i / inter;
    const int j = (int)(i % inter);
    const float gt = fminf(GU[r * 2 * inter + 2 * j] + bias[2 * j], lim);
    const float up = fminf(fmaxf(GU[r * 2 * inter + 2 * j + 1] + bias[2 * j + 1], -lim), lim);
    const float v = (up + 1.0f) * (gt / (1.0f + expf(-al * gt)));
    const u16 h = f2h(v);
    H[i] = h;
    Hl[i] = f2h(v - h2f(h));
}

// gpt-oss router of row blockIdx.x: x = RMSNorm(h) (post-attention norm, fp32), logits = W x + b (ne <= 128 experts, W fp32),
// top-kk by first maximum, softmax over the kk chosen (the CPU engine's rule) -> ids / wts [row][kk]
extern "C" __global__ void __launch_bounds__(256) router_topk(const float *h, const float *lnw, const float *W, const float *b, int *ids, float *wts, int n, int ne, int kk, float eps) {
    __shared__ float red[32];
    __shared__ float xs[4096];
    __shared__ float zp[8][128];
    const float *x = h + (u64)blockIdx.x * n;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float ss = 0.f;
    for (int i = tid; i < n; i += 256) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / n + eps);
    for (int i = tid; i < n; i += 256) xs[i] = lnw[i] * (x[i] * inv);
    __syncthreads();
    for (int e = 0; e < ne; e++) {
        const float *we = W + (u64)e * n;
        float a = 0.f;
        for (int i = tid; i < n; i += 256) a += xs[i] * we[i];
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) zp[w][e] = a;
    }
    __syncthreads();
    if (tid < ne) {
        float z = b[tid];
        for (int k = 0; k < 8; k++) z += zp[k][tid];
        zp[0][tid] = z;
    }
    __syncthreads();
    if (tid == 0) {
        int sel[8];
        for (int k = 0; k < kk; k++) {
            int bi = -1;
            for (int e = 0; e < ne; e++) {
                bool used = false;
                for (int q = 0; q < k; q++) used |= sel[q] == e;
                if (!used && (bi < 0 || zp[0][e] > zp[0][bi])) bi = e;
            }
            sel[k] = bi;
        }
        const float mx = zp[0][sel[0]];
        float wv[8], sum = 0.f;
        for (int k = 0; k < kk; k++) { wv[k] = expf(zp[0][sel[k]] - mx); sum += wv[k]; }
        for (int k = 0; k < kk; k++) { ids[(u64)blockIdx.x * kk + k] = sel[k]; wts[(u64)blockIdx.x * kk + k] = wv[k] / sum; }
    }
}

// small results the host reads after a stream sync, written straight into mapped pinned host memory (no copy engine,
// so they never queue behind expert uploads)
extern "C" __global__ void cp_i32(int *dst, const int *src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void moe_count(const int *ids, int m, int *cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) atomicAdd(&cnt[ids[i]], 1);
}
// block e: expert e's (token, weight) entries in increasing token order, at its offset (counts of the experts before it)
extern "C" __global__ void __launch_bounds__(1024) moe_place(const int *ids, const float *wts, int m, int kk, const int *cnt, int *rows, float *rw) {
    __shared__ int ws[32];
    __shared__ int base;
    const int e = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        int o = 0;
        for (int i = 0; i < e; i++) o += cnt[i];
        base = o;
    }
    __syncthreads();
    for (int c0 = 0; c0 < m; c0 += 1024) {
        const int i = c0 + threadIdx.x;
        const bool f = i < m && ids[i] == e;
        const u32 bal = __ballot_sync(0xffffffffu, f);
        if (lane == 0) ws[w] = __popc(bal);
        __syncthreads();
        if (f) {
            int pre = 0;
            for (int k = 0; k < w; k++) pre += ws[k];
            const int pos = base + pre + __popc(bal & ((1u << lane) - 1u));
            rows[pos] = i / kk;
            rw[pos] = wts[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int s = 0;
            for (int k = 0; k < 32; k++) s += ws[k];
            base += s;
        }
        __syncthreads();
    }
}

// One MXFP4 / MXF2 matrix (the vault's sub-blob, decoded exactly as `mxf4` reads it) -> fp16 W[row][col], block scale
// folded in. `bad` counts nonzero weights fp16 cannot hold exactly (none while the scaled values stay in fp16 range).
extern "C" __global__ void mx_dequant(const u8 *sub, int rows, int cols, u16 *W, int *bad) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) { const float F[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f}; lut[threadIdx.x] = F[threadIdx.x]; }
    __syncthreads();
    const int nw = cols / 8, nb = cols / 32;
    const u64 gi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= (u64)rows * nw) return;
    const int row = (int)(gi / nw), wi = (int)(gi % nw), bi = wi >> 2;
    const u8 *S = sub + 12 + (u64)row * nb;
    const u32 *Wd = (const u32 *)(sub + 12 + (u64)rows * nb + (u64)row * nb * 16);
    const int mx2 = sub[3] == '2';
    int e8;
    if (mx2) {
        const u32 pb = *(const u32 *)(sub + 12), boff = *(const u32 *)(sub + 20);
        const u32 desc = ((const u32 *)(sub + 24))[row];
        const u8 *pk = sub + 24 + 4 * (u64)rows + (u64)row * pb;
        const u8 *ex = sub + 24 + 4 * (u64)rows + (u64)rows * pb + (u64)(desc & 0x7fffffffu) * nb;
        Wd = (const u32 *)(sub + boff + (u64)row * nb * 16);
        e8 = (desc >> 31) ? (int)ex[bi] : (int)(desc & 255u) + ((pk[bi >> 2] >> ((bi & 3) * 2)) & 3);
    } else {
        e8 = (int)S[bi];
    }
    const u32 v = Wd[wi];
    const float sc = ldexpf(1.0f, e8 - 127);
    u16 o[8];
    int nbad = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float f = lut[(v >> (4 * j)) & 15u] * sc;
        o[j] = f2h(f);
        nbad += f != 0.f && h2f(o[j]) != f;
    }
    if (nbad) atomicAdd(bad, nbad);
    uint4 q;
    q.x = pack_h2(o[0], o[1]); q.y = pack_h2(o[2], o[3]); q.z = pack_h2(o[4], o[5]); q.w = pack_h2(o[6], o[7]);
    *(uint4 *)(W + (u64)row * cols + (u64)wi * 8) = q;
}

// one huffman4 / rans4 matrix (bf16 weights) -> natural layout W[row][col]: fp16 (counting inexact values in `bad`) or fp32
__device__ __forceinline__ void rb_store(void *W, u64 i, float f, int f32out, int *bad) {
    if (f32out) { ((float *)W)[i] = f; return; }
    const u16 h = f2h(f);
    if (f != 0.f && h2f(h) != f) atomicAdd(bad, 1);
    ((u16 *)W)[i] = h;
}
extern "C" __global__ void __launch_bounds__(64) unpack_huff_n(const u8 *es, const u32 *off, const u8 *sm, const u16 *glut, int rows, int cols, void *W, int f32out, int *bad) {
    __shared__ u16 lut[1 << LMAX];
    for (int i = threadIdx.x; i < (1 << LMAX); i += blockDim.x) lut[i] = glut[i];
    __syncthreads();
    const int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3;
    if (r >= rows) return;
    u32 pos = off[4 * (u64)r + k]; u64 a = 0; int nb = 0; const u8 *smr = sm + (u64)r * cols; u32 nxt = ld4(es + pos); pos += 4;
    for (int j = k; j < cols; j += 4) {
        if (nb < 12) { a |= (u64)nxt << nb; nb += 32; nxt = ld4(es + pos); pos += 4; }
        u32 e = lut[a & 4095]; int l = e >> 8; a >>= l; nb -= l;
        rb_store(W, (u64)r * cols + j, bf(smr[j], e), f32out, bad);
    }
}
extern "C" __global__ void __launch_bounds__(128) unpack_rans_n(const u8 *cs, const u32 *off, const u8 *sm, const u32 *gtab, int rows, int cols, int R, void *W, int f32out, int *bad) {
    __shared__ u32 tab[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) tab[i] = gtab[i];
    __syncthreads();
    const int chain = blockIdx.x * blockDim.x + threadIdx.x, blk = chain >> 2, k = chain & 3, nblk = (rows + R - 1) / R;
    if (blk >= nblk) return;
    const int r0 = blk * R, nr = min(R, rows - r0);
    const u8 *p = cs + off[4 * (u64)blk + k]; u32 xs = ld4(p); p += 4;
    for (int i = 0; i < nr; i++) {
        const u8 *smr = sm + (u64)(r0 + i) * cols;
        for (int j = k; j < cols; j += 4) {
            u32 e; RANS_STEP(xs, p, tab, e)
            rb_store(W, (u64)(r0 + i) * cols + j, bf(smr[j], e), f32out, bad);
        }
    }
}

// ---------------------------------------------------------------- NVFP4 (NVF4) and FP8 (F8E4) matrices, as released
// NVF4 sub-blob: 32-byte header ("NVF4", u32 rows, u32 cols, u8 kind, u8 g_dtype, u16, u32 scale_rows, u32 scale_cols,
// g[4], u32), codes [rows][cols/2] (two FP4 E2M1 per byte, low nibble first), FP8 E4M3 block scales
// [scale_rows][scale_cols] (one per 16 weights of a row). Value = fp4 * s * g (kind 0) or fp4 * s / g (kind 1);
// fp4 * s is exact in fp16 and f32, g is applied once to a row sum (as the CPU engine does).
// F8E4 sub-blob: 16-byte header ("F8E4", u32 rows, u32 cols, u8 mode (0 none, 1 per tensor, 2 per row), u8 s_dtype
// (0 f32, 1 bf16), u16), scales (padded to 4 bytes), codes [rows][cols]. Value = fp8 * scale.
// Y[t][r] (+)= bias[r] + g * sum_b s_b * sum_j fp4_j X[t][j]: 4 threads per row, thread k takes blocks k, k + 4, ...
template <int NB> __device__ void mvb_nvf(const u8 *sub, int rows, int cols, const float *__restrict__ x, float *__restrict__ y, const float *__restrict__ bias, int acc, int n) {
    const NvH h = nv_hdr(sub);
    const int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3, nb = cols >> 4;
    const bool live = r < rows;
    float s[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) s[t] = 0.f;
    if (live) {
        const u8 *cr = h.c + (u64)r * (cols >> 1), *sr = h.s + (u64)r * h.scols;
        for (int b = k; b < nb; b += 4) {
            const uint2 q = *(const uint2 *)(cr + 8 * b);
            float w[16];
#pragma unroll
            for (int i = 0; i < 8; i++) { const u32 by = ((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 255u; w[2 * i] = NV_FP4[by & 15u]; w[2 * i + 1] = NV_FP4[by >> 4]; }
            const float sc = e4m3f(sr[b]);
#pragma unroll
            for (int t = 0; t < NB; t++) {
                if (t < n) {
                    const float *xb = x + (u64)t * cols + 16 * b;
                    float d = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; i++) d = fmaf(w[i], xb[i], d);
                    s[t] = fmaf(sc, d, s[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) { float o = nv_g(h, v) + (bias ? bias[r] : 0.f); u64 yi = (u64)t * rows + r; if (acc) y[yi] += o; else y[yi] = o; }
    }
}
extern "C" __global__ void __launch_bounds__(64) mvb_nvf1(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_nvf<1>(sub, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_nvf4(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_nvf<4>(sub, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_nvf16(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_nvf<NBMAX>(sub, rows, cols, x, y, bias, acc, n); }

// Y[t][r] (+)= bias[r] + scale_r * sum_j fp8_j X[t][j]: 4 threads per row (interleaved columns)
template <int NB> __device__ void mvb_f8(const u8 *sub, int rows, int cols, const float *__restrict__ x, float *__restrict__ y, const float *__restrict__ bias, int acc, int n) {
    const F8H h = f8_hdr(sub);
    const int r = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2), k = threadIdx.x & 3;
    const bool live = r < rows;
    float s[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) s[t] = 0.f;
    if (live) {
        const u8 *cr = h.c + (u64)r * cols;
        for (int j = k; j < cols; j += 4) {
            const float w = e4m3f(cr[j]);
#pragma unroll
            for (int t = 0; t < NB; t++) if (t < n) s[t] = fmaf(w, x[(u64)t * cols + j], s[t]);
        }
    }
    const float sc = live ? f8_scale(h, r) : 0.f;
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float v = s[t]; v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (live && k == 0 && t < n) { float o = (h.mode ? __fmul_rn(v, sc) : v) + (bias ? bias[r] : 0.f); u64 yi = (u64)t * rows + r; if (acc) y[yi] += o; else y[yi] = o; }
    }
}
extern "C" __global__ void __launch_bounds__(64) mvb_f8_1(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_f8<1>(sub, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_f8_4(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_f8<4>(sub, rows, cols, x, y, bias, acc, n); }
extern "C" __global__ void __launch_bounds__(64) mvb_f8_16(const u8 *sub, int rows, int cols, const float *x, float *y, const float *bias, int acc, int n) { mvb_f8<NBMAX>(sub, rows, cols, x, y, bias, acc, n); }

// one row (token) of an NVF4 / F8E4 embedding, dequantized as the CPU engine does
extern "C" __global__ void embed_nvf(const u8 *sub, int cols, int tok, float *out) {
    const NvH h = nv_hdr(sub);
    const u8 *cr = h.c + (u64)tok * (cols >> 1), *sr = h.s + (u64)tok * h.scols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const u32 by = cr[j >> 1];
        out[j] = nv_g(h, __fmul_rn(NV_FP4[(j & 1) ? by >> 4 : by & 15u], e4m3f(sr[j >> 4])));
    }
}
extern "C" __global__ void embed_f8(const u8 *sub, int cols, int tok, float *out) {
    const F8H h = f8_hdr(sub);
    const float sc = f8_scale(h, tok);
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float w = e4m3f(h.c[(u64)tok * cols + j]);
        out[j] = h.mode ? __fmul_rn(w, sc) : w;
    }
}

// NVF4 / F8E4 -> natural layout W[row][col], fp16 (counting inexact values in `bad`) or fp32: the per-tensor / row scale
// is folded into every weight (one rounding; fp16 may not hold the result exactly - counted)
extern "C" __global__ void __launch_bounds__(256) unpack_nvf_n(const u8 *sub, int rows, int cols, void *W, int f32out, int *bad) {
    const NvH h = nv_hdr(sub);
    const int nb = cols >> 4;
    const u64 gi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= (u64)rows * nb) return;
    const int r = (int)(gi / nb), b = (int)(gi % nb);
    const u8 *cr = h.c + (u64)r * (cols >> 1) + 8 * b;
    const float sc = e4m3f(h.s[(u64)r * h.scols + b]);
    for (int i = 0; i < 16; i++) {
        const u32 by = cr[i >> 1];
        rb_store(W, (u64)r * cols + 16 * b + i, nv_g(h, __fmul_rn(NV_FP4[(i & 1) ? by >> 4 : by & 15u], sc)), f32out, bad);
    }
}
extern "C" __global__ void __launch_bounds__(256) unpack_f8_n(const u8 *sub, int rows, int cols, void *W, int f32out, int *bad) {
    const F8H h = f8_hdr(sub);
    const u64 gi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= (u64)rows * cols) return;
    const int r = (int)(gi / cols);
    const float w = e4m3f(h.c[gi]);
    rb_store(W, gi, h.mode ? __fmul_rn(w, f8_scale(h, r)) : w, f32out, bad);
}

// gpt-oss VRAM expert tier, NVF4 experts: Y[t][row] = g * sum_b s_b * sum_j fp4_j X[t][j] (fp32), one warp per row,
// the same arguments as mxf4
extern "C" __global__ void nvf_mv(const u8 *sub, int rows, int cols, const float *__restrict__ X, float *__restrict__ Y, int m) {
    const NvH h = nv_hdr(sub);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nb = cols >> 4;
    const u8 *cr = h.c + (u64)row * (cols >> 1), *sr = h.s + (u64)row * h.scols;
    for (int t0 = 0; t0 < m; t0 += 8) {
        const int tn = m - t0 < 8 ? m - t0 : 8;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = lane; b < nb; b += 32) {
            const uint2 q = *(const uint2 *)(cr + 8 * b);
            float w[16];
#pragma unroll
            for (int i = 0; i < 8; i++) { const u32 by = ((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 255u; w[2 * i] = NV_FP4[by & 15u]; w[2 * i + 1] = NV_FP4[by >> 4]; }
            const float sc = e4m3f(sr[b]);
            for (int t = 0; t < tn; t++) {
                const float *xb = X + (u64)(t0 + t) * cols + 16 * b;
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) d = fmaf(w[i], xb[i], d);
                acc[t] = fmaf(sc, d, acc[t]);
            }
        }
        for (int t = 0; t < tn; t++) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (lane == 0) Y[(u64)(t0 + t) * rows + row] = nv_g(h, v);
        }
    }
}
