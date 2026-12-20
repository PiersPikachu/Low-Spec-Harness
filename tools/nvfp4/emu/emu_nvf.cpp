// CPU emulation of the NVF4 / F8E4 kernels of kernels.cu (one OS thread per CUDA thread, barriers for sync / shuffles)
#include <thread>
#include <barrier>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <atomic>
#include <algorithm>
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
struct D3 { int x, y; };
struct uint2 { u32 x, y; };
struct uint4 { u32 x, y, z, w; };
thread_local D3 threadIdx, blockIdx; static D3 blockDim;
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define NBMAX 16
#define __CUDA_ARCH__ 860
#define __trap() abort()
static std::barrier<> *g_bar; static std::barrier<> *g_wbar[8]; static float g_slot[256]; static const void *g_ptr[256];
inline void __syncthreads() { g_bar->arrive_and_wait(); }
inline float __shfl_xor_sync(unsigned, float v, int h) { int t = threadIdx.x; g_slot[t] = v; g_wbar[t >> 5]->arrive_and_wait(); float r = g_slot[t ^ h]; g_wbar[t >> 5]->arrive_and_wait(); return r; }
inline float __shfl_down_sync(unsigned, float v, int h) { int t = threadIdx.x; g_slot[t] = v; g_wbar[t >> 5]->arrive_and_wait(); int s = (t & 31) + h < 32 ? t + h : t; float r = g_slot[s]; g_wbar[t >> 5]->arrive_and_wait(); return r; }
inline float __uint_as_float(u32 x) { float f; memcpy(&f, &x, 4); return f; }
inline float __int_as_float(int x) { float f; memcpy(&f, &x, 4); return f; }
inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
inline float __fadd_rn(float a, float b) { volatile float r = a + b; return r; }
inline float __fdiv_rn(float a, float b) { volatile float r = a / b; return r; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float fmaf_(float a, float b, float c) { return std::fma(a, b, c); }
#define fmaf fmaf_
inline int atomicAdd(int *p, int v) { return std::atomic_ref<int>(*p).fetch_add(v); }
using std::min; using std::max;
static float emu_h2f(u16 h) {
    u32 s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; float f;
    if (e == 0) f = std::ldexp((float)m, -24); else if (e == 31) f = m ? NAN : INFINITY; else f = std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -f : f;
}
static u16 emu_f2h(float f) {
    u32 x; memcpy(&x, &f, 4); u32 sign = (x >> 16) & 0x8000; int e = ((x >> 23) & 0xff) - 127 + 15; u32 m = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) { if (e < -10) return sign; m |= 0x800000; int sh = 14 - e; u32 r = m >> sh; u32 rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++; return sign | r; }
    u32 r = (e << 10) | (m >> 13); u32 rem = m & 0x1fff; if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++; return sign | r;
}
inline u16 f2h(float a) { return emu_f2h(a); }
inline float h2f(u16 h) { return emu_h2f(h); }
inline u32 pack_h2(u16 lo_, u16 hi_) { return (u32)lo_ | ((u32)hi_ << 16); }
inline u32 ld4(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
static u32 g_ma[256][4], g_mb[256][2];
// m16n8k16, fp32 accumulate: products exact, summed in double (hardware sums in a wider tree: close, not bit-exact)
static void mma16816(float *c, const u32 *a, const u32 *b) {
    int t = threadIdx.x, w = t >> 5, L = t & 31;
    for (int i = 0; i < 4; i++) g_ma[t][i] = a[i]; g_mb[t][0] = b[0]; g_mb[t][1] = b[1];
    g_wbar[w]->arrive_and_wait();
    double A[16][16], B[16][8];
    for (int l = 0; l < 32; l++) {
        int g = l >> 2, tt = l & 3; const u32 *ra = g_ma[w * 32 + l], *rb = g_mb[w * 32 + l];
        auto lo = [](u32 v) { return (double)emu_h2f(v & 0xffff); }; auto hi = [](u32 v) { return (double)emu_h2f(v >> 16); };
        A[g][2 * tt] = lo(ra[0]); A[g][2 * tt + 1] = hi(ra[0]); A[g + 8][2 * tt] = lo(ra[1]); A[g + 8][2 * tt + 1] = hi(ra[1]);
        A[g][2 * tt + 8] = lo(ra[2]); A[g][2 * tt + 9] = hi(ra[2]); A[g + 8][2 * tt + 8] = lo(ra[3]); A[g + 8][2 * tt + 9] = hi(ra[3]);
        B[2 * tt][g] = lo(rb[0]); B[2 * tt + 1][g] = hi(rb[0]); B[2 * tt + 8][g] = lo(rb[1]); B[2 * tt + 9][g] = hi(rb[1]);
    }
    int g = L >> 2, tt = L & 3;
    auto dot = [&](int r, int n) { double s = 0; for (int k = 0; k < 16; k++) s += A[r][k] * B[k][n]; return s; };
    float c0 = (float)(c[0] + dot(g, 2 * tt)), c1 = (float)(c[1] + dot(g, 2 * tt + 1)), c2 = (float)(c[2] + dot(g + 8, 2 * tt)), c3 = (float)(c[3] + dot(g + 8, 2 * tt + 1));
    g_wbar[w]->arrive_and_wait();
    c[0] = c0; c[1] = c1; c[2] = c2; c[3] = c3;
}
inline void rb_cp16(void *s, const void *g, int bytes) { memset(s, 0, 16); if (bytes) memcpy(s, g, bytes); }
inline void rb_commit() {}
template <int N> inline void rb_wait() {}
// ldmatrix x4: lane 8j + k gives row k of matrix j; lane t gets (row t / 4, halves 2 (t % 4), +1) of each matrix
inline void rb_ldsm4(u32 *r, const void *s) {
    int t = threadIdx.x, w = t >> 5, L = t & 31; g_ptr[t] = s; g_wbar[w]->arrive_and_wait();
    for (int j = 0; j < 4; j++) { const u16 *row = (const u16 *)g_ptr[w * 32 + 8 * j + L / 4]; r[j] = (u32)row[2 * (L % 4)] | ((u32)row[2 * (L % 4) + 1] << 16); }
    g_wbar[w]->arrive_and_wait();
}
#include "nvf_section.cu"
template <class F> void launch(int gx, int gy, int block, F f) {
    blockDim.x = block;
    for (int by = 0; by < gy; by++) for (int bx = 0; bx < gx; bx++) {
        std::barrier<> bar(block); g_bar = &bar;
        int nw = (block + 31) / 32; for (int w = 0; w < nw; w++) g_wbar[w] = new std::barrier<>(std::min(32, block - 32 * w));
        std::vector<std::thread> th;
        for (int t = 0; t < block; t++) th.emplace_back([=]() { threadIdx.x = t; blockIdx.x = bx; blockIdx.y = by; f(); });
        for (auto &x : th) x.join();
        for (int w = 0; w < nw; w++) delete g_wbar[w];
    }
}
// ---------------------------------------------------------------- host references (as the CPU engine computes)
static const float FP4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
static float E4(u8 b) { u32 e = (b >> 3) & 15, m = b & 7; float v = e == 0 ? std::ldexp((float)m, -9) : (e == 15 && m == 7) ? NAN : std::ldexp((float)(8 + m), (int)e - 10); return (b & 0x80) ? -v : v; }
struct Nvf { int rows, cols, scols, kind, gd; float g; std::vector<u8> blob; };
static std::mt19937 rng(5);
static Nvf make_nvf(int rows, int cols, int scols, int kind, int gd) {
    Nvf n{rows, cols, scols, kind, gd, 0.f, {}};
    std::vector<u8> b(32 + rows * cols / 2 + rows * scols, 0);
    memcpy(&b[0], "NVF4", 4); u32 r = rows, c = cols, sr = rows, sc = scols; memcpy(&b[4], &r, 4); memcpy(&b[8], &c, 4); b[12] = kind; b[13] = gd; memcpy(&b[16], &sr, 4); memcpy(&b[20], &sc, 4);
    float g = kind ? 81.25f : 0.0123f;
    if (gd) { u32 x; memcpy(&x, &g, 4); u16 h = x >> 16; memcpy(&b[24], &h, 2); u32 y = (u32)h << 16; memcpy(&g, &y, 4); } else memcpy(&b[24], &g, 4);
    n.g = g;
    for (int i = 0; i < rows * cols / 2; i++) b[32 + i] = rng() & 255;
    for (int i = 0; i < rows * scols; i++) b[32 + rows * cols / 2 + i] = 0x08 + rng() % 0x70;
    n.blob = b; return n;
}
static double wnvf(const Nvf &n, int r, int j) { const u8 *c = &n.blob[32], *s = &n.blob[32 + n.rows * n.cols / 2]; u8 by = c[r * n.cols / 2 + j / 2]; return (double)FP4[(j & 1) ? by >> 4 : by & 15] * E4(s[r * n.scols + j / 16]); }
static double gref(const Nvf &n, double v) { return n.kind ? v / n.g : v * n.g; }
static float gref32(const Nvf &n, float v) { return n.kind ? v / n.g : v * n.g; }
static double rel(const std::vector<float> &y, const std::vector<double> &w) { double e = 0, nn = 0; for (size_t i = 0; i < y.size(); i++) { e += (y[i] - w[i]) * (y[i] - w[i]); nn += w[i] * w[i]; } return std::sqrt(e / nn); }
static int fails = 0;
static void check(const char *what, double r, double tol) { printf("%-60s rel L2 %.2e %s\n", what, r, r < tol ? "OK" : "FAIL"); if (!(r < tol)) fails++; }
int main() {
    std::uniform_real_distribution<float> U(-1, 1);
    // ---- mvb_nvf (n = 1, 3, 16 through the three widths), bias + accumulate
    for (int kind = 0; kind < 2; kind++) for (int gd = 0; gd < 2; gd++) {
        Nvf n = make_nvf(37, 160, 12, kind, gd);
        for (int nt : {1, 3, 16}) {
            std::vector<float> x(nt * n.cols), y(nt * n.rows), bias(n.rows), y0(nt * n.rows);
            for (auto &v : x) v = U(rng); for (auto &v : bias) v = U(rng); for (auto &v : y0) v = U(rng);
            y = y0;
            auto f = nt == 1 ? mvb_nvf1 : nt <= 4 ? mvb_nvf4 : mvb_nvf16;
            launch((n.rows + 15) / 16, 1, 64, [&]() { f(n.blob.data(), n.rows, n.cols, x.data(), y.data(), bias.data(), 1, nt); });
            std::vector<double> want(nt * n.rows);
            for (int t = 0; t < nt; t++) for (int r = 0; r < n.rows; r++) { double s = 0; for (int j = 0; j < n.cols; j++) s += wnvf(n, r, j) * x[t * n.cols + j]; want[t * n.rows + r] = y0[t * n.rows + r] + bias[r] + gref(n, s); }
            char b[128]; snprintf(b, sizeof b, "mvb_nvf kind %d g %s n %d (+bias, acc)", kind, gd ? "bf16" : "f32", nt); check(b, rel(y, want), 1e-6);
        }
        // embed_nvf and unpack_nvf_n (fp32): exactly the CPU's dequantized values
        std::vector<float> e(n.cols); int tok = 11;
        launch(1, 1, 128, [&]() { embed_nvf(n.blob.data(), n.cols, tok, e.data()); });
        int bad_e = 0; for (int j = 0; j < n.cols; j++) if (e[j] != gref32(n, (float)wnvf(n, tok, j))) bad_e++;
        std::vector<float> W(n.rows * n.cols); int bad = 0;
        launch((n.rows * n.cols / 16 + 255) / 256, 1, 256, [&]() { unpack_nvf_n(n.blob.data(), n.rows, n.cols, W.data(), 1, &bad); });
        int bad_u = 0; for (int r = 0; r < n.rows; r++) for (int j = 0; j < n.cols; j++) if (W[r * n.cols + j] != gref32(n, (float)wnvf(n, r, j))) bad_u++;
        std::vector<u16> W16(n.rows * n.cols); int bad16 = 0;
        launch((n.rows * n.cols / 16 + 255) / 256, 1, 256, [&]() { unpack_nvf_n(n.blob.data(), n.rows, n.cols, W16.data(), 0, &bad16); });
        int bad_h = 0; for (int i = 0; i < n.rows * n.cols; i++) if (W16[i] != emu_f2h(W[i])) bad_h++;
        printf("%-60s %d / %d / %d differ (fp16 inexact counted: %d) %s\n", kind ? "embed_nvf, unpack_nvf_n fp32 / fp16 (kind 1)" : "embed_nvf, unpack_nvf_n fp32 / fp16 (kind 0)", bad_e, bad_u, bad_h, bad16, bad_e + bad_u + bad_h == 0 ? "OK" : "FAIL");
        if (bad_e + bad_u + bad_h) fails++;
        // nvf_mv (gpt-oss expert tier, fp32): 9 tokens (two passes of 8)
        int m = 9; std::vector<float> X(m * n.cols), Y(m * n.rows); for (auto &v : X) v = U(rng);
        launch((n.rows + 7) / 8, 1, 256, [&]() { nvf_mv(n.blob.data(), n.rows, n.cols, X.data(), Y.data(), m); });
        std::vector<double> want(m * n.rows);
        for (int t = 0; t < m; t++) for (int r = 0; r < n.rows; r++) { double s = 0; for (int j = 0; j < n.cols; j++) s += wnvf(n, r, j) * X[t * n.cols + j]; want[t * n.rows + r] = gref(n, s); }
        check(kind ? "nvf_mv 9 tokens (kind 1)" : "nvf_mv 9 tokens (kind 0)", rel(Y, want), 1e-6);
    }
    // ---- mvb_f8 / embed_f8 / unpack_f8_n: no scale, one f32 scale, bf16 per-row scales
    for (int mode = 0; mode < 3; mode++) {
        int rows = 29, cols = 72, sbf = mode == 2; int ns = mode == 0 ? 0 : mode == 1 ? 1 : rows; int sb = ((ns * (sbf ? 2 : 4)) + 3) & ~3;
        std::vector<u8> b(16 + sb + rows * cols, 0); memcpy(&b[0], "F8E4", 4); u32 r = rows, c = cols; memcpy(&b[4], &r, 4); memcpy(&b[8], &c, 4); b[12] = mode; b[13] = sbf;
        std::vector<float> sc(rows, 1.f);
        if (mode == 1) { float s = 0.037f; memcpy(&b[16], &s, 4); for (auto &v : sc) v = s; }
        if (mode == 2) for (int i = 0; i < rows; i++) { u16 h = 0x3c00 + 7 * i; memcpy(&b[16 + 2 * i], &h, 2); u32 y = (u32)h << 16; memcpy(&sc[i], &y, 4); }
        for (int i = 0; i < rows * cols; i++) { u8 v = rng() % 0x7f; b[16 + sb + i] = v | ((rng() & 1) << 7); }
        auto w = [&](int rr, int j) { return (double)E4(b[16 + sb + rr * cols + j]); };
        for (int nt : {1, 4, 16}) {
            std::vector<float> x(nt * cols), y(nt * rows); for (auto &v : x) v = U(rng);
            auto f = nt == 1 ? mvb_f8_1 : nt <= 4 ? mvb_f8_4 : mvb_f8_16;
            launch((rows + 15) / 16, 1, 64, [&]() { f(b.data(), rows, cols, x.data(), y.data(), nullptr, 0, nt); });
            std::vector<double> want(nt * rows);
            for (int t = 0; t < nt; t++) for (int rr = 0; rr < rows; rr++) { double s = 0; for (int j = 0; j < cols; j++) s += w(rr, j) * x[t * cols + j]; want[t * rows + rr] = s * sc[rr]; }
            char bb[96]; snprintf(bb, sizeof bb, "mvb_f8 mode %d n %d", mode, nt); check(bb, rel(y, want), 1e-6);
        }
        std::vector<float> e(cols), W(rows * cols); int bad = 0, tok = 5;
        launch(1, 1, 128, [&]() { embed_f8(b.data(), cols, tok, e.data()); });
        launch((rows * cols + 255) / 256, 1, 256, [&]() { unpack_f8_n(b.data(), rows, cols, W.data(), 1, &bad); });
        int d = 0; for (int j = 0; j < cols; j++) if (e[j] != (mode ? (float)w(tok, j) * sc[tok] : (float)w(tok, j))) d++;
        for (int rr = 0; rr < rows; rr++) for (int j = 0; j < cols; j++) if (W[rr * cols + j] != (mode ? (float)w(rr, j) * sc[rr] : (float)w(rr, j))) d++;
        printf("%-60s %d differ %s\n", mode == 0 ? "embed_f8, unpack_f8_n (mode 0)" : mode == 1 ? "embed_f8, unpack_f8_n (mode 1)" : "embed_f8, unpack_f8_n (mode 2)", d, d ? "FAIL" : "OK");
        if (d) fails++;
    }
    // ---- tensor-core GEMMs on an NVF4 B (fp16 A): hgemv_nv (M <= 16) and hgemm_nv (tiles), against exact weights
    for (int kind = 0; kind < 2; kind++) {
        Nvf n = make_nvf(136, 96, 6, kind, 0);
        int N = n.rows, K = n.cols;
        for (int M : {7, 40}) {
            std::vector<u16> A(M * K); for (auto &v : A) v = emu_f2h(U(rng));
            std::vector<float> C(M * N), bias(N); for (auto &v : bias) v = U(rng);
            if (M <= 16) launch((N + 31) / 32, 1, 128, [&]() { hgemv_nv(A.data(), K, nullptr, n.blob.data(), K, M, N, K, C.data(), N, bias.data(), 0, nullptr, nullptr, nullptr, 0, 0.f, 0.f); });
            else launch((M + 127) / 128, (N + 127) / 128, 256, [&]() { hgemm_nv(A.data(), K, nullptr, n.blob.data(), K, M, N, K, C.data(), N, bias.data(), 0, nullptr, nullptr, nullptr, 0, 0.f, 0.f); });
            std::vector<double> want(M * N);
            for (int i = 0; i < M; i++) for (int r = 0; r < N; r++) { double s = 0; for (int j = 0; j < K; j++) s += wnvf(n, r, j) * emu_h2f(A[i * K + j]); want[i * N + r] = gref(n, s) + bias[r]; }
            char b[96]; snprintf(b, sizeof b, "%s kind %d M %d (+bias)", M <= 16 ? "hgemv_nv" : "hgemm_nv", kind, M); check(b, rel(C, want), 1e-6);
        }
    }
    printf(fails ? "EMU FAILED (%d)\n" : "EMU ALL OK\n", fails);
    return fails != 0;
}
