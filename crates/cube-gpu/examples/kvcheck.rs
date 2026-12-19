//! kvcheck [contexts=2048,8192,32768]: the KV device's kernels on this GPU, at gpt-oss-20b's attention shape
//! (64 query heads, 8 KV heads, head dim 64, learned sinks), without loading a model.
//!   1. correctness at the first context: f16 decode, KEEL decode (8,3 / 16,4 / 8,2: rows coded by keel.rs, packed by
//!      GpuKv) and prompt attention, each against an f64 reference over the same rows; PASS needs rel error < 1e-4.
//!      The same KEEL specs with keys coded after RoPE ("KEELp", tensor-core kernel, fp16 operands): < 1e-3
//!   2. speed at every context: one layer's decode attention, f16 vs KEEL, as the engine calls it (query upload, three
//!      kernels, output download, synchronized), and the per-token figure for gpt-oss's 12 full-attention layers
use cube_engine::backend::{KeelView, KvDevice};
use cube_engine::keel::{code_into, code_into_t, fwht, Q};
use cube_engine::kernels::{f16_to_f32, f32_to_f16, rope_head};
use cube_gpu::GpuKv;
use std::time::Instant;

const NKV: usize = 8;
const NH: usize = 64;
const HD: usize = 64;
const HALF: usize = 32;
const S: usize = 4;
const W: usize = 64;
/// RTX 3060 Laptop GPU: 192-bit GDDR6 at 14 Gb/s
const PEAK: f64 = 336.0;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()) as f32
    }
}

/// reference attention of one token at position p over rows given as f64 (k post-RoPE), with sinks
fn reference(q: &[f32], k: &dyn Fn(usize, usize) -> Vec<f64>, v: &dyn Fn(usize, usize) -> Vec<f64>, p: usize, sinks: &[f32], scale: f32) -> Vec<f64> {
    let g = NH / NKV;
    let mut out = vec![0f64; NH * HD];
    for kvh in 0..NKV {
        let ks: Vec<Vec<f64>> = (0..=p).map(|pp| k(pp, kvh)).collect();
        let vs: Vec<Vec<f64>> = (0..=p).map(|pp| v(pp, kvh)).collect();
        for gg in 0..g {
            let hh = kvh * g + gg;
            let qh = &q[hh * HD..(hh + 1) * HD];
            let sc: Vec<f64> = ks.iter().map(|kk| (0..HD).map(|e| qh[e] as f64 * kk[e]).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(sinks[hh] as f64, f64::max);
            let mut den = (sinks[hh] as f64 - mx).exp();
            let o = &mut out[hh * HD..(hh + 1) * HD];
            for (i, s) in sc.iter().enumerate() {
                let w = (s - mx).exp();
                den += w;
                for e in 0..HD {
                    o[e] += w * vs[i][e];
                }
            }
            o.iter_mut().for_each(|x| *x /= den);
        }
    }
    out
}

fn rel(a: &[f32], b: &[f64]) -> f64 {
    let n: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    let d: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum::<f64>().sqrt();
    d / n.max(1e-30)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ctxs: Vec<usize> = a.get(1).map_or("2048,8192,32768".into(), |s| s.clone()).split(',').map(|x| x.parse().unwrap()).collect();
    let cap = ctxs.iter().max().unwrap() + 256;
    let kvd = NKV * HD;
    // RoPE tables (theta 150000, like gpt-oss without YaRN scaling)
    let (mut cos, mut sin) = (vec![0f32; cap * HALF], vec![0f32; cap * HALF]);
    for p in 0..cap {
        for i in 0..HALF {
            let ang = p as f64 * 150000f64.powf(-((2 * i) as f64) / HD as f64);
            cos[p * HALF + i] = ang.cos() as f32;
            sin[p * HALF + i] = ang.sin() as f32;
        }
    }
    let mut dev = match GpuKv::open(1, &[0], NKV, HD, NH, cap, &cos, &sin, HALF) {
        Ok(d) => d,
        Err(e) => {
            println!("kvcheck FAILED: no KV device: {e:#}");
            std::process::exit(1);
        }
    };
    let mut rng = Rng(2024);
    // pre-RoPE keys with per-channel offsets (what KEEL's mean removal is for), values, queries, sinks
    let off: Vec<f32> = (0..kvd).map(|_| 2.0 * rng.n()).collect();
    let kpre: Vec<f32> = (0..cap * kvd).map(|i| off[i % kvd] + rng.n()).collect();
    let vals: Vec<f32> = (0..cap * kvd).map(|_| rng.n()).collect();
    let mut kpost = kpre.clone();
    for p in 0..cap {
        for h in 0..NKV {
            let o = p * kvd + h * HD;
            rope_head(&mut kpost[o..o + HD], &cos[p * HALF..(p + 1) * HALF], &sin[p * HALF..(p + 1) * HALF]);
        }
    }
    let q: Vec<f32> = (0..64 * NH * HD).map(|_| 0.5 * rng.n()).collect();
    let sinks: Vec<f32> = (0..NH).map(|_| rng.n()).collect();
    let scale = 1.0 / (HD as f32).sqrt();
    let mut out = vec![0f32; 64 * NH * HD];
    let mut fail = false;
    let gpu_name = dev.describe();
    println!("{}", gpu_name.split('|').next().unwrap_or(""));

    let maxl = *ctxs.iter().max().unwrap();
    for p in 0..maxl + 64 {
        dev.put(0, p, &kpost[p * kvd..(p + 1) * kvd], &vals[p * kvd..(p + 1) * kvd]).unwrap();
    }
    let f16row = |x: &[f32], pp: usize, h: usize| -> Vec<f64> { x[pp * kvd + h * HD..pp * kvd + (h + 1) * HD].iter().map(|&y| f16_to_f32(f32_to_f16(y)) as f64).collect() };

    // KEEL codes of rows [S, done) for one spec; returns the dequantized pre-mean rows (for the reference) and the means
    // post: keys coded after RoPE, y = H(k_post - R_p mu); the returned dk is then the dequantized y (add R_p mu back)
    let code_rows = |dev: &mut GpuKv, lk: usize, lv: usize, post: bool, done: usize, vals: &[f32], vt: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut mk = vec![0f64; kvd];
        let mut mv = vec![0f64; kvd];
        let nrow = (done.min(S + 4096) - S) as f64;
        for p in S..done.min(S + 4096) {
            for i in 0..kvd {
                mk[i] += kpre[p * kvd + i] as f64 / nrow;
                mv[i] += vals[p * kvd + i] as f64 / nrow;
            }
        }
        let (mk, mv): (Vec<f32>, Vec<f32>) = (mk.iter().map(|&x| x as f32).collect(), mv.iter().map(|&x| x as f32).collect());
        let mut dk = vec![0f32; cap * kvd];
        let mut dv = vec![0f32; cap * kvd];
        let (mut kc, mut vc) = (vec![0u8; kvd], vec![0u8; kvd]);
        let (mut ks, mut vs) = (vec![0f32; NKV], vec![0f32; NKV]);
        for p in S..done {
            for h in 0..NKV {
                let o = p * kvd + h * HD;
                let mut x: Vec<f32> = if post {
                    let mut rmu = mk[h * HD..(h + 1) * HD].to_vec();
                    rope_head(&mut rmu, &cos[p * HALF..(p + 1) * HALF], &sin[p * HALF..(p + 1) * HALF]);
                    (0..HD).map(|e| kpost[o + e] - rmu[e]).collect()
                } else {
                    (0..HD).map(|e| kpre[o + e] - mk[h * HD + e]).collect()
                };
                ks[h] = code_into(&mut x, Q::Levels(lk), &mut kc[h * HD..(h + 1) * HD]);
                dk[o..o + HD].copy_from_slice(&x);
                let mut y: Vec<f32> = (0..HD).map(|e| vals[o + e] - mv[h * HD + e]).collect();
                vs[h] = code_into_t(&mut y, Q::Levels(lv), &mut vc[h * HD..(h + 1) * HD], vt);
                dv[o..o + HD].copy_from_slice(&y);
            }
            dev.put_coded(0, p, lk, lv, post, &kc, &ks, &vc, &vs).unwrap();
        }
        dev.set_mu(0, &mk, &mv).unwrap();
        (dk, dv, mk, mv)
    };

    // 1. correctness at the first context
    let l0 = ctxs[0];
    let p = l0 - 1;
    let ok = dev.attn(0, &q[..NH * HD], p, 1, None, Some(&sinks), scale, &mut out).unwrap();
    let r = reference(&q[..NH * HD], &|pp, h| f16row(&kpost, pp, h), &|pp, h| f16row(&vals, pp, h), p, &sinks, scale);
    let e = rel(&out[..NH * HD], &r);
    fail |= !ok || e > 1e-4;
    println!("check f16 decode at {l0}: rel error {e:.2e} {}", if ok && e <= 1e-4 { "ok" } else { "FAIL" });
    // tensor-core kernel (post-RoPE keys): fp16 operands (query transform, mean coefficients, RoPE rows, P) -> ~1e-4
    for (lk, lv, post, old) in [(8, 3, false, false), (16, 4, false, false), (8, 2, false, false), (8, 3, true, true), (16, 4, true, true), (8, 2, true, true), (8, 3, true, false), (16, 4, true, false), (8, 2, true, false)] {
        dev.keelp_old = old;
        // post-RoPE: fp16 operands (query transform, mean coefficients, RoPE rows, P); the error grows with the context
        // (kv_keelp and KEEL-B give the same error)
        let tol = if post { 2e-3 } else { 1e-4 };
        let done = p + 1 - W;
        let (dk, dv, mk, mv) = code_rows(&mut dev, lk, lv, post, done, &vals, true);
        let kv = KeelView { sinks: S, done, lk, lv, post };
        let ok = dev.attn(0, &q[..NH * HD], p, 1, Some(kv), Some(&sinks), scale, &mut out).unwrap();
        let kref = |pp: usize, h: usize| -> Vec<f64> {
            if pp >= S && pp < done {
                let o = pp * kvd + h * HD;
                let (cs, sn) = (&cos[pp * HALF..(pp + 1) * HALF], &sin[pp * HALF..(pp + 1) * HALF]);
                if post {
                    let mut rmu = mk[h * HD..(h + 1) * HD].to_vec();
                    rope_head(&mut rmu, cs, sn);
                    (0..HD).map(|e| (dk[o + e] + rmu[e]) as f64).collect()
                } else {
                    let mut x: Vec<f32> = (0..HD).map(|e| dk[o + e] + mk[h * HD + e]).collect();
                    rope_head(&mut x, cs, sn);
                    x.iter().map(|&y| y as f64).collect()
                }
            } else {
                f16row(&kpost, pp, h)
            }
        };
        let vref = |pp: usize, h: usize| -> Vec<f64> {
            if pp >= S && pp < done {
                let o = pp * kvd + h * HD;
                (0..HD).map(|e| (dv[o + e] + mv[h * HD + e]) as f64).collect()
            } else {
                f16row(&vals, pp, h)
            }
        };
        let r = reference(&q[..NH * HD], &kref, &vref, p, &sinks, scale);
        let e = rel(&out[..NH * HD], &r);
        fail |= !ok || e > tol;
        let tag = if post && old { " post-RoPE (kv_keelp, tensor cores)" } else if post { " post-RoPE (KEEL-B, tensor cores)" } else { "" };
        dev.keelp_old = false;
        println!("check KEEL {lk},{lv}{tag} decode at {l0}: rel error {e:.2e} {}", if !ok { "FAIL (fell back)" } else if e <= tol { "ok" } else { "FAIL" });
    }
    // prompt: 64 tokens ending at l0
    let n = 64;
    let p0 = l0 - n;
    let ok = dev.attn(0, &q[..n * NH * HD], p0, n, None, Some(&sinks), scale, &mut out).unwrap();
    let mut worst = 0f64;
    for t in [0, 17, 63] {
        let r = reference(&q[t * NH * HD..(t + 1) * NH * HD], &|pp, h| f16row(&kpost, pp, h), &|pp, h| f16row(&vals, pp, h), p0 + t, &sinks, scale);
        worst = worst.max(rel(&out[t * NH * HD..(t + 1) * NH * HD], &r));
    }
    fail |= !ok || worst > 1e-4;
    println!("check prompt attention ({n} tokens at {p0}): worst rel error {worst:.2e} {}", if ok && worst <= 1e-4 { "ok" } else { "FAIL" });

    // 1b. H folded into W_v / W_o: V rows arrive in the Hadamard domain (V' = H V per head), KEEL codes V without the
    // transforms, kv_reduce skips the inverse; the output is H att - checked against the f64 reference over the H-domain
    // rows (attention is linear in V)
    let mut valsh = vals.clone();
    for r in valsh.chunks_mut(HD) {
        fwht(r);
    }
    for p in 0..maxl + 64 {
        dev.put(0, p, &kpost[p * kvd..(p + 1) * kvd], &valsh[p * kvd..(p + 1) * kvd]).unwrap();
    }
    dev.fold = true;
    {
        let ok = dev.attn(0, &q[..NH * HD], p, 1, None, Some(&sinks), scale, &mut out).unwrap();
        let r = reference(&q[..NH * HD], &|pp, h| f16row(&kpost, pp, h), &|pp, h| f16row(&valsh, pp, h), p, &sinks, scale);
        let e = rel(&out[..NH * HD], &r);
        fail |= !ok || e > 1e-4;
        println!("check folded f16 decode at {l0}: rel error {e:.2e} {}", if ok && e <= 1e-4 { "ok" } else { "FAIL" });
    }
    for (lk, lv, post) in [(8, 3, false), (8, 3, true), (16, 4, true)] {
        let tol = if post { 2e-3 } else { 1e-4 };
        let done = p + 1 - W;
        let (dk, dv, mk, mv) = code_rows(&mut dev, lk, lv, post, done, &valsh, false);
        let kv = KeelView { sinks: S, done, lk, lv, post };
        let ok = dev.attn(0, &q[..NH * HD], p, 1, Some(kv), Some(&sinks), scale, &mut out).unwrap();
        let kref = |pp: usize, h: usize| -> Vec<f64> {
            if pp >= S && pp < done {
                let o = pp * kvd + h * HD;
                let (cs, sn) = (&cos[pp * HALF..(pp + 1) * HALF], &sin[pp * HALF..(pp + 1) * HALF]);
                if post {
                    let mut rmu = mk[h * HD..(h + 1) * HD].to_vec();
                    rope_head(&mut rmu, cs, sn);
                    (0..HD).map(|e| (dk[o + e] + rmu[e]) as f64).collect()
                } else {
                    let mut x: Vec<f32> = (0..HD).map(|e| dk[o + e] + mk[h * HD + e]).collect();
                    rope_head(&mut x, cs, sn);
                    x.iter().map(|&y| y as f64).collect()
                }
            } else {
                f16row(&kpost, pp, h)
            }
        };
        let vref = |pp: usize, h: usize| -> Vec<f64> {
            if pp >= S && pp < done {
                let o = pp * kvd + h * HD;
                (0..HD).map(|e| (dv[o + e] + mv[h * HD + e]) as f64).collect()
            } else {
                f16row(&valsh, pp, h)
            }
        };
        let r = reference(&q[..NH * HD], &kref, &vref, p, &sinks, scale);
        let e = rel(&out[..NH * HD], &r);
        fail |= !ok || e > tol;
        println!("check folded KEEL {lk},{lv}{} decode at {l0} (no inverse transform): rel error {e:.2e} {}", if post { " post-RoPE (KEEL-B)" } else { "" }, if !ok { "FAIL (fell back)" } else if e <= tol { "ok" } else { "FAIL" });
    }
    dev.fold = false;
    for p in 0..maxl + 64 {
        dev.put(0, p, &kpost[p * kvd..(p + 1) * kvd], &vals[p * kvd..(p + 1) * kvd]).unwrap();
    }

    // 2. speed
    println!("\ndecode attention of one layer. call = as the engine calls it (query up, kernels, output down, synchronized);");
    println!("kernels = the three kernels alone (back to back, (time of 1+R launches - time of 1) / R); x12 = gpt-oss's full-attention");
    println!("layers per token; GB/s = KV bytes read / kernel time (codes, scales and exact rows; not the RoPE table)");
    println!("f16 xN: exact-row kernel splits for N blocks per SM; KEEL-B xN: N blocks per SM; % of peak: GB/s against {PEAK} GB/s");
    println!("{:>7} | {:<14} | {:>9} | {:>10} | {:>12} | {:>11} | {:>7} | {:>6}", "context", "mode", "us call", "us kernels", "ms/token x12", "KV MB/layer", "GB/s", "% peak");
    let reps = 200;
    for &l in &ctxs {
        let p = l - 1;
        // (name, rows, f16 blocks per SM, KEEL-B blocks per SM, old post-RoPE kernel)
        let mut modes: Vec<(String, Option<KeelView>, usize, usize, bool)> = Vec::new();
        for b in [4, 8, 16, 32] {
            modes.push((format!("f16 x{b}"), None, b, 0, false));
        }
        let kv = |lk: usize, lv: usize, post: bool| Some(KeelView { sinks: S, done: p + 1 - W, lk, lv, post });
        modes.push(("KEEL 8,3".into(), kv(8, 3, false), 4, 0, false));
        modes.push(("KEELp 8,3".into(), kv(8, 3, true), 4, 0, true));
        for b in [1, 2, 3, 4] {
            modes.push((format!("KEEL-B 8,3 x{b}"), kv(8, 3, true), 4, b, false));
        }
        modes.push(("KEEL-B 16,4".into(), kv(16, 4, true), 4, 2, false));
        modes.push(("KEEL-B 8,2".into(), kv(8, 2, true), 4, 2, false));
        let sms = dev.sms();
        let mut coded: Option<(usize, usize, bool)> = None;
        for (name, kv, fb, kb, old) in modes {
            dev.f16_bpsm = fb;
            dev.keelb_blocks = kb * sms;
            dev.keelp_old = old;
            if let Some(k) = kv {
                if coded != Some((k.lk, k.lv, k.post)) {
                    code_rows(&mut dev, k.lk, k.lv, k.post, k.done, &vals, true);
                    coded = Some((k.lk, k.lv, k.post));
                }
            }
            let mut run = || dev.attn(0, &q[..NH * HD], p, 1, kv, Some(&sinks), scale, &mut out).unwrap();
            for _ in 0..10 {
                run();
            }
            let t0 = Instant::now();
            for _ in 0..reps {
                assert!(run(), "attention fell back");
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            // kernel time: one call with R extra launches vs one call
            let r = 50;
            let one = {
                let t = Instant::now();
                for _ in 0..20 {
                    dev.attn(0, &q[..NH * HD], p, 1, kv, Some(&sinks), scale, &mut out).unwrap();
                }
                t.elapsed().as_secs_f64() * 1e6 / 20.0
            };
            dev.kernel_repeat = r + 1;
            let many = {
                let t = Instant::now();
                for _ in 0..4 {
                    dev.attn(0, &q[..NH * HD], p, 1, kv, Some(&sinks), scale, &mut out).unwrap();
                }
                t.elapsed().as_secs_f64() * 1e6 / 4.0
            };
            dev.kernel_repeat = 1;
            let uk = ((many - one) / r as f64).max(0.0);
            let mb = match kv {
                None => (l * kvd * 4) as f64 / 1e6,
                Some(k) => ((k.done - S) as f64 * (kvd as f64 * (4 + if k.lv <= 4 { 2 } else { 4 }) as f64 / 8.0 + NKV as f64 * 4.0) + (S + l - k.done) as f64 * kvd as f64 * 4.0) / 1e6,
            };
            let gbs = mb * 1e3 / uk.max(1e-3);
            println!("{l:>7} | {name:<14} | {us:>9.1} | {uk:>10.1} | {:>12.2} | {mb:>11.2} | {gbs:>7.1} | {:>5.1}%", us * 12.0 / 1e3, 100.0 * gbs / PEAK);
        }
    }
    println!("\n{}", if fail { "kvcheck FAILED" } else { "kvcheck OK" });
    std::process::exit(fail as i32);
}
