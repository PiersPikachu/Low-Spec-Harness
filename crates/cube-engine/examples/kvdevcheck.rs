//! kvdevcheck <vault> [ctx_tokens=300] [kv16=0]: the engine's KV-device wiring (`KvDevice`) against a host stand-in that
//! computes attention from exactly what the engine mirrors - exact rows, KEEL codes + scales + means - in f64. No GPU:
//! this checks puts, code emission, means, truncation and rewind, i.e. that a device fed only these streams can
//! reproduce the CPU engine. The GPU kernels themselves are checked against the same maths by `cube-gpu` example kvcheck.
//!   1. prompt attention on the device (prefill) vs the CPU engine; then the prompt again through the CPU in both
//!      (KEEL codes are a step function of the rows: the decode checks need identical rows)
//!   2. decode, KVDEV F16 vs KVDEV OFF
//!   3. KEEL 8,3 / 16,4 / 8,2 and post-RoPE 8,3,post / 4,3,post: AGE, decode, KVDEV KEEL vs the CPU decoding its dequantized rows; REWIND + AGE, again
//! kv16=0 (default): f32 cache, everything must agree to ~1e-6. kv16=1: the stand-in keeps fp16 rows as the GPU does;
//! exact rows are then the CPU cache's bits, but the CPU also rounds its dequantized KEEL rows to fp16 (the device
//! decodes the codes in f32), so KEEL decode agrees only to that rounding (tolerance 2e-3).
use cube_engine::backend::{KeelView, KvDevice};
use cube_engine::keel::{fwht, levels};
use cube_engine::kernels::{f16_to_f32, f32_to_f16};
use cube_engine::{Backend, Engine, Options};
use cube_vault::Vault;

struct HostKv {
    nkv: usize,
    hd: usize,
    nh: usize,
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// per layer: exact fp16 rows (k, v) by position; codes (lk, lv, kc, ks, vc, vs) by position; means
    ex: Vec<Vec<Option<(Vec<u16>, Vec<u16>)>>>,
    co: Vec<Vec<Option<(usize, usize, bool, Vec<u8>, Vec<u16>, Vec<u8>, Vec<u16>)>>>,
    mu: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    full: Vec<bool>,
    /// the engine's cache is f32 (not --kv16): keep exact rows in f32 too, so the comparison is exact maths
    exact_f32: bool,
    ex32: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>>,
    calls: [usize; 3],
}

impl HostKv {
    fn slot<T: Clone>(v: &mut Vec<Option<T>>, p: usize) -> &mut Option<T> {
        if v.len() <= p {
            v.resize(p + 1, None);
        }
        &mut v[p]
    }
}

impl KvDevice for HostKv {
    fn put(&mut self, l: usize, p: usize, k: &[f32], v: &[f32]) -> anyhow::Result<()> {
        assert!(self.full[l], "put on a ring layer {l}");
        if self.exact_f32 { self.ex32.resize(self.ex.len(), Vec::new()); *Self::slot(&mut self.ex32[l], p) = Some((k.to_vec(), v.to_vec())); }
        *Self::slot(&mut self.ex[l], p) = Some((k.iter().map(|&x| f32_to_f16(x)).collect(), v.iter().map(|&x| f32_to_f16(x)).collect()));
        Ok(())
    }
    fn put_coded(&mut self, l: usize, p: usize, lk: usize, lv: usize, post: bool, kc: &[u8], ks: &[f32], vc: &[u8], vs: &[f32]) -> anyhow::Result<()> {
        // the device keeps fp16 scales: keel.rs rounds them to fp16 already, so this must be exact
        let h: Vec<u16> = ks.iter().map(|&x| f32_to_f16(x)).collect();
        assert!(ks.iter().zip(&h).all(|(a, b)| f16_to_f32(*b) == *a), "KEEL scale not fp16-exact");
        *Self::slot(&mut self.co[l], p) = Some((lk, lv, post, kc.to_vec(), h, vc.to_vec(), vs.iter().map(|&x| f32_to_f16(x)).collect()));
        Ok(())
    }
    fn set_mu(&mut self, l: usize, mk: &[f32], mv: &[f32]) -> anyhow::Result<()> {
        self.mu[l] = Some((mk.to_vec(), mv.to_vec()));
        Ok(())
    }
    fn truncate(&mut self, p: usize) {
        for x in self.ex32.iter_mut() { x.truncate(p); }
        for l in 0..self.ex.len() {
            self.ex[l].truncate(p);
            self.co[l].truncate(p);
        }
    }
    fn reset(&mut self) {
        self.truncate(0);
        self.mu.iter_mut().for_each(|m| *m = None);
    }
    fn attn(&mut self, l: usize, q: &[f32], p0: usize, n: usize, keel: Option<KeelView>, sinks: Option<&[f32]>, scale: f32, out: &mut [f32]) -> anyhow::Result<bool> {
        let (nkv, hd, nh) = (self.nkv, self.hd, self.nh);
        let g = nh / nkv;
        let coded = keel.filter(|k| k.done > k.sinks);
        if coded.is_some() && self.mu[l].is_none() {
            return Ok(false);
        }
        for t in 0..n {
            let p = p0 + t;
            // rows of every position <= p
            let mut kr: Vec<Vec<f64>> = Vec::with_capacity(p + 1);
            let mut vr: Vec<Vec<f64>> = Vec::with_capacity(p + 1);
            for pp in 0..=p {
                let is_coded = coded.map_or(false, |k| pp >= k.sinks && pp < k.done);
                let (mut kk, mut vv) = (vec![0f64; nkv * hd], vec![0f64; nkv * hd]);
                if is_coded {
                    let Some(Some((lk, lv, post, kc, ks, vc, vs))) = self.co[l].get(pp) else { return Ok(false) };
                    let kv = coded.unwrap();
                    assert_eq!((*lk, *lv, *post), (kv.lk, kv.lv, kv.post));
                    let (lam_k, lam_v) = (levels(*lk).unwrap(), levels(*lv).unwrap());
                    let (mk, mv) = self.mu[l].as_ref().unwrap();
                    for h in 0..nkv {
                        let mut zk: Vec<f32> = (0..hd).map(|e| f16_to_f32(ks[h]) * lam_k[kc[h * hd + e] as usize]).collect();
                        let mut zv: Vec<f32> = (0..hd).map(|e| f16_to_f32(vs[h]) * lam_v[vc[h * hd + e] as usize]).collect();
                        fwht(&mut zk);
                        fwht(&mut zv);
                        let (cs, sn) = (&self.cos[pp * self.half..(pp + 1) * self.half], &self.sin[pp * self.half..(pp + 1) * self.half]);
                        let x: Vec<f32> = if *post {
                            // post-RoPE codes: H(s lambda) + R_p mu
                            let mut rmu = mk[h * hd..(h + 1) * hd].to_vec();
                            cube_engine::kernels::rope_head(&mut rmu, cs, sn);
                            (0..hd).map(|e| zk[e] + rmu[e]).collect()
                        } else {
                            let mut x: Vec<f32> = (0..hd).map(|e| zk[e] + mk[h * hd + e]).collect();
                            cube_engine::kernels::rope_head(&mut x, cs, sn);
                            x
                        };
                        for e in 0..hd {
                            kk[h * hd + e] = x[e] as f64;
                            vv[h * hd + e] = (zv[e] + mv[h * hd + e]) as f64;
                        }
                    }
                } else {
                    let Some(Some((k16, v16))) = self.ex[l].get(pp) else { return Ok(false) };
                    for i in 0..nkv * hd {
                        kk[i] = f16_to_f32(k16[i]) as f64;
                        vv[i] = f16_to_f32(v16[i]) as f64;
                    }
                    if let Some(Some((k3, v3))) = self.ex32.get(l).and_then(|x| x.get(pp)) { for i in 0..nkv*hd { kk[i] = k3[i] as f64; vv[i] = v3[i] as f64; } }
                }
                kr.push(kk);
                vr.push(vv);
            }
            for hh in 0..nh {
                let kvh = hh / g;
                let qh = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
                let sc: Vec<f64> = kr.iter().map(|k| (0..hd).map(|e| qh[e] as f64 * k[kvh * hd + e]).sum::<f64>() * scale as f64).collect();
                let snk = sinks.map(|s| s[hh] as f64);
                let mx = sc.iter().cloned().fold(snk.unwrap_or(-1e300), f64::max);
                let mut den = snk.map_or(0.0, |s| (s - mx).exp());
                let mut o = vec![0f64; hd];
                for (i, s) in sc.iter().enumerate() {
                    let w = (s - mx).exp();
                    den += w;
                    for e in 0..hd {
                        o[e] += w * vr[i][kvh * hd + e];
                    }
                }
                for e in 0..hd {
                    out[(t * nh + hh) * hd + e] = (o[e] / den) as f32;
                }
            }
        }
        self.calls[if n > 1 { 2 } else if coded.is_some() { 1 } else { 0 }] += 1;
        Ok(true)
    }
    fn describe(&self) -> String {
        format!("host stand-in: decode f16 {} KEEL {} prompt {}", self.calls[0], self.calls[1], self.calls[2])
    }
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let n: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
    d / n.max(1e-30)
}

fn feed(e: &mut Engine, toks: &[u32]) {
    let b = Backend::batch(e).max(1);
    for ch in toks.chunks(b) {
        e.forward(ch, 1, false).unwrap();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nctx: usize = a.get(2).map_or(300, |x| x.parse().unwrap());
    let kv16 = a.get(3).map_or(false, |x| x != "0");
    let keel_tol = if kv16 { 2e-3 } else { 1e-5 };
    let mut opt = Options::default();
    opt.ctx = nctx + 64;
    opt.batch = 32;
    opt.kv16 = kv16;
    let open = |opt: Options| Engine::open(Vault::open(&a[1]).unwrap(), opt).unwrap();
    let mut e = open(opt.clone());
    let m = Backend::meta(&e).clone();
    let full = e.full_layers();
    let (cos, sin, half) = e.rope_tables();
    let dev = HostKv {
        nkv: m.kv_heads,
        hd: m.head_dim,
        nh: m.heads,
        half,
        cos: cos.to_vec(),
        sin: sin.to_vec(),
        ex: vec![Vec::new(); m.layers],
        co: vec![Vec::new(); m.layers],
        mu: vec![None; m.layers],
        full: (0..m.layers).map(|l| full.contains(&l)).collect(),
        calls: [0; 3],
        ex32: Vec::new(),
        exact_f32: !kv16,
    };
    e.attach_kv_device(Box::new(dev));
    let mut r = open(opt.clone());
    let vocab = m.vocab as u32;
    let mut seed = 777u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) % vocab.min(2000)
    };
    let ctx: Vec<u32> = (0..nctx).map(|_| rnd()).collect();
    let next: Vec<u32> = (0..12).map(|_| rnd()).collect();
    println!("{} | ctx {nctx} | kv16 {kv16} | full-attention layers {:?}", a[1], full);
    let mut fail = false;
    let mut check = |what: &str, x: f64, tol: f64| {
        let ok = x <= tol;
        fail |= !ok;
        println!("  {what:<58} rel diff {x:.2e}  {}", if ok { "ok" } else { "FAIL" });
    };

    // 1. prompt on the device vs the CPU engine
    feed(&mut e, &ctx);
    feed(&mut r, &ctx);
    check("prompt attention (device) vs CPU, last logits", rel(e.logits(), r.logits()), 1e-5);
    println!("  {}", e.kvdev(&["STATS"]).unwrap());

    // the KEEL checks need bit-identical rows in both engines: the device's prompt attention rounds differently from
    // the CPU's (~1e-6), and KEEL codes are a step function of the rows - a value next to a decision boundary lands
    // in another level. So the prompt again, through the CPU path in both.
    e.reset();
    r.reset();
    assert!(e.kvdev(&["PREFILL", "OFF"]).unwrap().starts_with("OK"));
    feed(&mut e, &ctx);
    feed(&mut r, &ctx);
    check("prompt again, CPU attention in both: last logits", rel(e.logits(), r.logits()), 0.0);

    // 2. decode F16 vs CPU
    let decode = |e: &mut Engine, r: &mut Engine, mode: &str, tag: &str, check: &mut dyn FnMut(&str, f64, f64), tol: f64| {
        let n = e.pos();
        assert!(e.kvdev(&[mode]).unwrap().starts_with("OK"));
        let mut worst = 0f64;
        for &t in &next {
            e.forward(&[t], 1, false).unwrap();
            r.forward(&[t], 1, false).unwrap();
            worst = worst.max(rel(e.logits(), r.logits()));
        }
        check(&format!("{tag}: decode {} tokens, worst step", next.len()), worst, tol);
        e.set_pos(n).unwrap();
        r.set_pos(n).unwrap();
        assert!(e.kvdev(&["OFF"]).unwrap().starts_with("OK"));
    };
    decode(&mut e, &mut r, "F16", "KVDEV F16 vs CPU", &mut check, 1e-5);

    // 3. KEEL: the CPU decoding its dequantized rows vs the device decoding from the codes
    for spec in ["8,3", "16,4", "8,2", "8,3,post", "4,3,post", "8,3,post8"] {
        for x in [&mut e, &mut r] {
            assert!(x.keel(&["SET", spec]).unwrap().starts_with("OK"), "KEEL SET");
            assert!(x.keel(&["MARK"]).unwrap().starts_with("OK"));
            let s = x.keel(&["AGE"]).unwrap();
            assert!(s.starts_with("OK age"), "{s}");
        }
        decode(&mut e, &mut r, "KEEL", &format!("KVDEV KEEL {spec} vs CPU KEEL"), &mut check, keel_tol);
        // a 6-token prompt over the coded rows (a question after compression): device token by token vs CPU
        {
            let n0 = e.pos();
            assert!(e.kvdev(&["KEEL"]).unwrap().starts_with("OK"));
            e.forward(&next[..6], 1, false).unwrap();
            r.forward(&next[..6], 1, false).unwrap();
            check(&format!("KVDEV KEEL {spec}: 6-token prompt over coded rows"), rel(e.logits(), r.logits()), keel_tol);
            assert!(e.kvdev(&["OFF"]).unwrap().starts_with("OK"));
            e.set_pos(n0).unwrap();
            r.set_pos(n0).unwrap();
        }
        // rewind (restores the exact rows), again with a fresh coding
        for x in [&mut e, &mut r] {
            assert!(x.keel(&["REWIND"]).unwrap().starts_with("OK"));
            let n = x.pos();
            x.set_pos(n).unwrap();
            assert!(x.keel(&["AGE"]).unwrap().starts_with("OK"));
        }
        decode(&mut e, &mut r, "KEEL", &format!("KVDEV KEEL {spec} after REWIND + AGE"), &mut check, keel_tol);
        for x in [&mut e, &mut r] {
            assert!(x.keel(&["REWIND"]).unwrap().starts_with("OK"));
            assert!(x.keel(&["OFF"]).unwrap().starts_with("OK"));
        }
        decode(&mut e, &mut r, "F16", &format!("KVDEV F16 after KEEL {spec} REWIND + OFF"), &mut check, 1e-5);
    }
    // 4. more prompt after all that (on the device again), then decode
    assert!(e.kvdev(&["PREFILL", "ON"]).unwrap().starts_with("OK"));
    let more: Vec<u32> = (0..40).map(|i| ctx[i]).collect();
    feed(&mut e, &more);
    feed(&mut r, &more);
    check("second prompt chunk (device) vs CPU", rel(e.logits(), r.logits()), 1e-5);
    decode(&mut e, &mut r, "F16", "KVDEV F16 after it", &mut check, 1e-5);
    let st = e.kvdev(&["STATS"]).unwrap();
    println!("  {st}");
    if st.contains("fallbacks 0 ") {
        println!("  no fallbacks");
    } else {
        println!("  FAIL: decode fell back to the CPU");
        fail = true;
    }
    println!("{}", if fail { "kvdevcheck FAILED" } else { "kvdevcheck OK" });
    std::process::exit(fail as i32);
}
