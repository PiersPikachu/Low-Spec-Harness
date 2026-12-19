//! keelcheck <vault> [ctx_tokens=300]: the KEEL hook on a real engine (any arch `open_cpu` runs).
//!  1. spec 0,0 (hook on, nothing coded): logits bit-identical to KEEL off
//!  2. each spec: context prefilled in batches, MARK, then 3 questions with REWIND + SETPOS between them;
//!     asking the first question again must give bit-identical logits (rewind is exact)
//!  3. logit error vs the exact cache, per spec (must grow as levels drop)
use cube_engine::{open_cpu, Backend, Options};
use cube_vault::Vault;

fn feed(e: &mut Box<dyn Backend>, toks: &[u32]) {
    let b = e.batch().max(1);
    for ch in toks.chunks(b) {
        e.forward(ch, 1, false).unwrap();
    }
}

fn ask(e: &mut Box<dyn Backend>, q: &[u32]) -> Vec<f32> {
    e.forward(q, 1, false).unwrap();
    e.logits().to_vec()
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let n: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
    d / n.max(1e-30)
}

fn argmax(a: &[f32]) -> usize {
    (0..a.len()).max_by(|&i, &j| a[i].partial_cmp(&a[j]).unwrap()).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nctx: usize = a.get(2).map_or(300, |x| x.parse().unwrap());
    let v = Vault::open(&a[1]).unwrap();
    let vocab = v.meta().vocab as u32;
    let mut opt = Options::default();
    opt.ctx = nctx + 64;
    opt.batch = 32;
    let mut e = open_cpu(v, opt).unwrap();
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) % vocab.min(2000)
    };
    let ctx: Vec<u32> = (0..nctx).map(|_| rnd()).collect();
    let qs: Vec<Vec<u32>> = (0..3).map(|_| (0..9).map(|_| rnd()).collect()).collect();
    let n = ctx.len();

    // reference: KEEL off
    let mut exact = vec![];
    for q in &qs {
        e.reset();
        feed(&mut e, &ctx);
        exact.push(ask(&mut e, q));
    }
    println!("{} | ctx {n} | vocab {vocab} | keel command: {:?}", a[1], e.keel(&["STATS"]));

    for spec in ["0,0", "32,32", "16,8", "16,4", "8,4", "4,3", "2,2", "u0.251,u1.092"] {
        e.reset();
        let r = e.keel(&["SET", spec]).unwrap();
        assert!(r.starts_with("OK"), "{r}");
        feed(&mut e, &ctx);
        e.keel(&["MARK"]);
        let mut got = vec![];
        for q in &qs {
            got.push(ask(&mut e, q));
            e.keel(&["REWIND"]);
            e.set_pos(n).unwrap();
        }
        let again = ask(&mut e, &qs[0]);
        e.keel(&["REWIND"]);
        let same = again == got[0];
        let errs: Vec<f64> = got.iter().zip(&exact).map(|(g, x)| rel(g, x)).collect();
        let top: usize = got.iter().zip(&exact).filter(|(g, x)| argmax(g) == argmax(x)).count();
        println!(
            "{spec:<14} rel logit err {:.2e} {:.2e} {:.2e} | same argmax {top}/3 | repeat bit-identical {same} | {}",
            errs[0], errs[1], errs[2], e.keel(&["STATS"]).unwrap()
        );
        if spec == "0,0" {
            assert!(errs.iter().all(|&x| x == 0.0), "hook with nothing coded changed the logits");
        }
        assert!(same, "rewind is not exact");
        e.keel(&["OFF"]);
    }
    println!("keelcheck OK");
}
