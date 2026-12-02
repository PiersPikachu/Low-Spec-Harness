//! Precision gate for size levels (`cube gate`): what a q8 / q6 / q5 / q4 vault does to the model's OUTPUT, measured
//! against the lossless vault of the same model on fixed text.
//!
//! Both engines read the same tokens (teacher-forced, in chunks: one weight pass per chunk) and give logits at every
//! position. Per position: KL(lossless || level) in nats, whether the top token agrees, and the negative log-likelihood of
//! the actual next token under each (-> perplexity). The level passes if mean KL <= its limit and top-token agreement
//! >= its limit. The result can be written into the level vault (`Precision`); the engine refuses a vault whose gate
//! failed unless told otherwise.

use anyhow::{ensure, Context, Result};
use cube_engine::{Engine, Options};
use cube_vault::{meta::Precision, Vault};
use std::path::Path;

/// Built-in text (original writing: narrative, technical prose, Python, arithmetic Q&A, meeting notes).
pub const BUILTIN_TEXT: &str = include_str!("gate_text.txt");

/// (max mean KL in nats, min top-token agreement) per level.
pub fn limits(level: &str) -> Option<(f64, f64)> {
    match level {
        "q8" => Some((0.001, 0.99)),
        "q6" => Some((0.005, 0.98)),
        "q5" => Some((0.01, 0.97)),
        "q4" => Some((0.03, 0.95)),
        _ => None,
    }
}

pub struct GateOpts {
    pub tokens: usize,
    pub chunk: usize,
    pub engine: Options,
    /// None: built-in text
    pub text_file: Option<String>,
}

/// log-sum-exp in f64
fn lse(x: &[f32]) -> f64 {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b
}

/// Measure every level vault in `levels` against `reference` (the lossless vault). The reference runs ONCE: its
/// logits for all positions are kept in RAM (tokens x vocab f32) and its engine is closed before the levels open.
pub fn run(reference: &Path, levels: &[&Path], g: &GateOpts, log: &dyn Fn(&str)) -> Result<Vec<Precision>> {
    let rv = Vault::open(reference)?;
    let rm = rv.meta().clone();
    ensure!(rm.level.is_none() && !rm.lossy, "the reference (first vault) must be the lossless vault");
    let text = match &g.text_file {
        Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {f}"))?,
        None => BUILTIN_TEXT.to_string(),
    };
    let tok = crate::template::Tok::from_vault(&rv)?;
    let mut ids = tok.encode(&text)?;
    ensure!(ids.len() >= 16, "the text gives only {} tokens", ids.len());
    ids.truncate(g.tokens.max(16));
    let n = ids.len();
    let vocab = rm.vocab;
    let mut o = g.engine.clone();
    o.ctx = o.ctx.max(n + 8);
    o.batch = g.chunk.max(1);
    // resident_mb < 0: pin what the app would (free RAM - 1.5 GB - KV, x 0.8), measured as each engine opens
    let auto = |v: &Vault, o: &Options| -> Options {
        let mut o = o.clone();
        if o.resident_mb < 0.0 {
            let kv = crate::hw::kv_bytes(v.meta(), o.ctx, o.kv16) / 1e6;
            o.resident_mb = ((crate::hw::ram_mb().1 - 1500.0 - kv).max(0.0)) * 0.8;
        }
        o
    };
    // pass 1: the reference, every position's logits (the last token has no next token: n-1 positions)
    let m = n - 1;
    let mut rl = vec![0f32; m * vocab];
    {
        let ro = auto(&rv, &o);
        let mut re = Engine::open(rv, ro)?;
        let mut p = 0;
        while p < n {
            let ch = &ids[p..(p + g.chunk).min(n)];
            re.forward(ch, 2, false)?;
            for t in 0..ch.len() {
                if p + t < m {
                    rl[(p + t) * vocab..(p + t + 1) * vocab].copy_from_slice(&re.all_logits[t * vocab..(t + 1) * vocab]);
                }
            }
            p += ch.len();
            log(&format!("lossless: {p}/{n} tokens"));
        }
    }
    let (mut zr, mut nll_r, mut top_r) = (vec![0f64; m], 0f64, vec![0usize; m]);
    for i in 0..m {
        let r = &rl[i * vocab..(i + 1) * vocab];
        zr[i] = lse(r);
        top_r[i] = argmax(r);
        nll_r += zr[i] - r[ids[i + 1] as usize] as f64;
    }
    let mut out = Vec::new();
    for lp in levels {
        let lv = Vault::open(lp)?;
        let lm = lv.meta().clone();
        let name = lm.level.clone().with_context(|| format!("{} is not a size level (cube level / cube pack --level)", lp.display()))?;
        ensure!(lm.arch == rm.arch && lm.layers == rm.layers && lm.hidden == rm.hidden && lm.vocab == rm.vocab, "{} is not the same model as the reference", lp.display());
        let (lim_kl, lim_top1) = limits(&name).context("no limits for this level")?;
        let lo = auto(&lv, &o);
        let mut le = Engine::open_ungated(lv, lo)?;
        let (mut kls, mut agree, mut nll_l) = (Vec::with_capacity(m), 0usize, 0f64);
        let mut p = 0;
        while p < n {
            let ch = &ids[p..(p + g.chunk).min(n)];
            le.forward(ch, 2, false)?;
            for t in 0..ch.len() {
                let i = p + t;
                if i >= m {
                    break;
                }
                let r = &rl[i * vocab..(i + 1) * vocab];
                let l = &le.all_logits[t * vocab..(t + 1) * vocab];
                let zl = lse(l);
                let mut kl = 0f64;
                for j in 0..vocab {
                    let lr = r[j] as f64 - zr[i];
                    kl += lr.exp() * (lr - (l[j] as f64 - zl));
                }
                kls.push(kl.max(0.0));
                agree += usize::from(top_r[i] == argmax(l));
                nll_l += zl - l[ids[i + 1] as usize] as f64;
            }
            p += ch.len();
            log(&format!("{name}: {p}/{n} tokens"));
        }
        let mean_kl = kls.iter().sum::<f64>() / m as f64;
        let mut s = kls.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p99 = s[((m as f64 * 0.99).ceil() as usize).min(m) - 1];
        let top1 = agree as f64 / m as f64;
        out.push(Precision {
            reference: reference.file_name().map_or(String::new(), |x| x.to_string_lossy().into_owned()),
            text: g.text_file.as_deref().map_or("built-in v1".into(), |f| Path::new(f).file_name().map_or(f.to_string(), |x| x.to_string_lossy().into_owned())),
            tokens: n,
            mean_kl,
            p99_kl: p99,
            max_kl: *s.last().unwrap(),
            top1,
            ppl_ref: (nll_r / m as f64).exp(),
            ppl: (nll_l / m as f64).exp(),
            limit_kl: lim_kl,
            limit_top1: lim_top1,
            passed: mean_kl <= lim_kl && top1 >= lim_top1,
        });
    }
    Ok(out)
}

/// Write the certificate into the level vault's manifest (folder vaults; the data file is not touched).
pub fn write(level: &Path, p: &Precision) -> Result<()> {
    let v = Vault::open(level)?;
    ensure!(!v.single_file(), "single-file vault: write the certificate before converting (cube convert --single)");
    let mut man = v.manifest.clone();
    man.meta.precision = Some(p.clone());
    man.write(&level.join(cube_vault::MANIFEST))
}

pub fn describe(p: &Precision) -> String {
    format!(
        "{}: mean KL {:.5} nats (limit {}), p99 {:.4}, max {:.3}; top token agrees {:.1}% (limit {:.0}%); perplexity {:.3} vs lossless {:.3} ({:+.2}%); {} tokens of {}, against {}",
        if p.passed { "PASS" } else { "FAIL" },
        p.mean_kl,
        p.limit_kl,
        p.p99_kl,
        p.max_kl,
        100.0 * p.top1,
        100.0 * p.limit_top1,
        p.ppl,
        p.ppl_ref,
        100.0 * (p.ppl / p.ppl_ref - 1.0),
        p.tokens,
        p.text,
        p.reference
    )
}

/// How well a draft model predicts the reference (`cube draftcheck`): teacher-forced on the same text, per position,
/// whether the reference's top token is among the draft's top 1 / 2 / 3 / 4 tokens. top[0] is the share of greedy
/// guesses a chain draft gets right; top[k-1] is what a tree offering k candidates per position would catch.
pub struct Agreement {
    pub name: String,
    pub tokens: usize,
    pub top: [f64; 4],
    pub mean_kl: f64,
}

/// Any vault with the same vocabulary can be a draft (a smaller model of the same family, or a size level).
pub fn agreement(reference: &Path, drafts: &[&Path], g: &GateOpts, log: &dyn Fn(&str)) -> Result<Vec<Agreement>> {
    let rv = Vault::open(reference)?;
    let rm = rv.meta().clone();
    let text = match &g.text_file {
        Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {f}"))?,
        None => BUILTIN_TEXT.to_string(),
    };
    let tok = crate::template::Tok::from_vault(&rv)?;
    let mut ids = tok.encode(&text)?;
    ensure!(ids.len() >= 16, "the text gives only {} tokens", ids.len());
    ids.truncate(g.tokens.max(16));
    let n = ids.len();
    let m = n - 1;
    let vocab = rm.vocab;
    let mut o = g.engine.clone();
    o.ctx = o.ctx.max(n + 8);
    o.batch = g.chunk.max(1);
    let auto = |v: &Vault, o: &Options| -> Options {
        let mut o = o.clone();
        if o.resident_mb < 0.0 {
            let kv = crate::hw::kv_bytes(v.meta(), o.ctx, o.kv16) / 1e6;
            o.resident_mb = ((crate::hw::ram_mb().1 - 1500.0 - kv).max(0.0)) * 0.8;
        }
        o
    };
    let mut rl = vec![0f32; m * vocab];
    {
        let ro = auto(&rv, &o);
        let mut re = Engine::open(rv, ro)?;
        let mut p = 0;
        while p < n {
            let ch = &ids[p..(p + g.chunk).min(n)];
            re.forward(ch, 2, false)?;
            for t in 0..ch.len() {
                if p + t < m {
                    rl[(p + t) * vocab..(p + t + 1) * vocab].copy_from_slice(&re.all_logits[t * vocab..(t + 1) * vocab]);
                }
            }
            p += ch.len();
            log(&format!("reference: {p}/{n} tokens"));
        }
    }
    let top_r: Vec<usize> = (0..m).map(|i| argmax(&rl[i * vocab..(i + 1) * vocab])).collect();
    let zr: Vec<f64> = (0..m).map(|i| lse(&rl[i * vocab..(i + 1) * vocab])).collect();
    let mut out = Vec::new();
    for dp in drafts {
        let dv = Vault::open(dp)?;
        ensure!(dv.meta().vocab == vocab, "{}: vocabulary {} != the reference's {vocab}", dp.display(), dv.meta().vocab);
        let name = dp.file_name().map_or(String::new(), |x| x.to_string_lossy().into_owned());
        let dopt = auto(&dv, &o);
        let mut de = Engine::open_ungated(dv, dopt)?;
        let (mut hit, mut kls) = ([0usize; 4], 0f64);
        let mut p = 0;
        while p < n {
            let ch = &ids[p..(p + g.chunk).min(n)];
            de.forward(ch, 2, false)?;
            for t in 0..ch.len() {
                let i = p + t;
                if i >= m {
                    break;
                }
                let l = &de.all_logits[t * vocab..(t + 1) * vocab];
                // rank of the reference's top token among the draft's logits (ties counted against the draft)
                let x = l[top_r[i]];
                let rank = l.iter().filter(|&&v| v > x).count();
                for k in 0..4 {
                    hit[k] += usize::from(rank <= k);
                }
                let r = &rl[i * vocab..(i + 1) * vocab];
                let zl = lse(l);
                let mut kl = 0f64;
                for j in 0..vocab {
                    let lr = r[j] as f64 - zr[i];
                    kl += lr.exp() * (lr - (l[j] as f64 - zl));
                }
                kls += kl.max(0.0);
            }
            p += ch.len();
            log(&format!("{name}: {p}/{n} tokens"));
        }
        out.push(Agreement { name, tokens: n, top: hit.map(|h| h as f64 / m as f64), mean_kl: kls / m as f64 });
    }
    Ok(out)
}

/// Expected tokens per target pass for a chain of k guesses with per-guess acceptance a (independent guesses).
pub fn chain_tokens(a: f64, k: usize) -> f64 {
    if a >= 1.0 {
        return (k + 1) as f64;
    }
    (1.0 - a.powi(k as i32 + 1)) / (1.0 - a)
}
