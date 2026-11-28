//! Speculative decoding with a draft model (port of `spec.py` / `chat.SpecPair`): a small model with the same vocabulary
//! proposes `k` tokens, the target runs `[x, d1..dk]` in one weight pass and keeps the longest prefix it agrees with plus one
//! token of its own. Greedy: the output is the target's own greedy output. Sampling: speculative sampling (Leviathan et al.
//! 2023; Chen et al. 2023) - every emitted token is distributed exactly as the target's own sampler at that position.

use crate::backend::Backend;
use crate::model::{End, GenStats};
use crate::sample::{self, Rng};
use anyhow::{ensure, Result};
use std::sync::atomic::Ordering;
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    /// target weight passes after the prompt
    pub passes: usize,
    pub drafted: usize,
    pub kept: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
}

impl SpecStats {
    pub fn line(&self, k: usize, tokens: usize) -> String {
        format!(
            "speculative k={k}: {:.2} tokens per target pass, {}/{} drafted tokens kept ({:.0}%), target {:.1} s, draft {:.1} s",
            tokens as f64 / (self.passes + 1) as f64,
            self.kept,
            self.drafted,
            100.0 * self.kept as f64 / self.drafted.max(1) as f64,
            self.verify_ms / 1e3,
            self.draft_ms / 1e3
        )
    }
}

fn draw(dist: &[(usize, f32)], rng: &mut Rng) -> u32 {
    let r = rng.f();
    let mut c = 0f32;
    for &(t, p) in dist {
        c += p;
        if r < c {
            return t as u32;
        }
    }
    dist[dist.len() - 1].0 as u32
}

fn feed(b: &mut dyn Backend, toks: &[u32], last_logits: bool) -> Result<()> {
    let bs = b.batch().max(1);
    let mut i = 0;
    while i < toks.len() {
        let n = (toks.len() - i).min(bs);
        b.forward(&toks[i..i + n], u8::from(last_logits && i + n == toks.len()), false)?;
        i += n;
    }
    Ok(())
}

/// Accept / correct one round. `qs[i]`: the distribution d[i] was drawn from; `rows`: target logits for len(d)+1 positions.
/// Returns (tokens to commit, drafted tokens kept).
fn accept(d: &[u32], qs: &[Vec<(usize, f32)>], rows: &[f32], v: usize, temp: f32, topp: f32, topk: i32, rng: &mut Rng) -> (Vec<u32>, usize) {
    let row = |i: usize| &rows[i * v..(i + 1) * v];
    let mut out = Vec::with_capacity(d.len() + 1);
    if temp <= 0.0 {
        for (i, &t) in d.iter().enumerate() {
            let a = sample::argmax(row(i)) as u32;
            out.push(a);
            if a != t {
                return (out, i);
            }
        }
        out.push(sample::argmax(row(d.len())) as u32);
        return (out, d.len());
    }
    for (i, &t) in d.iter().enumerate() {
        let p = sample::distribution(row(i), temp, topp, topk);
        let pd = p.iter().find(|x| x.0 as u32 == t).map_or(0.0, |x| x.1);
        let qd = qs[i].iter().find(|x| x.0 as u32 == t).map_or(0.0, |x| x.1);
        if qd > 0.0 && rng.f() * qd < pd {
            out.push(t);
            continue;
        }
        // rejected: draw from norm(max(0, p - q))
        let qv = |id: usize| qs[i].iter().find(|x| x.0 == id).map_or(0.0, |x| x.1);
        let res: Vec<(usize, f32)> = p.iter().filter_map(|&(id, pv)| (pv > qv(id)).then(|| (id, pv - qv(id)))).collect();
        let z: f32 = res.iter().map(|x| x.1).sum();
        out.push(if z > 0.0 { draw(&res.iter().map(|&(id, r)| (id, r / z)).collect::<Vec<_>>(), rng) } else { draw(&p, rng) });
        return (out, i);
    }
    out.push(draw(&sample::distribution(row(d.len()), temp, topp, topk), rng));
    (out, d.len())
}

/// `generate` with a draft model. Both backends must hold the same tokens (same position) on entry; on return both hold the
/// prompt and the output (minus a final token that ended the turn on eos / ctx), like `generate`.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    t: &mut dyn Backend,
    d: &mut dyn Backend,
    k: usize,
    prompt: &[u32],
    max_new: usize,
    temp: f32,
    topp: f32,
    topk: i32,
    seed: u64,
    eos: &[u32],
    on_token: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, End, GenStats, SpecStats)> {
    ensure!(t.pos() == d.pos(), "target at position {}, draft at {}", t.pos(), d.pos());
    ensure!(t.meta().vocab == d.meta().vocab, "draft vocabulary {} != target {}", d.meta().vocab, t.meta().vocab);
    let ctx = t.ctx().min(d.ctx());
    let p0 = t.pos();
    ensure!(p0 + prompt.len() + 1 <= ctx, "context full: position {p0} + {} prompt tokens > {ctx}", prompt.len());
    let v = t.meta().vocab;
    let abort = t.abort_flag();
    let mut rng = Rng::new(seed);
    let tp = Instant::now();
    ensure!(!prompt.is_empty(), "empty prompt");
    feed(t, prompt, true)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;
    feed(d, prompt, false)?;
    let mut ss = SpecStats::default();
    let mut out = vec![sample::sample(t.logits(), temp, topp, topk, &mut rng) as u32];
    let td = Instant::now();
    let (mut sw, mut sr, mut sb) = (0f64, 0f64, 0f64);
    let mut end = None;
    if on_token(&out) {
        end = Some(End::Stop);
    }
    while end.is_none() {
        let last = *out.last().unwrap();
        if eos.contains(&last) {
            end = Some(End::Eos);
            break;
        }
        if out.len() >= max_new {
            end = Some(End::Max);
            break;
        }
        ensure!(!abort.load(Ordering::SeqCst), "aborted");
        let pos = p0 + prompt.len() + out.len() - 1; // `last` sits here, not fed yet
        if pos + 1 >= ctx {
            end = Some(End::Ctx);
            break;
        }
        let kk = k.min(max_new - out.len()).min(ctx - pos - 1).min(t.batch().max(2) - 1).max(1);
        // draft: feed x, sample kk tokens, feeding each (the last without logits)
        let t1 = Instant::now();
        d.forward(&[last], u8::from(kk > 0), false)?;
        let mut dr = Vec::with_capacity(kk);
        let mut qs = Vec::with_capacity(kk);
        for i in 0..kk {
            let q = sample::distribution(d.logits(), temp, topp, topk);
            let tok = if temp <= 0.0 { q[0].0 as u32 } else { draw(&q, &mut rng) };
            d.forward(&[tok], u8::from(i + 1 < kk), false)?;
            dr.push(tok);
            qs.push(q);
        }
        ss.draft_ms += t1.elapsed().as_secs_f64() * 1e3;
        // target: [x, d1..dkk] in one pass, logits for every position
        let t2 = Instant::now();
        let mut seq = vec![last];
        seq.extend_from_slice(&dr);
        t.forward(&seq, 2, false)?;
        ss.verify_ms += t2.elapsed().as_secs_f64() * 1e3;
        let tm = t.timing();
        sw += tm.wait_ms;
        sr += tm.read_ms;
        sb += tm.bytes_read as f64;
        let (new, j) = accept(&dr, &qs, &t.all_logits()[..(kk + 1) * v], v, temp, topp, topk, &mut rng);
        ss.passes += 1;
        ss.drafted += kk;
        ss.kept += j;
        for tok in new {
            out.push(tok);
            if on_token(&out) {
                end = Some(End::Stop);
                break;
            }
            if eos.contains(&tok) || out.len() >= max_new {
                break;
            }
        }
        // both caches: everything committed except the newest token
        let keep = p0 + prompt.len() + out.len() - 1;
        t.set_pos(keep)?;
        d.set_pos(keep)?;
    }
    let end = end.unwrap();
    let last = *out.last().unwrap();
    if matches!(end, End::Max | End::Stop) {
        // as `generate`: the last token is forwarded so the next turn can continue from it
        t.forward(&[last], 0, false)?;
        d.forward(&[last], 0, false)?;
    }
    let dec = td.elapsed().as_secs_f64() * 1e3;
    let nd = out.len() - 1;
    let mut st = GenStats { prefill_ms, decode_tokens: nd, resident_mb: t.pinned_bytes() as f64 / 1e6, ..Default::default() };
    if nd > 0 {
        st.tok_s = 1000.0 * nd as f64 / dec;
        st.ms_tok = dec / nd as f64;
        st.p50_ms = st.ms_tok;
        st.stall_pct = if dec > 0.0 { 100.0 * sw / dec } else { 0.0 };
        st.read_mbps = if sr > 0.0 { sb / 1e3 / sr } else { 0.0 };
        st.streamed_mb_tok = sb / 1e6 / nd as f64;
    }
    Ok((out, end, st, ss))
}
