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

/// Indices of the `w` largest logits, largest first (first index wins ties, like argmax).
fn top_w(x: &[f32], w: usize) -> Vec<usize> {
    let mut best: Vec<usize> = Vec::with_capacity(w);
    for (i, &v) in x.iter().enumerate() {
        if best.len() < w || v > x[*best.last().unwrap()] {
            let at = best.iter().position(|&b| v > x[b]).unwrap_or(best.len());
            best.insert(at, i);
            best.truncate(w);
        }
    }
    best
}

/// How a tree is verified when sampling (temp > 0). Greedy (temp 0) is always `Match` with argmax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeVerify {
    /// Children = the draft's top-w tokens. At each node the target draws its own token exactly as the target alone would
    /// (same sampler, same random numbers) and the walk follows a child holding that token: with the same seed the output is
    /// IDENTICAL to the target alone, token for token.
    Match,
    /// Children = w tokens drawn from the draft's distribution without replacement; recursive rejection sampling over them
    /// (SpecInfer multi-candidate speculative sampling, without-replacement form): every emitted token is distributed exactly
    /// as the target's sampler, and acceptance is higher than `Match` when the distributions are flat.
    Rrs,
}

#[derive(Clone, Debug)]
pub struct TreeOpts {
    /// children per expanded node
    pub w: usize,
    /// maximum depth of every branch (static tree: the chain's length)
    pub depth: usize,
    /// 0: static tree (the draft's chain of `depth` tokens, each depth with w-1 side leaves); N: dynamic tree of up to N
    /// nodes, best-first: the node the draft rates most likely to be reached is expanded next, side branches included
    pub budget: usize,
    pub temp: f32,
    pub topp: f32,
    pub topk: i32,
    pub seed: u64,
    pub verify: TreeVerify,
}

impl TreeOpts {
    pub fn greedy(w: usize, depth: usize, budget: usize) -> TreeOpts {
        TreeOpts { w, depth, budget, temp: 0.0, topp: 1.0, topk: 0, seed: 0, verify: TreeVerify::Match }
    }
}

impl SpecStats {
    pub fn tree_line(&self, tokens: usize) -> String {
        let p = self.passes.max(1) as f64;
        format!(
            "{:.2} tokens per target pass, {:.1} tree nodes per pass, {:.2} drafted tokens kept per pass, target {:.1} s ({:.2} s per pass), draft {:.1} s",
            tokens as f64 / (self.passes + 1) as f64,
            self.drafted as f64 / p,
            self.kept as f64 / p,
            self.verify_ms / 1e3,
            self.verify_ms / 1e3 / p,
            self.draft_ms / 1e3
        )
    }
}

struct TNode {
    tok: u32,
    par: Option<usize>,
    depth: usize,
    /// log-probability (draft) of reaching this node from the root
    score: f64,
    expanded: bool,
    kids: Vec<usize>,
    /// Rrs: the draft distribution the children were drawn from
    q: Vec<(usize, f32)>,
}

fn path_of(nodes: &[TNode], mut n: usize) -> Vec<usize> {
    let mut p = vec![n];
    while let Some(q) = nodes[n].par {
        p.push(q);
        n = q;
    }
    p.reverse();
    p
}

/// Draft state: tokens fed from position `pos` on, and whether its logits belong to the last of them.
struct DraftAt {
    pos: usize,
    fed: Vec<u32>,
    logits: bool,
}

impl DraftAt {
    /// make the draft hold exactly `toks` from `pos` (logits for the last one if `want`)
    fn sync(&mut self, d: &mut dyn Backend, toks: &[u32], want: bool) -> Result<()> {
        if self.fed == toks && (self.logits || !want) {
            return Ok(());
        }
        let mut c = self.fed.iter().zip(toks).take_while(|(a, b)| a == b).count();
        if want && c == toks.len() {
            c -= 1; // refeed the last token for its logits
        }
        d.set_pos(self.pos + c)?;
        if c < toks.len() {
            feed(d, &toks[c..], want)?;
        }
        self.fed = toks.to_vec();
        self.logits = want;
        Ok(())
    }
}

fn log_softmax_at(l: &[f32], temp: f32, ids: &[usize]) -> Vec<f64> {
    let t = if temp > 0.0 { temp as f64 } else { 1.0 };
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = mx / t + l.iter().map(|&x| ((x as f64 - mx) / t).exp()).sum::<f64>().ln();
    ids.iter().map(|&i| l[i] as f64 / t - lse).collect()
}

/// Speculative decoding with a TREE of draft guesses, checked by the target in one weight pass (`forward_tree`); the
/// target keeps the longest branch its own sampler agrees with, plus one token of its own. Greedy and `Match`: output
/// identical to the target alone (same seed). `Rrs`: output distributed exactly as the target alone.
#[allow(clippy::too_many_arguments)]
pub fn generate_tree(
    t: &mut dyn Backend,
    d: &mut dyn Backend,
    o: &TreeOpts,
    prompt: &[u32],
    max_new: usize,
    eos: &[u32],
    on_token: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, End, GenStats, SpecStats)> {
    ensure!(t.supports_tree(), "the target backend has no tree verification (GPU or sliding-window ring)");
    ensure!(o.w >= 1 && o.depth >= 1, "tree width and depth >= 1");
    ensure!(t.pos() == d.pos(), "target at position {}, draft at {}", t.pos(), d.pos());
    ensure!(t.meta().vocab == d.meta().vocab, "draft vocabulary {} != target {}", d.meta().vocab, t.meta().vocab);
    let (temp, topp, topk) = (o.temp, o.topp, o.topk);
    let rrs = temp > 0.0 && o.verify == TreeVerify::Rrs;
    let ctx = t.ctx().min(d.ctx());
    let p0 = t.pos();
    ensure!(!prompt.is_empty(), "empty prompt");
    ensure!(p0 + prompt.len() + 1 <= ctx, "context full: position {p0} + {} prompt tokens > {ctx}", prompt.len());
    let v = t.meta().vocab;
    let abort = t.abort_flag();
    let mut rng = Rng::new(o.seed); // the target's sampler: same draws as the target alone
    let mut drng = Rng::new(o.seed ^ 0x9E37_79B9_7F4A_7C15); // the draft's draws (Rrs)
    let tp = Instant::now();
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
        // node i uses KV slot pos+i: at most ctx-pos nodes, and the target's batch
        // every branch at most `depth` deep. Measured (14B + 1.7B, greedy, w=3, 24 nodes): capped at 8, 5.80 tokens per
        // pass; uncapped, 3.22 - the draft rates its own long chains too likely and the nodes go to depth, not breadth
        let maxd = o.depth.min(max_new - out.len()).min(ctx - pos - 1).max(1);
        let want = if o.budget > 0 { o.budget } else { o.depth * o.w } + 1;
        let cap = want.min(t.batch().max(2)).min(ctx - pos).max(2);
        // build the tree
        let t1 = Instant::now();
        let mut nodes = vec![TNode { tok: last, par: None, depth: 0, score: 0.0, expanded: false, kids: vec![], q: vec![] }];
        let mut da = DraftAt { pos, fed: vec![], logits: false };
        // the draft's candidates at node n (top-w, or w draws without replacement in Rrs), with their log-probabilities
        let mut expand = |n: usize, nodes: &mut Vec<TNode>, da: &mut DraftAt, d: &mut dyn Backend| -> Result<Vec<(u32, f64)>> {
            let toks: Vec<u32> = path_of(nodes, n).iter().map(|&i| nodes[i].tok).collect();
            da.sync(d, &toks, true)?;
            let l = d.logits();
            nodes[n].expanded = true;
            if rrs {
                // the proposal: the draft at the same temperature and top-k but without the top-p cut, so a node can
                // offer w candidates where top-p would leave one (any proposal is exact: acceptance uses this same q)
                let q = sample::distribution(l, temp, 1.0, topk);
                let mut left = q.clone();
                let mut c = Vec::new();
                while c.len() < o.w && !left.is_empty() {
                    let z: f32 = left.iter().map(|x| x.1).sum();
                    let r = drng.f() * z;
                    let mut acc = 0f32;
                    let mut j = left.len() - 1;
                    for (i, x) in left.iter().enumerate() {
                        acc += x.1;
                        if r < acc {
                            j = i;
                            break;
                        }
                    }
                    let (id, pq) = left.remove(j);
                    c.push((id as u32, (pq as f64).max(1e-30).ln()));
                }
                nodes[n].q = q;
                Ok(c)
            } else {
                let ids = top_w(l, o.w);
                let lp = log_softmax_at(l, temp, &ids);
                Ok(ids.into_iter().map(|i| i as u32).zip(lp).collect())
            }
        };
        let open = |n: usize, nodes: &Vec<TNode>| nodes[n].depth < maxd && (n == 0 || !eos.contains(&nodes[n].tok));
        let add = |n: usize, (c, lp): (u32, f64), nodes: &mut Vec<TNode>| -> usize {
            let id = nodes.len();
            let (dp, sc) = (nodes[n].depth + 1, nodes[n].score + lp);
            nodes.push(TNode { tok: c, par: Some(n), depth: dp, score: sc, expanded: false, kids: vec![], q: vec![] });
            nodes[n].kids.push(id);
            id
        };
        if o.budget == 0 {
            // static: the chain (first candidates), each depth with its other w-1 candidates as side leaves
            let mut n = 0;
            while nodes.len() < cap && open(n, &nodes) {
                let cs = expand(n, &mut nodes, &mut da, d)?;
                let mut first = None;
                for c in cs {
                    if nodes.len() >= cap {
                        break;
                    }
                    let id = add(n, c, &mut nodes);
                    first.get_or_insert(id);
                }
                match first {
                    Some(f) => n = f,
                    None => break,
                }
            }
        } else {
            // dynamic, best-first: add the candidate token the draft rates most likely to be reached (its path probability).
            // A node's candidates are computed (one draft step) only when its own probability - an upper bound for every
            // child - is the best open item; siblings enter in their draw order (required by Rrs).
            enum Item {
                Expand(usize),
                Child(usize, usize),
            }
            let mut cands: Vec<Vec<(u32, f64)>> = vec![vec![]];
            let mut pool: Vec<(f64, Item)> = vec![(0.0, Item::Expand(0))];
            while nodes.len() < cap && !pool.is_empty() {
                let bi = (0..pool.len()).max_by(|&a, &b| pool[a].0.partial_cmp(&pool[b].0).unwrap().then(b.cmp(&a))).unwrap();
                match pool.swap_remove(bi).1 {
                    Item::Expand(n) => {
                        if open(n, &nodes) {
                            cands[n] = expand(n, &mut nodes, &mut da, d)?;
                            if let Some(&(_, lp)) = cands[n].first() {
                                pool.push((nodes[n].score + lp, Item::Child(n, 0)));
                            }
                        }
                    }
                    Item::Child(n, i) => {
                        let id = add(n, cands[n][i], &mut nodes);
                        cands.push(vec![]);
                        pool.push((nodes[id].score, Item::Expand(id)));
                        if let Some(&(_, lp)) = cands[n].get(i + 1) {
                            pool.push((nodes[n].score + lp, Item::Child(n, i + 1)));
                        }
                    }
                }
            }
        }
        ss.draft_ms += t1.elapsed().as_secs_f64() * 1e3;
        let tok: Vec<u32> = nodes.iter().map(|x| x.tok).collect();
        let par: Vec<Option<usize>> = nodes.iter().map(|x| x.par).collect();
        let t2 = Instant::now();
        t.forward_tree(&tok, &par)?;
        ss.verify_ms += t2.elapsed().as_secs_f64() * 1e3;
        let tm = t.timing();
        sw += tm.wait_ms;
        sr += tm.read_ms;
        sb += tm.bytes_read as f64;
        let lg = t.all_logits();
        // walk from the root: at each node the target's own draw decides which child (if any) to follow
        let mut path = vec![0usize];
        let mut new = Vec::new();
        let mut node = 0usize;
        loop {
            let row = &lg[node * v..(node + 1) * v];
            let kids = &nodes[node].kids;
            if !rrs {
                let g = sample::sample(row, temp, topp, topk, &mut rng) as u32;
                new.push(g);
                if let Some(&c) = kids.iter().find(|&&c| nodes[c].tok == g) {
                    path.push(c);
                    node = c;
                    continue;
                }
                break;
            }
            let full = sample::distribution(row, temp, topp, topk);
            let mut p = full.clone();
            let mut q = nodes[node].q.clone();
            let mut took = None;
            for &c in kids {
                let x = nodes[c].tok as usize;
                let pd = p.iter().find(|e| e.0 == x).map_or(0.0, |e| e.1);
                let qd = q.iter().find(|e| e.0 == x).map_or(0.0, |e| e.1);
                if qd > 0.0 && rng.f() * qd < pd {
                    took = Some(c);
                    break;
                }
                // rejected: the target's residual norm(max(0, p - q)); the draft's next candidate came from q without x
                let qv = |id: usize| q.iter().find(|e| e.0 == id).map_or(0.0, |e| e.1);
                let res: Vec<(usize, f32)> = p.iter().filter_map(|&(id, pv)| (pv > qv(id)).then(|| (id, pv - qv(id)))).collect();
                let z: f32 = res.iter().map(|e| e.1).sum();
                p = if z > 0.0 { res.into_iter().map(|(id, r)| (id, r / z)).collect() } else { full.clone() };
                q.retain(|e| e.0 != x);
                let zq: f32 = q.iter().map(|e| e.1).sum();
                if zq > 0.0 {
                    q.iter_mut().for_each(|e| e.1 /= zq);
                }
            }
            if let Some(c) = took {
                new.push(nodes[c].tok);
                path.push(c);
                node = c;
                continue;
            }
            new.push(draw(&p, &mut rng));
            break;
        }
        ss.passes += 1;
        ss.drafted += nodes.len() - 1;
        ss.kept += path.len() - 1;
        let mut pushed = 0;
        for tk in new {
            out.push(tk);
            pushed += 1;
            if on_token(&out) {
                end = Some(End::Stop);
                break;
            }
            if eos.contains(&tk) || out.len() >= max_new {
                break;
            }
        }
        // the caches keep `last` and every pushed token but the newest: path[..pushed]
        t.commit_tree(&path[..pushed])?;
        let kept: Vec<u32> = path[..pushed].iter().map(|&n| nodes[n].tok).collect();
        da.sync(d, &kept, false)?;
        let keep = p0 + prompt.len() + out.len() - 1;
        ensure!(t.pos() == keep && d.pos() == keep, "tree bookkeeping: target {} draft {} expected {keep}", t.pos(), d.pos());
    }
    let end = end.unwrap();
    let last = *out.last().unwrap();
    if matches!(end, End::Max | End::Stop) {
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
