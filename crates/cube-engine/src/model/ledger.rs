//! Conversation ledger: a conversation's KV cache on disk in batches of `LEDGER_BATCH` (32,000) positions, so the next
//! prompt of that conversation (after a reload, a model switch, another chat in between) loads its rows instead of
//! reading every token through the model again.
//!
//! Layout of a ledger folder:
//! - `ledger.json`: the engine tag (dtype, KEEL spec, patches, shape), the tokens, the KEEL state (coded range and
//!   frozen means per layer), the batches and the ring marks.
//! - `bNNNN.ckl`: positions [N*B, min((N+1)*B, n)) of every full-attention layer. A row KEEL has coded is stored as its
//!   codes (level indices packed at 2-5 bits, fp16 scales per head: about 1/7 of an fp16 row for 8,3) and rebuilt with
//!   the codec's own arithmetic, so the restored row has the same bits as the row the engine attended to; every other
//!   row is stored as it sits in the cache (f16 or f32). A batch is rewritten only when its rows changed.
//! - `marks.ckr`: restore points. Sliding-window layers keep only their last `window` rows, and KEEL codes rows (lossy)
//!   once they leave its hot window, so where either is in play the cache can come back exactly only at a position the
//!   session marked (the end of each prompt, the end of each save): a mark holds the rings and KEEL's still-exact hot
//!   rows as they were there.
//!
//! Restores are exact: positions [0, r) come back with the bits the engine had at r, r = the longest common prefix of
//! the saved tokens and the new prompt (sliding rings or KEEL: the latest mark at or before it).

use super::{Engine, Kv, KeelRope, KeelRows};
use crate::keel::{decode_row, CodeRow, Q};
use crate::kernels::{f16_to_f32, f32_to_f16};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value as J};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Positions per ledger batch.
pub const LEDGER_BATCH: usize = 32000;
const MAGIC: &[u8; 4] = b"CKL1";
const MARK_MAGIC: &[u8; 4] = b"CKR2";
/// marks kept (newest first)
const MARKS: usize = 8;

/// A restore point: position, hash of the tokens before it, the sliding rings' rows, KEEL's coded range per layer and the
/// exact rows of each full-attention layer from there to the position.
#[derive(Clone)]
pub struct Mark {
    pub pos: usize,
    pub hash: u64,
    pub ring: Vec<u8>,
    pub done: Vec<usize>,
    pub win: Vec<u8>,
}

/// FNV-1a over token ids: tells which tokens a ring mark was taken after.
pub fn tok_hash(t: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in t {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn rd_u64(r: &mut dyn Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

impl Engine {
    /// What the ledger's rows depend on besides the tokens; None: this engine's cache cannot be kept in a ledger
    /// (split mode, layer offload, the device forward or a tree in progress hold rows elsewhere).
    pub fn ledger_tag(&self) -> Option<String> {
        if self.prefix.is_some() || self.offload.is_some() || self.lm.is_some() || self.tree.is_some() {
            return None;
        }
        let kv = if self.f16_cache() { "f16" } else { "f32" };
        let keel = self.keel.as_ref().map_or("off".to_string(), |k| format!("{:?}/{:?}/s{}/w{}/post{}/{}/vfold{}", k.cfg.k, k.cfg.v, k.cfg.sinks, k.cfg.window, k.cfg.post, k.cfg.post_topk, self.fold_h));
        let patch = self.patches.as_ref().map_or(String::new(), |p| p.source.clone());
        Some(format!("CKL1|{kv}|keel:{keel}|patch:{patch}|L{}|kvd{}|ctx{}", self.m.layers, self.m.kv_heads * self.m.head_dim, self.opt.ctx))
    }

    fn f16_cache(&self) -> bool {
        matches!(self.kv.first().map(|k| &k.kv), Some(Kv::F16 { .. }))
    }

    fn ring(&self, l: usize) -> bool {
        self.kv[l].cap < self.opt.ctx
    }

    /// Ring rows a mark keeps: the attention window (the ring's extra rows only allow rolling back, which a restore
    /// forbids below its floor instead).
    fn ring_keep(&self, l: usize) -> usize {
        let sw = self.m.gptoss.as_ref().map_or(0, |g| g.sliding_window);
        if sw > 0 {
            sw.min(self.kv[l].cap)
        } else {
            self.kv[l].cap
        }
    }

    /// Ask KEEL to keep its codes (the ledger then stores coded rows compressed).
    pub fn ledger_keep_codes(&mut self) {
        if let Some(k) = self.keel.as_mut() {
            k.keep_codes = true;
        }
    }

    /// Raw bytes of one cached row (K then V) of layer l at position p (ring slot for a ring).
    fn row_bytes_of(&self, l: usize, p: usize, out: &mut Vec<u8>) {
        let kvd = self.m.kv_heads * self.m.head_dim;
        let cap = self.kv[l].cap;
        let o = (if self.ring(l) { p % cap } else { p }) * kvd;
        match &self.kv[l].kv {
            Kv::F16 { k, v } => {
                out.extend_from_slice(super::as_bytes(&k[o..o + kvd]));
                out.extend_from_slice(super::as_bytes(&v[o..o + kvd]));
            }
            Kv::F32 { k, v } => {
                out.extend_from_slice(super::as_bytes(&k[o..o + kvd]));
                out.extend_from_slice(super::as_bytes(&v[o..o + kvd]));
            }
        }
    }

    fn put_row_bytes(&mut self, l: usize, p: usize, b: &[u8]) {
        let kvd = self.m.kv_heads * self.m.head_dim;
        let cap = self.kv[l].cap;
        let o = (if self.ring(l) { p % cap } else { p }) * kvd;
        match &mut self.kv[l].kv {
            Kv::F16 { k, v } => {
                super::as_bytes_mut(&mut k[o..o + kvd]).copy_from_slice(&b[..kvd * 2]);
                super::as_bytes_mut(&mut v[o..o + kvd]).copy_from_slice(&b[kvd * 2..kvd * 4]);
            }
            Kv::F32 { k, v } => {
                super::as_bytes_mut(&mut k[o..o + kvd]).copy_from_slice(&b[..kvd * 4]);
                super::as_bytes_mut(&mut v[o..o + kvd]).copy_from_slice(&b[kvd * 4..kvd * 8]);
            }
        }
    }

    /// The session should mark restore points (sliding rings cannot roll back; KEEL rows past the hot window are coded).
    pub fn wants_ring_marks(&self) -> bool {
        self.needs_marks() && self.ledger_tag().is_some()
    }

    fn needs_marks(&self) -> bool {
        self.has_ring || self.keel.is_some()
    }

    fn keel_done(&self, l: usize) -> usize {
        self.keel.as_ref().map_or(0, |k| k.done(l))
    }

    /// Remember the sliding rings as they are now (position `pos` = tokens.len()), so the ledger can restore there.
    pub fn ledger_mark(&mut self, tokens: &[u32]) {
        if !self.needs_marks() || tokens.len() != self.pos || self.ledger_tag().is_none() {
            return;
        }
        let p = self.pos;
        let h = tok_hash(tokens);
        if self.ring_marks.iter().any(|m| m.pos == p && m.hash == h) {
            return;
        }
        let (mut ring, mut win) = (Vec::new(), Vec::new());
        let mut done = Vec::with_capacity(self.m.layers);
        for l in 0..self.m.layers {
            if self.ring(l) {
                let lo = p.saturating_sub(self.ring_keep(l));
                for q in lo..p {
                    self.row_bytes_of(l, q, &mut ring);
                }
                done.push(0);
            } else {
                let d = self.keel_done(l).min(p);
                for q in d..p {
                    self.row_bytes_of(l, q, &mut win);
                }
                done.push(d);
            }
        }
        self.ring_marks.retain(|m| m.pos != p);
        self.ring_marks.insert(0, Mark { pos: p, hash: h, ring, done, win });
        self.ring_marks.truncate(MARKS);
    }

    /// Coded span of layer l inside [s, e): rows KEEL coded whose codes are kept.
    fn coded_span(&self, l: usize, s: usize, e: usize, n: usize) -> (usize, usize) {
        let Some(k) = self.keel.as_ref() else { return (s, s) };
        if self.ring(l) || k.code_row(1, 1).is_none() {
            return (s, s);
        }
        let Some(rb) = k.row_bytes() else { return (s, s) };
        let sinks = k.cfg.sinks;
        let kept = sinks + k.codes(l).len() / rb;
        let hi = k.done(l).min(kept).min(n);
        let (cs, ce) = (s.max(sinks), e.min(hi));
        if ce > cs {
            (cs, ce)
        } else {
            (s, s)
        }
    }

    /// Save positions [0, tokens.len()) to the ledger folder `dir`. Returns a one-line report.
    pub fn save_ledger(&mut self, dir: &Path, tokens: &[u32]) -> Result<String> {
        let tag = self.ledger_tag().context("this engine's cache cannot be kept in a ledger")?;
        let n = tokens.len();
        ensure!(n <= self.pos, "save_ledger: {n} tokens but the cache holds {}", self.pos);
        std::fs::create_dir_all(dir)?;
        let old: J = std::fs::read(dir.join("ledger.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(J::Null);
        let same_tag = old["tag"].as_str() == Some(tag.as_str());
        let old_tokens: Vec<u32> = if same_tag { old["tokens"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default() } else { Vec::new() };
        let layers = self.m.layers;
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let kvd = nkv * hd;
        let rb = self.keel.as_ref().and_then(|k| k.row_bytes()).unwrap_or(0);
        let nb = n.div_ceil(LEDGER_BATCH);
        let (mut written, mut bytes, mut coded_rows) = (0usize, 0u64, 0u64);
        let mut batches = Vec::new();
        for i in 0..nb {
            let (s, e) = (i * LEDGER_BATCH, ((i + 1) * LEDGER_BATCH).min(n));
            let spans: Vec<(usize, usize)> = (0..layers).map(|l| self.coded_span(l, s, e, n)).collect();
            coded_rows += spans.iter().map(|(a, b)| (b - a) as u64).sum::<u64>();
            let sig = json!({"s": s, "e": e, "hash": format!("{:016x}", tok_hash(&tokens[..e])), "spans": spans.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>()});
            let file = dir.join(format!("b{i:04}.ckl"));
            let unchanged = same_tag && old["batch"].as_u64() == Some(LEDGER_BATCH as u64) && old["batches"].get(i) == Some(&sig) && old_tokens.len() >= e && old_tokens[..e] == tokens[..e] && file.exists();
            if !unchanged {
                let tmp = file.with_extension("tmp");
                let mut w = BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
                w.write_all(MAGIC)?;
                for x in [s as u64, e as u64, layers as u64, kvd as u64] {
                    w.write_all(&x.to_le_bytes())?;
                }
                let mut row = Vec::new();
                for (l, &(cs, ce)) in spans.iter().enumerate() {
                    if self.ring(l) {
                        continue; // rings: rings.ckr
                    }
                    w.write_all(&(cs as u64).to_le_bytes())?;
                    w.write_all(&(ce as u64).to_le_bytes())?;
                    for p in (s..cs).chain(ce..e) {
                        row.clear();
                        self.row_bytes_of(l, p, &mut row);
                        w.write_all(&row)?;
                    }
                    if ce > cs {
                        let k = self.keel.as_ref().unwrap();
                        let sinks = k.cfg.sinks;
                        w.write_all(&k.codes(l)[(cs - sinks) * rb..(ce - sinks) * rb])?;
                    }
                }
                w.flush()?;
                drop(w);
                std::fs::rename(&tmp, &file)?;
                written += 1;
            }
            bytes += std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
            batches.push(sig);
        }
        for i in nb.. {
            let f = dir.join(format!("b{i:04}.ckl"));
            if !f.exists() {
                break;
            }
            let _ = std::fs::remove_file(f);
        }
        // marks: the state now, plus the marks taken after these tokens
        if self.needs_marks() {
            if self.pos == n {
                self.ledger_mark(tokens);
            }
            self.ring_marks.retain(|m| m.pos <= n && m.hash == tok_hash(&tokens[..m.pos]));
            let tmp = dir.join("marks.tmp");
            let mut w = BufWriter::new(std::fs::File::create(&tmp)?);
            w.write_all(MARK_MAGIC)?;
            w.write_all(&(self.ring_marks.len() as u64).to_le_bytes())?;
            for m in &self.ring_marks {
                for x in [m.pos as u64, m.hash, m.ring.len() as u64, m.win.len() as u64, m.done.len() as u64] {
                    w.write_all(&x.to_le_bytes())?;
                }
                for d in &m.done {
                    w.write_all(&(*d as u64).to_le_bytes())?;
                }
                w.write_all(&m.ring)?;
                w.write_all(&m.win)?;
            }
            w.flush()?;
            drop(w);
            std::fs::rename(&tmp, dir.join("marks.ckr"))?;
            bytes += std::fs::metadata(dir.join("marks.ckr")).map(|m| m.len()).unwrap_or(0);
        }
        let keel = self.keel.as_ref().map(|k| {
            json!({
                "done": (0..layers).map(|l| k.done(l).min(n)).collect::<Vec<_>>(),
                "row_bytes": rb,
                "mu": (0..layers).map(|l| match k.mu(l) {
                    Some((mk, mv)) => json!([mk.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), mv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()]),
                    None => J::Null,
                }).collect::<Vec<_>>(),
            })
        });
        // batch files past the last one (a shorter conversation after an edit, or a ledger written with another batch size)
        let old_nb = old["batches"].as_array().map_or(0, |b| b.len());
        for i in nb..old_nb.max(nb + 1) {
            let f = dir.join(format!("b{i:04}.ckl"));
            if f.exists() {
                let _ = std::fs::remove_file(f);
            }
        }
        // the expert caches' use frequencies, so a restore can fill RAM and VRAM as this conversation left them
        let experts = self.expert_freq().map(|f| f.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let j = json!({"tag": tag, "batch": LEDGER_BATCH, "tokens": tokens, "keel": keel, "batches": batches, "experts": experts});
        let tmp = dir.join("ledger.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&j)?)?;
        std::fs::rename(&tmp, dir.join("ledger.json"))?;
        let full_row = kvd * if self.f16_cache() { 4 } else { 8 };
        Ok(format!(
            "ledger: {n} tokens in {nb} batch{} ({written} written), {:.1} MB on disk{}",
            if nb == 1 { "" } else { "es" },
            bytes as f64 / 1e6,
            if coded_rows > 0 && rb > 0 { format!(", {coded_rows} KEEL-coded rows at {:.1}x smaller", full_row as f64 / rb as f64) } else { String::new() }
        ))
    }

    /// Fill the expert caches from the use frequencies saved with the ledger in `dir` (None: none saved, no experts).
    pub fn ledger_warm(&mut self, dir: &Path) -> Option<Result<String>> {
        let n = self.expert_freq()?.len();
        let j: J = serde_json::from_slice(&std::fs::read(dir.join("ledger.json")).ok()?).ok()?;
        let f: Vec<f32> = j["experts"].as_array()?.iter().map(|x| f32::from_bits(x.as_u64().unwrap_or(0) as u32)).collect();
        if f.len() != n {
            return Some(Err(anyhow::anyhow!("ledger: {} expert frequencies for {n} experts", f.len())));
        }
        self.warm_experts(&f)
    }

    /// Restore the longest prefix of `prompt` the ledger in `dir` holds; returns the position restored (0: nothing).
    pub fn load_ledger(&mut self, dir: &Path, prompt: &[u32], at_least: usize) -> Result<usize> {
        let Some(tag) = self.ledger_tag() else { return Ok(0) };
        let Ok(b) = std::fs::read(dir.join("ledger.json")) else { return Ok(0) };
        let j: J = serde_json::from_slice(&b)?;
        if j["tag"].as_str() != Some(tag.as_str()) {
            return Ok(0);
        }
        // the batch size the ledger was written with (older ledgers: 32,768); the next save rewrites it in LEDGER_BATCH
        let Some(batch) = j["batch"].as_u64().map(|b| b as usize).filter(|&b| b > 0) else { return Ok(0) };
        let saved: Vec<u32> = j["tokens"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default();
        let m = saved.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        // the marks (rings or KEEL: restore only where one was taken)
        let mut marks: Vec<Mark> = Vec::new();
        if self.needs_marks() {
            if let Ok(f) = std::fs::File::open(dir.join("marks.ckr")) {
                let mut r = BufReader::new(f);
                let mut mg = [0u8; 4];
                r.read_exact(&mut mg)?;
                ensure!(&mg == MARK_MAGIC, "marks.ckr: not a mark file");
                for _ in 0..rd_u64(&mut r)? {
                    let (p, h, rl, wl, dl) = (rd_u64(&mut r)? as usize, rd_u64(&mut r)?, rd_u64(&mut r)? as usize, rd_u64(&mut r)? as usize, rd_u64(&mut r)? as usize);
                    let mut done = Vec::with_capacity(dl);
                    for _ in 0..dl {
                        done.push(rd_u64(&mut r)? as usize);
                    }
                    let (mut ring, mut win) = (vec![0u8; rl], vec![0u8; wl]);
                    r.read_exact(&mut ring)?;
                    r.read_exact(&mut win)?;
                    if p <= saved.len() && h == tok_hash(&saved[..p]) && done.len() == self.m.layers {
                        marks.push(Mark { pos: p, hash: h, ring, done, win });
                    }
                }
            }
        }
        let r = if self.needs_marks() { marks.iter().map(|x| x.pos).filter(|&p| p <= m).max().unwrap_or(0) } else { m };
        let mark = marks.iter().find(|x| x.pos == r).cloned();
        if r < 16 || r <= at_least {
            return Ok(0); // nothing touched
        }
        let layers = self.m.layers;
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let kvd = nkv * hd;
        let rowb = kvd * if self.f16_cache() { 4 } else { 8 };
        crate::Backend::reset(self);
        // KEEL: coded ranges clipped to r, means, and the codes read from the batches below
        let mut done = vec![0usize; layers];
        let mut mu: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; layers];
        let mut codes: Vec<Vec<u8>> = vec![Vec::new(); layers];
        let mut rbk = 0usize;
        let mut code_row: Option<CodeRow> = None;
        if let Some(k) = self.keel.as_ref() {
            let kj = &j["keel"];
            rbk = kj["row_bytes"].as_u64().unwrap_or(0) as usize;
            code_row = k.code_row(nkv, hd);
            for l in 0..layers {
                done[l] = match &mark {
                    Some(mk) => mk.done[l],
                    None => (kj["done"][l].as_u64().unwrap_or(0) as usize).min(r),
                };
                if let Some(a) = kj["mu"][l].as_array() {
                    let f = |x: &J| x.as_array().map(|v| v.iter().map(|b| f32::from_bits(b.as_u64().unwrap_or(0) as u32)).collect::<Vec<f32>>()).unwrap_or_default();
                    if done[l] > k.cfg.sinks {
                        mu[l] = Some((f(&a[0]), f(&a[1])));
                    }
                }
                if done[l] <= k.cfg.sinks {
                    done[l] = 0;
                }
            }
            if let Some(cr) = code_row {
                ensure!(rbk == 0 || rbk == cr.bytes(), "ledger: KEEL row size differs");
            }
        }
        let cfg = self.keel.as_ref().map(|k| k.cfg.clone());
        let sinks = cfg.as_ref().map_or(0, |c| c.sinks);
        let (mut kf, mut vf) = (vec![0f32; kvd], vec![0f32; kvd]);
        let mut row = vec![0u8; rowb];
        let res: Result<()> = (|| {
            for i in 0..r.div_ceil(batch) {
                let f = dir.join(format!("b{i:04}.ckl"));
                let mut rd = BufReader::with_capacity(8 << 20, std::fs::File::open(&f).with_context(|| format!("ledger batch {} missing", f.display()))?);
                let mut mg = [0u8; 4];
                rd.read_exact(&mut mg)?;
                ensure!(&mg == MAGIC, "{}: not a ledger batch", f.display());
                let (s, e, nl, kd) = (rd_u64(&mut rd)? as usize, rd_u64(&mut rd)? as usize, rd_u64(&mut rd)? as usize, rd_u64(&mut rd)? as usize);
                ensure!(s == i * batch && nl == layers && kd == kvd && e <= saved.len(), "{}: shape differs", f.display());
                for l in 0..layers {
                    if self.ring(l) {
                        continue;
                    }
                    let (cs, ce) = (rd_u64(&mut rd)? as usize, rd_u64(&mut rd)? as usize);
                    for p in (s..cs).chain(ce..e) {
                        rd.read_exact(&mut row)?;
                        if p < r {
                            self.put_row_bytes(l, p, &row);
                        }
                    }
                    if ce > cs {
                        let cr = code_row.context("ledger: coded rows but KEEL has no levels")?;
                        let mut cb = vec![0u8; (ce - cs) * rbk];
                        rd.read_exact(&mut cb)?;
                        let c = cfg.as_ref().unwrap();
                        let (mk, mv) = mu[l].clone().context("ledger: coded rows without means")?;
                        let rope = KeelRope { cos: &self.cos, sin: &self.sin, half: self.half };
                        let mut rows: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
                        for (q, ch) in cb.chunks(rbk).enumerate() {
                            let p = cs + q;
                            if p >= done[l] || p >= r {
                                break;
                            }
                            let (kc, ks, vc, vs) = cr.unpack(ch);
                            ensure!(kc.iter().all(|&x| (x as usize) < cr.lk) && vc.iter().all(|&x| (x as usize) < cr.lv) && ks.iter().chain(&vs).all(|x| x.is_finite()), "{}: corrupt KEEL codes at position {p}", f.display());
                            decode_row(c, nkv, hd, p, (&mk, &mv), &rope, &kc, &ks, &vc, &vs, &mut kf, &mut vf);
                            rows.push((p, kf.clone(), vf.clone()));
                            codes[l].extend_from_slice(ch);
                        }
                        let mut kr = KeelRows { kv: &mut self.kv[l].kv, kvd };
                        for (p, k, v) in rows {
                            kr.set_row(p, &k, &v);
                        }
                    }
                }
            }
            if let Some(mk) = &mark {
                let (mut o, mut ow) = (0, 0);
                for l in 0..layers {
                    if self.ring(l) {
                        for p in r.saturating_sub(self.ring_keep(l))..r {
                            let rb = mk.ring.get(o..o + rowb).context("marks.ckr: short ring")?.to_vec();
                            self.put_row_bytes(l, p, &rb);
                            o += rowb;
                        }
                    } else {
                        // KEEL's hot rows as they were at the mark (exact; the batches may hold them coded since)
                        for p in mk.done[l]..r {
                            let rb = mk.win.get(ow..ow + rowb).context("marks.ckr: short window")?.to_vec();
                            self.put_row_bytes(l, p, &rb);
                            ow += rowb;
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            crate::Backend::reset(self);
            return Err(e);
        }
        if let Some(k) = self.keel.as_mut() {
            for l in 0..layers {
                // codes are kept only for a contiguous run from the sinks; a layer whose codes were not all stored keeps none
                if rbk > 0 && codes[l].len() != done[l].saturating_sub(sinks) * rbk {
                    codes[l].clear();
                }
            }
            if rbk > 0 {
                k.set_row_bytes(rbk);
            }
            k.import(done.clone(), mu.clone(), codes);
        }
        self.pos = r;
        if self.has_ring {
            self.ring_floor = (0..layers).filter(|&l| self.ring(l)).map(|l| r.saturating_sub(self.ring_keep(l))).max().unwrap_or(0);
        }
        self.ring_marks = marks;
        // the KV device: exact rows, the codes of the coded ones, the means
        if self.kvdev.is_some() {
            if let Err(e) = self.ledger_mirror(r, &done, &mu) {
                eprintln!("kv device: ledger rows not mirrored ({e:#}); decode attention stays on the CPU");
                self.kvmode = 0;
            }
        }
        Ok(r)
    }

    fn ledger_mirror(&mut self, r: usize, done: &[usize], mu: &[Option<(Vec<f32>, Vec<f32>)>]) -> Result<()> {
        let (nkv, hd) = (self.m.kv_heads, self.m.head_dim);
        let kvd = nkv * hd;
        let post = self.keel.as_ref().map_or(false, |k| k.cfg.post);
        let sinks = self.keel.as_ref().map_or(0, |k| k.cfg.sinks);
        let cr = self.keel.as_ref().and_then(|k| k.code_row(nkv, hd));
        let rb = self.keel.as_ref().and_then(|k| k.row_bytes()).unwrap_or(0);
        for l in 0..self.m.layers {
            if self.ring(l) || self.is_sliding(l) {
                continue;
            }
            let coded_hi = if done[l] > sinks { done[l] } else { 0 };
            let codes: Vec<u8> = self.keel.as_ref().map(|k| k.codes(l).to_vec()).unwrap_or_default();
            let have_codes = coded_hi > 0 && cr.is_some() && rb > 0 && codes.len() == (coded_hi - sinks) * rb;
            if coded_hi > 0 && !have_codes {
                bail!("layer {l}: coded rows without their codes");
            }
            let exact: Vec<(usize, usize)> = if coded_hi > 0 { vec![(0, sinks), (coded_hi, r)] } else { vec![(0, r)] };
            let d = self.kvdev.as_mut().unwrap();
            for (a, b) in exact {
                if b <= a {
                    continue;
                }
                let (mut k16, mut v16) = (Vec::with_capacity((b - a) * kvd), Vec::with_capacity((b - a) * kvd));
                for p in a..b {
                    let o = p * kvd;
                    match &self.kv[l].kv {
                        Kv::F16 { k, v } => {
                            k16.extend_from_slice(&k[o..o + kvd]);
                            v16.extend_from_slice(&v[o..o + kvd]);
                        }
                        Kv::F32 { k, v } => {
                            k16.extend(k[o..o + kvd].iter().map(|x| f32_to_f16(*x)));
                            v16.extend(v[o..o + kvd].iter().map(|x| f32_to_f16(*x)));
                        }
                    }
                }
                d.put_rows16(l, a, kvd, &k16, &v16)?;
            }
            if have_codes {
                let cr = cr.unwrap();
                let (lk, lv) = (cr.lk, cr.lv);
                if let Some((mk, mv)) = &mu[l] {
                    d.set_mu(l, mk, mv)?;
                }
                for (q, ch) in codes.chunks(rb).enumerate() {
                    let (kc, ks, vc, vs) = cr.unpack(ch);
                    d.put_coded(l, sinks + q, lk, lv, post, &kc, &ks, &vc, &vs)?;
                }
            }
        }
        let _ = f16_to_f32;
        let _ = Q::Exact;
        Ok(())
    }
}
