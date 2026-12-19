//! One loaded model: the engine (in process), its tokenizer and chat template, and the reply loop that runs tool calls —
//! a port of `harness_core.Session` (KV reuse across turns, context trimming into a memory artifact, streamed file writes cut
//! into 3000-character calls, per-reply file growth cap, live saving of a file being written).

use crate::paths::{Config, Paths};
use crate::reply::{self, cap_cut, char_prefix, chunk_cut, compact_history, file_context, parse_reply, partial_call, resolve_tool, PartialCall, LIVE_EVERY, MAX_CHUNKS};
use crate::template::Tok;
use crate::tools::Tools;
use anyhow::{Context, Result};
use cube_engine::{Backend, End, Engine, Options};
use cube_vault::Vault;
use serde_json::{json, Map, Value as J};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// What the reply loop reports while it runs (the Python harness's `on_text(kind, payload)`).
#[derive(Clone, Debug)]
pub enum Event {
    Thinking(String),
    Assistant(String),
    AssistantNext,
    Tool(String),
    /// {"ev": "round" | "call_stream" | "call" | "result", ...}
    Act(J),
}

pub struct Session {
    pub vault_path: PathBuf,
    pub name: String,
    pub tok: Tok,
    pub eng: Box<dyn Backend>,
    pub eos: Vec<u32>,
    pub chat_mode: bool,
    pub cfg: Config,
    pub banner: String,
    pub how: String,
    /// tokens currently in the engine's KV cache
    fed: Vec<u32>,
    /// set from any thread to end the running generation after the next token
    pub stop: Arc<AtomicBool>,
    /// compute threads of this session
    pub pool: rayon::ThreadPool,
    /// speculative decoding: the draft model (Config 'draft') and the last reply's draft statistics
    pub spec: Spec,
    /// the model's generation_config.json "do_sample" (greedy auto follows it when the model does not reason)
    pub gen_sample: Option<bool>,
    /// this conversation's memory: the harness's summary of its messages that no longer fit the context (set by the
    /// window per reply; a reply that summarises more sends Event::Act {"ev": "memory"})
    pub memory: Option<String>,
}

#[derive(Default)]
pub struct Spec {
    pub draft: Option<Box<dyn Backend>>,
    pub k: usize,
    pub last: Option<cube_engine::spec::SpecStats>,
    /// the last reply ran as a tree
    pub last_tree: bool,
    /// trees (Config tree_w, tree_budget, tree_verify; read before every reply): children per node, nodes per pass
    /// (0 = static chain + side leaves), and the sampled verification
    pub tree_w: usize,
    pub tree_budget: usize,
    pub tree_rrs: bool,
    /// the draft's vault (its prompt cache key)
    pub draft_dir: Option<PathBuf>,
    /// the saved prompt cache this round may load or save (set by `reply`)
    pub pcache: Option<PromptCache>,
    /// what the prompt cache did in the last round
    pub pcache_note: Option<String>,
    /// this conversation's ledger folder (Config kv_ledger; set by the window per reply): its KV cache on disk
    pub ledger: Option<PathBuf>,
    /// what the ledger did in the last round
    pub ledger_note: Option<String>,
    /// a long prompt from scratch is read by the GPU layer-major rebuild where the engine has one (Config fast_reload)
    pub fast_reload: bool,
}

/// A prompt prefix that every conversation shares (system prompt + tool descriptions) and the file its KV cache is saved
/// to: data/kv_cache/<sha1 of vault, compute path, tokens>.ckv. Loaded only by an engine with the same tag, and only if
/// the file holds exactly these tokens.
#[derive(Clone, Debug)]
pub struct PromptCache {
    pub file: PathBuf,
    /// the draft's cache of the same prefix (None: the draft cannot save one; it then reads the prefix itself)
    pub draft_file: Option<PathBuf>,
    pub prefix: Vec<u32>,
    /// total size of data/kv_cache kept (MB): the oldest files beyond it are removed after a save
    pub cap_mb: f64,
}

impl Spec {
    pub fn configure(&mut self, cfg: &Config) {
        self.tree_w = cfg.i64("tree_w").clamp(1, 8) as usize;
        self.tree_budget = cfg.i64("tree_budget").clamp(0, 128) as usize; // also capped by the target's batch per pass
        self.tree_rrs = cfg.str("tree_verify").trim() == "rrs";
    }
}

/// Templates that, with thinking on, rebuild each earlier assistant turn as `'<think> </think>' + content.split('</think>',
/// 1)[1]` (Hermes 4) fail on a turn whose content has no `</think>` - the harness keeps the reasoning apart, so every
/// assistant turn after the first (a tool round, the next question) stopped the reply with a template error. Such turns
/// get their reasoning back in front (`<think>...</think>`, which the template then drops as it intends).
pub fn think_shape(template: &str, think: bool, msgs: &[J]) -> Vec<J> {
    let splits = template.contains("split('</think>'") || template.contains("split(\"</think>\"");
    if !(think && splits) {
        return msgs.to_vec();
    }
    msgs.iter()
        .map(|m| {
            let mut m = m.clone();
            if m["role"] == "assistant" {
                if let Some(c) = m["content"].as_str().filter(|c| !c.contains("</think>")) {
                    let th = m["thinking"].as_str().unwrap_or("").trim().to_string();
                    m["content"] = J::String(format!("<think>\n{th}\n</think>\n\n{c}"));
                }
            }
            m
        })
        .collect()
}

/// The rendered prompt ends with `<think>` (optionally a new line after it): the template opened the reasoning block.
fn ends_in_think(tok: &Tok, ids: &[u32]) -> bool {
    let tail = &ids[ids.len().saturating_sub(3)..];
    tok.decode(tail, false).trim_end().ends_with("<think>")
}

/// Templates that read an earlier assistant turn's reasoning from `reasoning_content` and keep it (Qwen4's
/// `preserve_thinking`): give them the reasoning the harness stores as `thinking`.
pub fn reasoning_shape(template: &str, msgs: Vec<J>) -> Vec<J> {
    if !(template.contains("reasoning_content") && template.contains("preserve_thinking")) {
        return msgs;
    }
    msgs.into_iter()
        .map(|mut m| {
            if m["role"] == "assistant" && m.get("reasoning_content").is_none() {
                if let Some(t) = m["thinking"].as_str().filter(|t| !t.trim().is_empty()) {
                    m["reasoning_content"] = J::String(t.to_string());
                }
            }
            m
        })
        .collect()
}

fn kw_think(think: bool) -> Map<String, J> {
    let mut m = Map::new();
    m.insert("enable_thinking".into(), J::Bool(think));
    m.insert("thinking".into(), J::Bool(think));
    m
}

pub fn sha1_hex8(s: &str) -> String {
    let mut h = sha1_smol::Sha1::new();
    h.update(s.as_bytes());
    h.digest().to_string()[..8].to_string()
}

impl Session {
    pub fn open(p: &Paths, cfg: &Config) -> Result<Session> {
        let vp = crate::paths::resolve_vault(p, cfg, &cfg.str("vault"))?;
        let vault = Vault::open(&vp).with_context(|| format!("cannot open vault {}", vp.display()))?;
        let tok = Tok::from_vault(&vault).with_context(|| format!("no tokenizer in {} (repack, or copy the model's tokenizer files into the vault folder)", vp.display()))?;
        let m = vault.meta().clone();
        crate::template::check_vocab(&tok, m.vocab, &vp)?;
        let gen_sample = vault.file("generation_config.json").and_then(|b| serde_json::from_slice::<J>(&b).ok()).and_then(|g| g["do_sample"].as_bool());
        // Config keel 'auto': decided here from the model, the context and the GPU; the rest of open sees a concrete spec
        let mut cfg_eff = cfg.clone();
        let mut keel_note = None;
        if cfg.str("keel").trim().eq_ignore_ascii_case("auto") {
            let ctx = cfg.i64("ctx").max(64) as usize;
            let gpu = cfg.str("mode") != "cpu" && cube_gpu::gpu().is_some();
            let (spec, why) = keel_auto(m.arch, ctx, gpu);
            cfg_eff.set("keel", json!(spec.clone().unwrap_or_else(|| "off".into())));
            keel_note = Some(match spec {
                Some(sp) => format!("KEEL auto: {sp} ({why})"),
                None => format!("KEEL auto: off ({why})"),
            });
        }
        let cfg = &cfg_eff;
        let eos: Vec<u32> = m.eos.iter().filter(|&&e| e >= 0).map(|&e| e as u32).collect();
        let mut o = Options { ctx: cfg.i64("ctx").max(64) as usize, kv16: cfg.bool("kv16"), route_probe: cfg.bool("route_probe"), expert_read_threads: cfg.i64("expert_read_threads").max(0) as usize, no_expert_overlap: cfg.bool("no_expert_overlap"), ..Default::default() };
        let ram = crate::hw::ram_mb();
        let budget_mb = cfg.f64("resident_mb");
        // pin what fits: the configured amount, else free RAM minus a 1.5 GB reserve and the KV cache
        o.resident_mb = if budget_mb > 0.0 { budget_mb } else { auto_resident_mb(&m, o.ctx, o.kv16, ram.1) };
        o.threads = cfg.i64("threads").max(0) as usize;
        if m.moe.is_some() {
            o.batch = 128;
            // next-layer expert prefetch: -1 / unset = auto (2 for gpt-oss, as measured with the C engine; off for Qwen3-MoE)
            let pf = cfg.get("moe_prefetch").as_i64().unwrap_or(-1);
            o.prefetch = if pf >= 0 { pf as usize } else if m.arch == cube_vault::meta::Arch::Gptoss { 2 } else { 0 };
        }
        let total_mb: f64 = (0..vault.n_streams()).map(|i| vault.stream(i).padded as f64).sum::<f64>() / 1e6;
        // tokens per weight pass when reading a prompt: a dense model that streams pays one SSD read per pass, so read more
        // tokens per pass (Config prefill_batch, 0 = auto: 64 when it streams; at least 32, the tree's node limit)
        let pb = cfg.i64("prefill_batch");
        let qwen4 = m.arch == cube_vault::meta::Arch::Qwen4Moe;
        if pb > 0 {
            o.batch = (pb as usize).clamp(32, if qwen4 { 4096 } else { 512 });
        } else if qwen4 {
            // a pass over a batch of prompt tokens reads nearly every expert of every layer: fewer, larger passes
            o.batch = 1024;
        } else if m.moe.is_none() && o.resident_mb < total_mb {
            o.batch = 64;
        }
        let how = if m.moe.is_some() {
            format!(
                "mixture of experts: attention + output pinned, the most-used experts cached in RAM (up to {:.0} MB of RAM, {}), the rest read from disk",
                o.resident_mb,
                if budget_mb > 0.0 { "fixed RAM budget".to_string() } else { format!("from {:.0} MB free at load", ram.1) }
            )
        } else if o.resident_mb >= total_mb {
            "CPU, all weights pinned in RAM".to_string()
        } else {
            format!("CPU, {:.0} of {:.0} MB pinned in RAM, the rest streamed from the SSD", o.resident_mb.min(total_mb), total_mb)
        };
        let banner = format!(
            "{}: {:?}, {} layers, hidden {}, vocab {}, vault {:.2} GB ({}){}",
            vp.file_name().unwrap().to_string_lossy(),
            m.arch,
            m.layers,
            m.hidden,
            m.vocab,
            total_mb / 1e3,
            if m.lossy { "lossy" } else { "lossless" },
            m.moe.as_ref().map(|x| format!(", {} experts top {}", x.experts, x.top_k)).unwrap_or_default()
        );
        let chat_mode = tok.chat_template.is_some();
        let nth = if o.threads > 0 { o.threads } else { crate::hw::threads().saturating_sub(2).max(1) };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(nth).build()?;
        // the draft first: on the GPU it takes its VRAM before the target sizes its split
        let streams = m.moe.is_none() && o.resident_mb < total_mb;
        let draft = pool.install(|| open_draft(p, cfg, &vp, &vault, &o, streams))?;
        // the NVMe expert file (cube hot-experts), if one was made for this vault and still matches it
        let mut o = o;
        let mut hot_note = None;
        let hot_dir = cube_engine::hot::dir_for(&p.data, &vp);
        if m.moe.is_some() && !cfg.bool("no_hot") && hot_dir.join("hot.json").exists() {
            match cube_engine::hot::HotFile::open(&hot_dir, &vault, &m) {
                Ok(h) => {
                    hot_note = Some(h.describe());
                    o.hot_dir = Some(hot_dir);
                }
                Err(e) => hot_note = Some(format!("NVMe expert file not used: {e:#}")),
            }
        }
        let keel = keel_spec(cfg)?;
        let (mut eng, mut how) = pool.install(|| open_backend(vault, o, cfg, how))?;
        // KEEL (Config keel): set on the empty engine; with a KV device, decode attention reads the codes there
        let has_dev = eng.kvdev(&["STATS"]).map_or(false, |r| r.starts_with("V "));
        if let Some(n) = &keel_note {
            how = format!("{how}; {n}");
        }
        let mut keel_failed = false;
        match &keel {
            Some(spec) => match eng.keel(&["SET", spec]) {
                Some(r) if r.starts_with("OK") => {
                    how = format!("{how}; KEEL KV codec {spec} ({})", r[2..].trim());
                    if has_dev && eng.kvdev(&["KEEL"]).map_or(false, |r| r.starts_with("OK")) {
                        how = format!("{how}, decode attention from the codes on the GPU");
                    }
                }
                Some(r) => {
                    keel_failed = true;
                    how = format!("{how}; KEEL {spec} not applied: {}", r.trim_start_matches("ERR ").trim())
                }
                None => {
                    keel_failed = true;
                    how = format!("{how}; KEEL {spec} not applied: this engine has no KV codec (GPU-resident dense, Qwen4-MoE and architecture-file models)")
                }
            },
            None if has_dev => {
                if eng.kvdev(&["F16"]).map_or(false, |r| r.starts_with("OK")) {
                    how = format!("{how}; decode attention on the GPU (fp16 rows)");
                }
            }
            None => {}
        }
        // a KV device attached for a KEEL that the engine refused: it still serves decode attention from fp16 rows
        if keel_failed && has_dev && eng.kvdev(&["F16"]).map_or(false, |r| r.starts_with("OK")) {
            how = format!("{how}; decode attention on the GPU (fp16 rows)");
        }
        if let Some(n) = hot_note {
            how = format!("{how}; {n}");
        }
        // how that RAM was split (after the VRAM tiers: an output layer moved to the GPU gives its RAM to the cache)
        if let Some((cb, slots)) = eng.expert_cache() {
            how = format!("{how}; RAM split: {:.0} MB pinned, {:.0} MB expert cache (about {slots} experts)", eng.pinned_bytes() as f64 / 1e6, cb as f64 / 1e6);
        }
        let k = cfg.i64("k").clamp(1, 16) as usize;
        let (draft, draft_dir) = match draft {
            Some((d, dhow, dir)) => {
                let tree = if eng.supports_tree() { ", draft trees" } else { "" };
                how = format!("{how}; speculative decoding, k={k}{tree}: {dhow}");
                (Some(d), Some(dir))
            }
            _ => (None, None),
        };
        Ok(Session {
            name: vp.file_name().unwrap().to_string_lossy().into_owned(),
            vault_path: vp,
            tok,
            eng,
            eos,
            chat_mode,
            cfg: cfg.clone(),
            banner,
            how,
            fed: Vec::new(),
            stop: Arc::new(AtomicBool::new(false)),
            pool,
            spec: Spec { draft, k, draft_dir, ..Default::default() },
            gen_sample,
            memory: None,
        })
        .map(|mut s: Session| {
            cube_engine::model::REBUILD_HOOK.set(session_rebuild_hook).ok();
            if cfg.get("kv_ledger").as_bool().unwrap_or(true) {
                s.eng.ledger_keep_codes();
            }
            s
        })
    }

    /// Does the model reason before answering in this reply? gpt-oss always; a thinking template with 'think' on;
    /// a template that opens the reasoning itself.
    pub fn reasons(&self, cfg: &Config, open_think: bool) -> bool {
        let tpl = self.tok.chat_template.as_deref().unwrap_or("");
        open_think || self.harmony() || (cfg.bool("think") && (tpl.contains("enable_thinking") || tpl.contains("<think>")))
    }

    /// Config greedy: on / off, or auto. Auto (the reason is returned for the stats line): greedy when the temperature
    /// is 0; sampled while the model reasons (the Qwen3 / Hermes cards: greedy reasoning can loop; gpt-oss: temperature
    /// 1); otherwise the model's own generation_config.json do_sample; sampled when it says nothing.
    pub fn greedy_now(&self, cfg: &Config, open_think: bool) -> (bool, Option<&'static str>) {
        match greedy_setting(cfg) {
            Some(g) => (g, None),
            None if cfg.f64("temp") <= 0.0 => (true, Some("auto: temperature 0")),
            None if self.reasons(cfg, open_think) => (false, Some("auto: the model reasons")),
            None => match self.gen_sample {
                Some(false) => (true, Some("auto: the model's generation_config")),
                Some(true) => (false, Some("auto: the model's generation_config")),
                None => (false, Some("auto: no greedy hint from the model")),
            },
        }
    }

    /// True for models that call tools in the harmony format (gpt-oss).
    pub fn harmony(&self) -> bool {
        self.tok.chat_template.as_deref().map_or(false, |t| t.contains("<|channel|>"))
    }

    pub fn reset(&mut self) {
        self.eng.reset();
        if let Some(d) = self.spec.draft.as_mut() {
            d.reset();
        }
        self.fed.clear();
    }

    /// The prompt prefix every conversation with this system prompt and these tools starts with (rendered twice with
    /// different user text; the common tokens), when it is long enough to be worth a saved KV cache (Config kv_cache_mb,
    /// 0 = off) and the engine can save one.
    fn prompt_cache(&self, p: &Paths, system: &str, schemas: &[J], cfg: &Config) -> Option<PromptCache> {
        let cap_mb = cfg.f64("kv_cache_mb");
        if !self.chat_mode || cap_mb <= 0.0 {
            return None;
        }
        let tag = self.eng.kv_tag()?;
        let one = |u: &str| {
            let mut m: Vec<J> = if system.is_empty() { Vec::new() } else { vec![json!({"role": "system", "content": system})] };
            m.push(json!({"role": "user", "content": u}));
            self.ids(&m, schemas).ok()
        };
        let (a, b) = (one("\u{1}a")?, one("\u{2}b")?);
        let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        if n < 512 {
            return None;
        }
        let prefix = a[..n].to_vec();
        let key = |dir: &std::path::Path, tag: &str| {
            let vf = ["vault.bin", "vault.cv8", "vault.idx"].iter().filter_map(|f| std::fs::metadata(dir.join(f)).ok()).map(|m| format!("{}:{:?}", m.len(), m.modified().ok())).collect::<Vec<_>>().join(",");
            let mut h = sha1_smol::Sha1::new();
            h.update(format!("{}|{vf}|{tag}|{}|", dir.display(), cfg.bool("kv16")).as_bytes());
            for t in &prefix {
                h.update(&t.to_le_bytes());
            }
            p.data.join("kv_cache").join(format!("{}.ckv", &h.digest().to_string()[..16]))
        };
        let file = key(&self.vault_path, &tag);
        let draft_file = match (self.spec.draft.as_ref().and_then(|d| d.kv_tag()), self.spec.draft_dir.as_ref()) {
            (Some(dt), Some(dd)) => Some(key(dd, &format!("draft|{dt}"))),
            _ => None,
        };
        Some(PromptCache { file, draft_file, prefix, cap_mb })
    }

    fn ids(&self, msgs: &[J], tools: &[J]) -> Result<Vec<u32>> {
        let t = if tools.is_empty() { None } else { Some(J::Array(tools.to_vec())) };
        let think = self.cfg.bool("think");
        let tpl = self.tok.chat_template.as_deref().unwrap_or("");
        let msgs = reasoning_shape(tpl, think_shape(tpl, think, msgs));
        self.tok.apply(&J::Array(msgs), t.as_ref(), &kw_think(think))
    }

    fn decode(&self, out: &[u32]) -> String {
        let v: Vec<u32> = out.iter().copied().filter(|t| !self.eos.contains(t)).collect();
        self.tok.decode(&v, false).replace("<|endoftext|>", "")
    }

    /// Generate from `ids`, reusing the KV cache up to the longest common prefix with what was fed before.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(&mut self, ids: &[u32], max_new: usize, temp: f32, topp: f32, topk: i32, seed: u64, on_tok: &mut (dyn FnMut(&[u32]) + Send)) -> Result<(Vec<u32>, End, cube_engine::GenStats)> {
        self.spec.configure(&self.cfg);
        self.spec.pcache = None;
        let (eng, fed, stop, eos, pool, sp) = (&mut self.eng, &mut self.fed, &self.stop, &self.eos, &self.pool, &mut self.spec);
        pool.install(|| gen_with(eng, sp, fed, stop, eos, ids, max_new, temp, topp, topk, seed, on_tok))
    }

    /// The artifact that keeps this conversation's trimmed messages word for word.
    fn memory_name(&self, history: &[J]) -> String {
        // the conversation's id when the window gave one (stable when earlier messages move into the memory)
        if let Some(id) = self.spec.ledger.as_ref().and_then(|d| d.file_name()).map(|f| f.to_string_lossy().into_owned()) {
            return format!("memory-{}", sha1_hex8(&id));
        }
        let first = history.iter().find(|m| m["role"] == "user").and_then(|m| m["content"].as_str()).filter(|s| !s.is_empty()).unwrap_or("chat");
        format!("memory-{}", sha1_hex8(first))
    }

    /// The conversation no longer fits: pick the oldest messages after the system prompt, up to `batch` tokens (and at
    /// most half the context) and at least enough to fit again, and have the model fold them into the memory. The
    /// summary prompt is the conversation as it already sits in the KV cache (system + the messages up to some point)
    /// plus one instruction, so only the instruction and the summary are computed. Returns (messages summarised, memory).
    #[allow(clippy::too_many_arguments)]
    fn summarise_batch(&mut self, msgs: &[J], s0: usize, last_user: usize, schemas: &[J], ctx: usize, max_new: usize, batch: usize, had_memory: bool, cfg: &Config, on: &mut (dyn FnMut(Event) + Send)) -> Result<Option<(usize, String)>> {
        let mem_tokens = (cfg.i64("memory_tokens").max(128) as usize).min(ctx / 4);
        let total = self.ids(msgs, schemas)?.len();
        let target = batch.min(ctx / 2).max(1);
        let mut d = 0usize;
        let mut removed = 0usize;
        // the batch must itself fit in one summary prompt (with the instruction and the summary): a longer overflow is
        // folded in batch after batch (the caller repeats)
        let instruction = |d: usize, removed: usize, quote: &str| -> String {
            format!(
                "[Harness] This conversation has grown past the model's context. The {d} oldest message(s) after the system prompt (about {removed} tokens, ending with: \"{quote}\") are about to leave your context. Write the conversation memory: {}one summary that keeps every fact, decision, name, number, file or artifact name, code identifier, preference of the user and open task from {}, in order, and drops small talk. Plain text, at most {} words. Reply with the memory only.",
                if had_memory { "merge the existing conversation memory (in the system prompt) and those messages into " } else { "" },
                if had_memory { "both" } else { "those messages" },
                mem_tokens * 3 / 5
            )
        };
        let instr_room = self.ids(&[json!({"role": "user", "content": instruction(9999, 999999, &"x".repeat(90))})], schemas)?.len() + 16;
        while s0 + d < last_user {
            let head = self.ids(&msgs[..s0 + d + 1], schemas)?.len();
            if d > 0 && head + instr_room + mem_tokens > ctx {
                break;
            }
            d += 1;
            let mut trial = msgs[..s0].to_vec();
            trial.extend_from_slice(&msgs[s0 + d..]);
            let len = self.ids(&trial, schemas)?.len();
            removed = total.saturating_sub(len);
            // room for the memory block: the summary (re-tokenized, it can run a little longer) and its heading
            if removed >= target && len + mem_tokens * 5 / 4 + 128 + max_new <= ctx {
                break;
            }
        }
        let _ = instr_room;
        if d == 0 {
            return Ok(None);
        }
        let last = msgs[s0 + d - 1]["content"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
        let quote: String = last.chars().take(90).collect();
        let instruction = instruction(d, removed, &quote);
        // the conversation prefix (cached) + the instruction, shortened from the end until the summary fits
        let mut k = last_user;
        let sids = loop {
            let mut sm = msgs[..k].to_vec();
            sm.push(json!({"role": "user", "content": instruction}));
            let ids = self.ids(&sm, schemas)?;
            if ids.len() + mem_tokens <= ctx {
                break ids;
            }
            if k <= s0 + d {
                on(Event::Tool(format!("[memory] not summarised: the {d} oldest messages and the instruction do not fit the context with room for a {mem_tokens}-token summary\n")));
                return Ok(None);
            }
            k -= 1;
        };
        on(Event::Act(json!({"ev": "memory_start", "dropped": d, "tokens": removed})));
        on(Event::Tool(format!("[memory] summarising the {d} oldest messages (~{removed} tokens) into the conversation memory ...\n")));
        let t0 = Instant::now();
        let (out, _, st) = self.generate(&sids, mem_tokens, 0.0, 1.0, 1, 0, &mut |_| {})?;
        let text = parse_reply(&self.decode(&out)).answer.trim().to_string();
        if text.is_empty() {
            return Ok(None);
        }
        on(Event::Tool(format!(
            "[memory] {} words in {:.1} s (summary prompt {} tokens, {} of them read: the rest came from the KV cache)\n",
            text.split_whitespace().count(),
            t0.elapsed().as_secs_f64(),
            sids.len(),
            st.prefill_tokens
        )));
        Ok(Some((d, text)))
    }

    /// Append trimmed turns verbatim to the artifact memory-<id> and return the note that replaces them.
    fn archive(&self, history: &[J], dropped: &[J], tools: &Tools) -> Option<String> {
        let a = &tools.artifacts;
        let name = self.memory_name(history);
        let mut lines = Vec::new();
        for m in dropped {
            let mut body = m["content"].as_str().unwrap_or("").to_string();
            if let Some(tc) = m.get("tool_calls").and_then(|t| t.as_array()).filter(|a| !a.is_empty()) {
                let f: Vec<J> = tc.iter().map(|t| t.get("function").cloned().unwrap_or_else(|| t.clone())).collect();
                body = if body.is_empty() { String::new() } else { body + "\n" } + &serde_json::to_string(&f).unwrap();
            }
            lines.push(format!("### {}\n{}\n", m["role"].as_str().unwrap_or(""), body));
        }
        if !a.root.join(&name).join(".artifact.json").exists() {
            a.act(&json!({"action": "create", "name": name, "type": "note", "title": "Earlier conversation (moved out of the context window)"}));
        }
        a.act(&json!({"action": "append", "name": name, "content": lines.join("\n")}));
        Some(format!(
            "[Harness note: {} earlier message(s) of this conversation were moved out of the context window into the artifact '{name}' (notes.md), word for word. If you need them, read it with the artifact tool (action 'read', name '{name}').]",
            dropped.len()
        ))
    }

    /// history: [{role, content, ...}] including the new user message. Streams through `on`; runs the tool calls the model
    /// makes (enabled tools only) and continues. Returns the new messages to append and a stats line.
    pub fn reply(&mut self, p: &Paths, history: &[J], system: &str, tools: &Tools, enabled: &[String], max_tool_rounds: usize, on: &mut (dyn FnMut(Event) + Send), should_stop: &(dyn Fn() -> bool + Sync)) -> Result<(Vec<J>, String)> {
        let cfg = self.cfg.clone();
        self.eng.abort_flag().store(false, Ordering::SeqCst);
        let mut schemas = tools.schemas(enabled);
        let mut acts = tools.actions(enabled);
        let mut nextra = tools.extras().len();
        let mut system = system.to_string();
        if !schemas.is_empty() {
            let auto = crate::skills::tool_skill_text(&p.skills(), &schemas, self.harmony());
            if !auto.is_empty() {
                system = if system.is_empty() { auto } else { format!("{}\n\n{auto}", system).trim().to_string() };
            }
        }
        let max_new = cfg.i64("max_new").max(1) as usize;
        let ctx = cfg.i64("ctx").max(64) as usize;
        let mut new_msgs: Vec<J> = Vec::new();
        let mut stats = String::new();
        let (mut rnd, mut budget, mut chunks, mut conts) = (-1i64, max_tool_rounds as i64 + 1, 0usize, 0usize);
        // Config max_continues: a reply cut by the max-new-tokens limit carries on this many more times (0 = off)
        let max_cont = cfg.i64("max_continues").max(0) as usize;
        let mut maxc = 0usize;
        let mut cont: Vec<u32> = Vec::new();
        let mut carry: Option<(String, String)> = None;
        let cap_chars: i64 = { let g = cfg.i64("max_file_growth"); if g > 0 { g } else { 4 * max_new as i64 } };
        let mut written: i64 = 0;
        let mut capped = false;
        tools.artifacts.live_keep();
        self.spec.pcache = self.prompt_cache(p, &system, &schemas, &cfg);
        self.spec.fast_reload = !matches!(cfg.str("fast_reload").as_str(), "off" | "false");
        // the conversation memory (summaries of earlier 32K-token batches) rides in the system prompt
        let base_system = system.clone();
        let mut memory = self.memory.clone().filter(|m| !m.trim().is_empty());
        let mem_name = self.memory_name(history);
        if let Some(m) = &memory {
            system = with_memory(&base_system, m, &mem_name);
        }
        let mem_batch = cfg.i64("memory_batch").max(0) as usize;
        let mut skip = 0usize; // history messages summarised during this reply
        let hist: Vec<J> = history.iter().filter(|m| matches!(m["role"].as_str(), Some("user" | "assistant" | "tool"))).cloned().collect();
        while rnd + 1 < budget {
            rnd += 1;
            // a plugin the model wrote and the user allowed in this reply: offer it from the next round on
            if tools.extras().len() != nextra {
                nextra = tools.extras().len();
                schemas = tools.schemas(enabled);
                acts = tools.actions(enabled);
                self.spec.pcache = None;
            }
            let mut msgs: Vec<J> = if system.is_empty() { Vec::new() } else { vec![json!({"role": "system", "content": system})] };
            msgs.extend(hist[skip..].iter().chain(new_msgs.iter()).filter(|m| matches!(m["role"].as_str(), Some("user" | "assistant" | "tool"))).cloned());
            let mut msgs = compact_history(&msgs, 1);
            let mut ids: Vec<u32>;
            if self.chat_mode {
                ids = self.ids(&msgs, &schemas)?;
                let mut s0 = usize::from(!system.is_empty());
                let mut last_user = msgs.iter().rposition(|m| m["role"] == "user").unwrap_or(0);
                // too long: summarise the oldest batch (up to memory_batch tokens) into the conversation memory
                let mut passes = 0;
                while ids.len() + cont.len() + max_new > ctx && mem_batch > 0 && cont.is_empty() && s0 < last_user && passes < 16 {
                    passes += 1;
                    match self.summarise_batch(&msgs, s0, last_user, &schemas, ctx, max_new, mem_batch, memory.is_some(), &cfg, on) {
                        Ok(Some((d, text))) => {
                            let gone: Vec<J> = msgs[s0..s0 + d].to_vec();
                            let _ = self.archive(history, &gone, tools);
                            skip += d;
                            memory = Some(text.clone());
                            self.memory = memory.clone();
                            system = with_memory(&base_system, &text, &mem_name);
                            on(Event::Act(json!({"ev": "memory", "text": text, "dropped": d})));
                            msgs = if system.is_empty() { Vec::new() } else { vec![json!({"role": "system", "content": system})] };
                            msgs.extend(hist[skip..].iter().chain(new_msgs.iter()).cloned());
                            msgs = compact_history(&msgs, 1);
                            ids = self.ids(&msgs, &schemas)?;
                            s0 = usize::from(!system.is_empty());
                            last_user = msgs.iter().rposition(|m| m["role"] == "user").unwrap_or(0);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            on(Event::Tool(format!("[memory] not summarised: {e:#}\n")));
                            break;
                        }
                    }
                }
                let mut dropped: Vec<J> = Vec::new();
                while ids.len() + cont.len() + max_new > ctx {
                    if s0 >= last_user {
                        break; // never drop the current request
                    }
                    dropped.push(msgs.remove(s0));
                    last_user -= 1;
                    ids = self.ids(&msgs, &schemas)?;
                }
                if !dropped.is_empty() {
                    if let Some(note) = self.archive(history, &dropped, tools) {
                        msgs.insert(s0, json!({"role": "user", "content": note}));
                        ids = self.ids(&msgs, &schemas)?;
                        last_user += 1;
                        // the note itself takes room: drop more after it until the prompt fits again
                        while ids.len() + cont.len() + max_new > ctx && s0 + 1 < last_user {
                            let m = msgs.remove(s0 + 1);
                            last_user -= 1;
                            let _ = self.archive(history, &[m], tools);
                            ids = self.ids(&msgs, &schemas)?;
                        }
                    }
                }
            } else {
                let text: String = msgs.iter().map(|m| m["content"].as_str().unwrap_or("")).collect();
                ids = self.tok.tk.encode(text.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
                let keep = ctx.saturating_sub(max_new + cont.len() + 1);
                if ids.len() > keep {
                    ids = ids[ids.len() - keep..].to_vec();
                }
            }
            let pre = cont.clone();
            // a template that opens the reasoning itself (Qwen4: the prompt ends in `<think>`): the output starts inside it
            let open_think = self.chat_mode && ends_in_think(&self.tok, &ids);
            ids.extend_from_slice(&pre);
            let (mut shown_t, mut shown_a) = carry.take().unwrap_or_default();
            let mut last_pc = (Instant::now() - std::time::Duration::from_secs(10), -1i64);
            let mut cut_at: Option<usize> = None;
            let mut cut_pc: Option<PartialCall> = None;
            let mut cut_capped = false;
            let mut cut_ui = false;
            let mut live_t = Instant::now() - std::time::Duration::from_secs(10);
            let mut lkey: Option<(String, Option<String>, String)> = None;
            on(Event::Act(json!({"ev": "round", "n": rnd + 1})));
            let seed: u64 = match cfg.get("seed") {
                J::Number(n) => n.as_u64().unwrap_or(1),
                J::String(s) if !s.trim().is_empty() => s.trim().parse().unwrap_or(1),
                _ => (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros() % (1u128 << 62)) as u64,
            };
            let (greedy, greedy_why) = self.greedy_now(&cfg, open_think);
            let (temp, topp, topk) = if greedy { (0.0f32, 1.0f32, 1i32) } else { (cfg.f64("temp") as f32, cfg.f64("top_p") as f32, cfg.i64("top_k") as i32) };
            on(Event::Act(json!({"ev": "prompt", "tokens": ids.len()})));
            let t0 = Instant::now();
            let stop = self.stop.clone();
            let has_tools = !schemas.is_empty();
            // stream reasoning and answer separately; each only ever grows
            let (out, end, st) = {
                let tok_ref = &self.tok;
                let eos = self.eos.clone();
                let arts = tools.artifacts.clone();
                let acts_ref = &acts;
                let mut on_tok = |o: &[u32]| {
                    let mut all = pre.clone();
                    all.extend_from_slice(o);
                    let v: Vec<u32> = all.iter().copied().filter(|t| !eos.contains(t)).collect();
                    let raw_now = tok_ref.decode(&v, false).replace("<|endoftext|>", "");
                    let raw_now = if open_think { format!("<think>{raw_now}") } else { raw_now };
                    let r = parse_reply(&raw_now);
                    let pc = if has_tools { partial_call(&raw_now) } else { None };
                    if let Some(pc) = &pc {
                        if last_pc.0.elapsed().as_secs_f64() > 0.12 || pc.chars as i64 - last_pc.1 > 400 {
                            last_pc = (Instant::now(), pc.chars as i64);
                            on(Event::Act(json!({"ev": "call_stream", "name": pc.name, "action": pc.action, "target": pc.target, "path": pc.path, "text": pc.text, "chars": pc.chars, "type": pc.kind, "title": pc.title})));
                        }
                    }
                    let art = pc.as_ref().filter(|pc| {
                        pc.text.is_some() && pc.target.is_some() && matches!(pc.action.as_deref(), Some("write" | "append" | "create")) && resolve_tool(acts_ref, &pc.name, &json!({})).0 == "artifact"
                    });
                    if let (Some(pc), None) = (art, cut_at) {
                        let text = pc.text.as_deref().unwrap();
                        let room = cap_chars - written;
                        let k = if text.chars().count() as i64 >= room {
                            cut_capped = true;
                            Some(cap_cut(text, room))
                        } else {
                            chunk_cut(text, false)
                        };
                        if let Some(k) = k {
                            // enough for one call: stop at the end of this line
                            cut_at = Some(k);
                            cut_pc = Some(pc.clone());
                            stop.store(true, Ordering::SeqCst);
                        } else if live_t.elapsed().as_secs_f64() > LIVE_EVERY {
                            live_t = Instant::now();
                            let t = pc.target.clone().unwrap();
                            lkey = Some((t.clone(), pc.path.clone(), pc.action.clone().unwrap()));
                            arts.live_update(&t, pc.path.as_deref(), pc.action.as_deref().unwrap(), text, pc.title.as_deref(), pc.kind.as_deref());
                        }
                    }
                    if should_stop() && !cut_ui {
                        cut_ui = true;
                        stop.store(true, Ordering::SeqCst);
                    }
                    if r.thinking.starts_with(&shown_t) && r.thinking.len() > shown_t.len() {
                        on(Event::Thinking(r.thinking[shown_t.len()..].to_string()));
                        shown_t = r.thinking.clone();
                    }
                    if r.answer.starts_with(&shown_a) && r.answer.len() > shown_a.len() {
                        on(Event::Assistant(r.answer[shown_a.len()..].to_string()));
                        shown_a = r.answer.clone();
                    }
                };
                self.spec.configure(&self.cfg);
                let (eng, fed, stp, eosv, sp) = (&mut self.eng, &mut self.fed, &self.stop, &self.eos, &mut self.spec);
                self.pool.install(|| gen_with(eng, sp, fed, stp, eosv, &ids, max_new, temp, topp, topk, seed, &mut on_tok))?
            };
            let hot = self.eng.hot_stats();
            let experts = self.eng.expert_tiers().map(|(r, d, m, rc, dc)| {
                let t = (r + d + m).max(1) as f64;
                let base = format!("experts since load: {:.0}% RAM ({rc} slots), {:.0}% VRAM ({dc} slots)", 100.0 * r as f64 / t, 100.0 * d as f64 / t);
                match hot {
                    Some((hn, hh, bad)) => format!(
                        "{base}, {:.0}% NVMe file ({hn} experts{}), {:.0}% read from the vault",
                        100.0 * hh as f64 / t,
                        if bad > 0 { format!(", {bad} copies did not match the vault and were read from it: rebuild the file") } else { String::new() },
                        100.0 * m.saturating_sub(hh) as f64 / t
                    ),
                    None => format!("{base}, {:.0}% read", 100.0 * m as f64 / t),
                }
            });
            let io = (st.decode_tokens > 0 && st.streamed_mb_tok > 0.0).then(|| {
                // reads overlap compute and each other, so their summed time can pass the token time: report the wait
                format!("{:.0} MB read per token at {:.0} MB/s; waiting for the disk {:.0}% of the token time", st.streamed_mb_tok, st.read_mbps, st.stall_pct)
            });
            on(Event::Act(json!({"ev": "prefill", "tokens": ids.len(), "new": st.prefill_tokens, "s": st.prefill_ms / 1e3, "tok_s": st.tok_s, "cache": self.spec.pcache_note.clone(), "experts": experts, "io": io, "routes": self.eng.route_probe()})));
            let mut out_all = pre.clone();
            out_all.extend_from_slice(&out);
            cont.clear();
            let mut reason = end.as_str().to_string();
            if end == End::Ctx && self.chat_mode && conts < 4 && cut_at.is_none() && !cut_ui {
                cont = out_all; // compact the history and carry on
                conts += 1;
                budget += 1;
                carry = Some((shown_t, shown_a));
                on(Event::Act(json!({"ev": "round", "n": rnd + 2})));
                continue;
            }
            // the token limit: carry on from where it stopped (the engine keeps those tokens, so nothing is read again);
            // a cut inside a tool call goes to the file-chunk handling below instead
            if end == End::Max && maxc < max_cont && cut_at.is_none() && !cut_ui && !should_stop() {
                let raw = self.decode(&out_all);
                if !(has_tools && partial_call(&raw).is_some()) {
                    cont = out_all;
                    maxc += 1;
                    budget += 1;
                    carry = Some((shown_t, shown_a));
                    on(Event::Act(json!({"ev": "round", "n": rnd + 2, "continue": maxc})));
                    continue;
                }
            }
            let raw = self.decode(&out_all);
            let raw = if open_think { format!("<think>{raw}") } else { raw };
            let r = parse_reply(&raw);
            if cut_at.is_none() && end == End::Max && has_tools {
                // the token limit hit mid-file: save what is complete
                if let Some(pc) = partial_call(&raw) {
                    if pc.text.as_deref().map_or(false, |t| !t.is_empty())
                        && pc.target.is_some()
                        && matches!(pc.action.as_deref(), Some("write" | "append" | "create"))
                        && resolve_tool(&acts, &pc.name, &json!({})).0 == "artifact"
                    {
                        let text = pc.text.clone().unwrap();
                        let cc = cap_cut(&text, cap_chars - written);
                        let k = chunk_cut(&text, true).unwrap().min(cc);
                        cut_at = Some(k);
                        if k < text.trim_end_matches('\n').chars().count() && k == cc {
                            cut_capped = true;
                        }
                        cut_pc = Some(pc);
                    }
                }
            }
            if let Some((t, pth, a)) = lkey.take() {
                tools.artifacts.live_end(&t, pth.as_deref(), &a);
            }
            stats = format!(
                "{} tokens in {:.1}s, {:.3} tok/s decode, stop: {}; prompt {} tokens ({} new, read in {:.1}s)",
                out_all.len(),
                t0.elapsed().as_secs_f64(),
                st.tok_s,
                reason,
                ids.len(),
                st.prefill_tokens,
                st.prefill_ms / 1e3
            );
            if let Some(w) = greedy_why {
                stats += &format!(", {} ({w})", if greedy { "greedy" } else { "sampled" });
            }
            if maxc > 0 {
                stats += &format!(", continued {maxc} time{} past the {max_new}-token limit", if maxc == 1 { "" } else { "s" });
            }
            if let Some(n) = &self.spec.pcache_note {
                stats += &format!(", {n}");
            }
            if let Some(n) = &self.spec.ledger_note {
                stats += &format!(", {n}");
                if let Some(w) = self.eng.warm_status() {
                    stats += &format!(", {w}");
                }
            }
            if let Some(ss) = &self.spec.last {
                stats += &if self.spec.last_tree {
                    format!(", {:.2} tokens per target pass, tree of {:.0} nodes", out.len() as f64 / (ss.passes + 1) as f64, ss.drafted as f64 / ss.passes.max(1) as f64)
                } else {
                    format!(", {:.2} tokens per target pass, drafts kept {}/{}", out.len() as f64 / (ss.passes + 1) as f64, ss.kept, ss.drafted)
                };
            }
            let mut calls: Vec<(String, J)> = if has_tools { r.calls.iter().map(|(n, a)| resolve_tool(&acts, n, a)).collect() } else { Vec::new() };
            let mut chunk: Option<String> = None;
            if cut_at == Some(0) && cut_capped {
                cut_at = None; // nothing fits any more
                capped = true;
            }
            if let (Some(k), true) = (cut_at.filter(|&k| k > 0), chunks < MAX_CHUNKS) {
                // build the call ourselves from the streamed part
                let pc = cut_pc.clone().unwrap();
                let part = char_prefix(pc.text.as_deref().unwrap_or(""), k);
                let act = pc.action.clone().unwrap_or_default();
                let mut args = json!({"action": act, "name": pc.target, "content": part});
                if let Some(pp) = &pc.path {
                    args["path"] = J::String(pp.clone());
                }
                if act == "create" {
                    if let Some(t) = &pc.kind {
                        args["type"] = J::String(t.clone());
                    }
                    if let Some(t) = &pc.title {
                        args["title"] = J::String(t.clone());
                    }
                }
                calls = vec![("artifact".into(), args)];
                chunk = Some(part);
                chunks += 1;
                budget += 1;
                if reason == "stop" {
                    reason = "chunk".into();
                }
            }
            if reason == "max" && chunk.is_none() {
                for (_, a) in calls.iter_mut() {
                    if let Some(e) = a.get("_error").and_then(|x| x.as_str()).map(str::to_string) {
                        a["_error"] = J::String(format!("{e} (this reply stopped at the max-new-tokens limit of {max_new})"));
                    }
                }
            }
            let mut msg = json!({"role": "assistant", "content": r.answer, "meta": {"stats": stats}});
            if !r.thinking.is_empty() {
                msg["thinking"] = J::String(r.thinking.clone());
            }
            if !calls.is_empty() && r.harmony {
                // gpt-oss: structured call; the chat template renders it as 'to=functions.NAME ... <|call|>'
                calls.truncate(1);
                msg["content"] = J::String(String::new());
                msg["tool_calls"] = J::Array(calls.iter().map(|(n, a)| json!({"type": "function", "function": {"name": n, "arguments": a}})).collect());
            } else if chunk.is_some() {
                // <tool_call> models: store the call we completed, not the cut-off text
                let before = parse_reply(raw.split("<tool_call>").next().unwrap_or("")).answer;
                let call = if raw.contains("<function=") {
                    // the XML form the model wrote (Qwen4)
                    let mut x = format!("<function={}>\n", calls[0].0);
                    if let J::Object(o) = &calls[0].1 {
                        for (k, v) in o {
                            x += &format!("<parameter={k}>\n{}\n</parameter>\n", v.as_str().map_or_else(|| v.to_string(), str::to_string));
                        }
                    }
                    x + "</function>"
                } else {
                    serde_json::to_string(&json!({"name": calls[0].0, "arguments": calls[0].1})).unwrap()
                };
                msg["content"] = J::String(format!("{}<tool_call>\n{call}\n</tool_call>", if before.is_empty() { String::new() } else { before + "\n" }));
            }
            new_msgs.push(msg);
            if calls.is_empty() || cut_ui || should_stop() {
                break;
            }
            for i_c in 0..calls.len() {
                let (name, mut args) = calls[i_c].clone();
                if name == "artifact" && args.get("_error").is_none() {
                    let key = if args["action"] == "edit" { "new" } else { "content" };
                    if matches!(args["action"].as_str(), Some("write" | "append" | "create" | "edit")) && args[key].is_string() {
                        let room = cap_chars - written;
                        let body = args[key].as_str().unwrap().to_string();
                        if capped || room <= 0 {
                            args["_error"] = J::String(format!(
                                "the per-reply file growth limit ({} characters) is already reached. Do not write more in this reply: tell the user the file is incomplete; they can say 'continue' in their next message.",
                                fmt_int(cap_chars)
                            ));
                        } else if body.chars().count() as i64 > room {
                            let k2 = cap_cut(&body, room);
                            args[key] = J::String(char_prefix(&body, k2));
                            capped = true;
                            if chunk.is_some() {
                                chunk = Some(args[key].as_str().unwrap().to_string());
                            }
                        }
                        if args.get("_error").is_none() {
                            written += args[key].as_str().unwrap().chars().count() as i64;
                        }
                        calls[i_c] = (name.clone(), args.clone());
                        if cut_capped {
                            capped = true;
                        }
                    }
                }
                on(Event::Act(json!({"ev": "call", "name": name, "args": args})));
                // only enabled tools run (the Python harness ran any loaded plugin a model named, enabled or not)
                let mut res = match args.get("_error").and_then(|e| e.as_str()) {
                    Some(e) => format!("error: {e}"),
                    None if enabled.iter().any(|e| crate::tools::on(e, &name)) || tools.is_extra(&name) => tools.run(&name, &args),
                    None => format!(
                        "error: no tool named '{name}'. Available tools: {}. Call a tool by its name and put the operation in its arguments (e.g. artifact with action='create').",
                        acts.iter().map(|a| a.0.clone()).collect::<Vec<_>>().join(", ")
                    ),
                };
                let mut fctx = String::new();
                if name == "artifact" && !res.starts_with("error") && matches!(args["action"].as_str(), Some("write" | "append" | "create" | "edit")) {
                    if let Ok(d) = tools.artifacts.dir(args["name"].as_str().unwrap_or(""), true) {
                        let m = tools.artifacts.meta(&d);
                        if let Ok((fp, _)) = tools.artifacts.file(&d, args["path"].as_str(), &m) {
                            fctx = file_context(&String::from_utf8_lossy(&std::fs::read(fp).unwrap_or_default()), 40, 60);
                        }
                    }
                }
                if capped && !res.starts_with("error") {
                    res += &format!(
                        "\nThe per-reply file growth limit ({} characters) is reached, so the harness saved the content up to the last whole line that fits. Stop writing now. Tell the user the file is incomplete, what remains to be written, and that they can say 'continue' in their next message to resume from the last saved line.\n{fctx}",
                        fmt_int(cap_chars)
                    );
                } else if let Some(c) = chunk.as_ref().filter(|_| !res.starts_with("error")) {
                    res += &format!(
                        "\nThat call was ended by the harness after {} characters (the end of a line), to keep each call small. Continue the same file now: call artifact with action 'append', name '{}'{}, with content that starts right after the last saved line shown below. Keep it consistent with the outline (same names, styles and structure). Do not repeat anything already saved. When the file is complete, stop calling tools and tell the user.\n{fctx}",
                        c.chars().count(),
                        args["name"].as_str().unwrap_or(""),
                        args["path"].as_str().map(|p| format!(", path '{p}'")).unwrap_or_default()
                    );
                }
                on(Event::Tool(format!("-> {name}({})\n", reply::trunc(&serde_json::to_string(&args).unwrap(), 160))));
                new_msgs.push(json!({"role": "tool", "content": res, "meta": {"tool": name, "args": args}}));
                on(Event::Tool(format!("[{name}] {res}\n")));
                on(Event::Act(json!({"ev": "result", "name": name, "args": args, "text": res})));
            }
            on(Event::AssistantNext);
        }
        // this conversation's KV cache to its ledger (32K-token batches; unchanged batches are not rewritten)
        if let Some(dir) = self.spec.ledger.clone() {
            let t0 = Instant::now();
            let fed = self.fed.clone();
            match self.eng.save_ledger(&dir, &fed) {
                Ok(r) => {
                    stats += &format!(", {r} in {:.1} s", t0.elapsed().as_secs_f64());
                    if let Some(root) = dir.parent() {
                        prune_ledgers(root, cfg.f64("ledger_mb"), &dir);
                    }
                }
                Err(e) => stats += &format!(", ledger not saved ({e:#})"),
            }
        }
        Ok((new_msgs, stats))
    }
}

/// Keep data/kv_cache within `cap_mb`: remove the least recently used .ckv files (never `keep`).
fn prune_kv_cache(dir: &std::path::Path, cap_mb: f64, keep: &std::path::Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut v: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "ckv"))
        .filter_map(|p| std::fs::metadata(&p).ok().map(|m| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), p)))
        .collect();
    v.sort();
    let mut total: u64 = v.iter().map(|x| x.1).sum();
    for (_, len, p) in v {
        if total as f64 <= cap_mb * 1e6 {
            break;
        }
        if p != keep && std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}

/// New prompt tokens from which the GPU rebuild reads the prompt (Config fast_reload).
pub const FAST_RELOAD_MIN: usize = 512;

/// serve-style rebuild hook for the session (cube-gpu's layer-major rebuild; gpt-oss only)
fn session_rebuild_hook(e: &mut cube_engine::Engine, toks: &[u32], precise: bool) -> Result<String> {
    let t0 = Instant::now();
    let r = cube_gpu::rebuild(e, toks, &cube_gpu::RebuildOpts { prof: false, io_threads: 4, precise, routes: true })?;
    // the rebuild's own wall time (KEEL coding included), apart from the warm-up after it
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let warm = warm_after_rebuild(e, &r);
    Ok(format!("{ms:.0} {} {}{}", e.pos, if precise { "precise" } else { "fast" }, warm.map(|w| format!("|{w}")).unwrap_or_default()))
}

/// After a GPU rebuild: fill the expert caches from its routing counts (the prompt never went through them). A note,
/// or None without an expert cache.
pub fn warm_after_rebuild(e: &mut cube_engine::Engine, r: &cube_gpu::RebuildReport) -> Option<String> {
    // every token's choices (RebuildOpts::routes): weighted as the cache weighs uses; else the counts over the prompt
    let ne = e.meta().moe.as_ref().map_or(0, |m| m.experts);
    let s = if !r.routes.is_empty() && ne > 0 {
        let per: Vec<Vec<f32>> = r.routes.iter().map(|ids| route_scores(ids, r.tokens, ne)).collect();
        e.expert_scores_by_layer(&per)?
    } else {
        e.expert_scores(&r.counts, r.tokens)?
    };
    Some(match e.warm_experts(&s)? {
        Ok(w) => w,
        Err(err) => format!("experts not warmed ({err:#})"),
    })
}

/// One layer's expert scores from every token's top-k choices (`ids`: tokens x k, token order), weighed as the expert
/// cache weighs uses: +1 per use, all halved every 32 tokens, so the last tokens of the prompt decide (they are what
/// decoding continues from). Plus 0.01 x the uses per token over the whole prompt, so experts last used long ago still
/// rank (by how often) instead of decaying to 0 on a long prompt.
pub fn route_scores(ids: &[i32], tokens: usize, ne: usize) -> Vec<f32> {
    let mut s = vec![0f64; ne];
    let mut all = vec![0f64; ne];
    let k = if tokens == 0 { 0 } else { ids.len() / tokens };
    if k == 0 {
        return vec![0.0; ne];
    }
    for (t, row) in ids.chunks(k).enumerate() {
        // halvings between token t and the end of the prompt
        let age = (tokens - 1 - t) / 32;
        let w = if age >= 1000 { 0.0 } else { 0.5f64.powi(age as i32) };
        for &e in row {
            if e >= 0 && (e as usize) < ne {
                s[e as usize] += w;
                all[e as usize] += 1.0;
            }
        }
    }
    s.iter().zip(&all).map(|(a, b)| (a + 0.01 * b / tokens as f64) as f32).collect()
}

/// The system prompt with the conversation memory appended.
pub fn with_memory(system: &str, memory: &str, artifact: &str) -> String {
    let block = format!(
        "## Conversation memory\nEarlier messages of this conversation no longer fit your context; the harness summarised them here (the full text is in the artifact '{artifact}', notes.md, if you need a detail):\n{}",
        memory.trim()
    );
    if system.trim().is_empty() {
        block
    } else {
        format!("{}\n\n{block}", system.trim_end())
    }
}

/// The ledger folder of conversation `conv` (Config kv_ledger on; None for no conversation or an engine without one).
pub fn ledger_dir(p: &Paths, cfg: &Config, conv: &str) -> Option<PathBuf> {
    let id: String = conv.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    (cfg.get("kv_ledger").as_bool().unwrap_or(true) && !id.is_empty()).then(|| p.data.join("kv_ledger").join(id))
}

/// Keep data/kv_ledger under `cap_mb` (0 = no cap): the conversations used longest ago go first, never `keep`.
pub fn prune_ledgers(root: &std::path::Path, cap_mb: f64, keep: &std::path::Path) {
    if cap_mb <= 0.0 {
        return;
    }
    let size = |d: &std::path::Path| -> u64 { std::fs::read_dir(d).map(|r| r.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0) };
    let mut v: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(root)
        .map(|r| r.flatten().map(|e| e.path()).filter(|p| p.is_dir()).map(|p| (std::fs::metadata(p.join("ledger.json")).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), size(&p), p)).collect())
        .unwrap_or_default();
    v.sort();
    let mut total: u64 = v.iter().map(|x| x.1).sum();
    for (_, len, d) in v {
        if total as f64 <= cap_mb * 1e6 {
            break;
        }
        if d != keep && std::fs::remove_dir_all(&d).is_ok() {
            total -= len;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gen_with(
    eng: &mut Box<dyn Backend>,
    sp: &mut Spec,
    fed: &mut Vec<u32>,
    stop: &Arc<AtomicBool>,
    eos: &[u32],
    ids: &[u32],
    max_new: usize,
    temp: f32,
    topp: f32,
    topk: i32,
    seed: u64,
    on_tok: &mut (dyn FnMut(&[u32]) + Send),
) -> Result<(Vec<u32>, End, cube_engine::GenStats)> {
    let mut lcp = fed.iter().zip(ids).take_while(|(a, b)| a == b).count();
    lcp = lcp.min(ids.len().saturating_sub(1));
    let draft = &mut sp.draft;
    let reset = |eng: &mut Box<dyn Backend>, draft: &mut Option<Box<dyn Backend>>, fed: &mut Vec<u32>| {
        eng.reset();
        if let Some(d) = draft.as_mut() {
            d.reset();
        }
        fed.clear();
    };
    if lcp > 0 {
        // e.g. a sliding-window ring cannot roll back that far
        if eng.set_pos(lcp).is_err() || draft.as_mut().map_or(false, |d| d.set_pos(lcp).is_err()) {
            reset(eng, draft, fed);
            lcp = 0;
        }
    } else if !fed.is_empty() {
        reset(eng, draft, fed);
    }
    // this conversation's KV cache from its ledger, when it holds more of the prompt than the engine does now
    sp.ledger_note = None;
    if let Some(dir) = sp.ledger.clone().filter(|d| d.join("ledger.json").exists() && lcp + 64 < ids.len()) {
        let t0 = Instant::now();
        match eng.load_ledger(&dir, ids, lcp) {
            Ok(r) if r > lcp => {
                let dr = match draft.as_mut() {
                    Some(d) => {
                        d.reset();
                        let bs = d.batch().max(1);
                        ids[..r].chunks(bs).try_for_each(|ch| d.forward(ch, 0, false))
                    }
                    None => Ok(()),
                };
                match dr {
                    Ok(()) => {
                        *fed = ids[..r].to_vec();
                        lcp = r;
                        let restored = t0.elapsed().as_secs_f64();
                        // the prompt did not pass through the expert caches: fill them as this conversation left them
                        let warm = match eng.ledger_warm(&dir) {
                            Some(Ok(w)) => format!("; {w}"),
                            Some(Err(e)) => format!("; experts not warmed ({e:#})"),
                            None => String::new(),
                        };
                        sp.ledger_note = Some(format!("ledger: {r} tokens restored in {restored:.1} s{}{warm}", if draft.is_some() { " (the draft read them)" } else { "" }));
                    }
                    Err(e) => {
                        reset(eng, draft, fed);
                        lcp = 0;
                        sp.ledger_note = Some(format!("ledger not used (draft: {e:#})"));
                    }
                }
            }
            Ok(_) => {}
            Err(e) => {
                reset(eng, draft, fed);
                lcp = 0;
                sp.ledger_note = Some(format!("ledger not used ({e:#})"));
            }
        }
    }
    // a long stretch to read: the GPU layer-major rebuild reads the whole prompt from position 0 in one pass per layer
    // (gpt-oss with cube-gpu); it fails cleanly (VRAM, shapes) and the engine then reads the prompt itself
    if sp.fast_reload && draft.is_none() && ids.len() > lcp + FAST_RELOAD_MIN && eng.meta().arch == cube_vault::meta::Arch::Gptoss {
        let t0 = Instant::now();
        match eng.rebuild(&ids[..ids.len() - 1], false) {
            Some(Ok(hook)) => {
                let warm = hook.split_once('|').map(|(_, w)| format!("; {w}")).unwrap_or_default();
                let rebuilt_s = hook.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()).map_or(t0.elapsed().as_secs_f64(), |ms| ms / 1e3);
                *fed = ids[..ids.len() - 1].to_vec();
                lcp = fed.len();
                eng.ledger_mark(fed);
                sp.ledger_note = Some(format!("{}fast reload: {} tokens rebuilt on the GPU in {rebuilt_s:.1} s{warm}", sp.ledger_note.as_ref().map(|n| format!("{n}; ")).unwrap_or_default(), lcp));
            }
            Some(Err(e)) => {
                reset(eng, draft, fed);
                lcp = 0;
                sp.ledger_note = Some(format!("fast reload not used ({e:#})"));
            }
            None => {}
        }
    }
    // the shared prompt prefix (system + tools) from its saved KV cache instead of reading it through the model again
    sp.pcache_note = None;
    let pc = sp.pcache.clone().filter(|c| c.prefix.len() < ids.len() && ids.starts_with(&c.prefix));
    let mut loaded = false;
    if let Some(c) = pc.as_ref().filter(|c| lcp < c.prefix.len() && c.file.exists()) {
        let t0 = Instant::now();
        let before = lcp;
        match eng.load_kv(&c.file, &c.prefix) {
            Ok(()) => {
                // the draft: its own saved cache of the prefix, else it reads the prefix itself
                let dloaded = match (draft.as_mut(), c.draft_file.as_ref().filter(|f| f.exists())) {
                    (Some(d), Some(f)) => d.load_kv(f, &c.prefix).is_ok(),
                    _ => false,
                };
                if let (Some(d), false) = (draft.as_mut(), dloaded) {
                    let r = d.set_pos(before).and_then(|_| {
                        let bs = d.batch().max(1);
                        for ch in c.prefix[before..].chunks(bs) {
                            d.forward(ch, 0, false)?;
                        }
                        Ok(())
                    });
                    if let Err(e) = r {
                        reset(eng, draft, fed);
                        lcp = 0;
                        sp.pcache_note = Some(format!("prompt cache not used (draft: {e:#})"));
                    }
                }
                if sp.pcache_note.is_none() {
                    *fed = c.prefix.clone();
                    lcp = c.prefix.len();
                    loaded = true;
                    let _ = std::fs::File::options().append(true).open(&c.file).and_then(|f| f.set_modified(std::time::SystemTime::now()));
                    let dn = match (draft.is_some(), dloaded) {
                        (false, _) => "",
                        (true, true) => ", the draft's too",
                        (true, false) => ", the draft read it",
                    };
                    sp.pcache_note = Some(format!("prompt cache: {} tokens loaded in {:.1} s{dn}", lcp, t0.elapsed().as_secs_f64()));
                }
            }
            Err(e) => {
                reset(eng, draft, fed);
                lcp = 0;
                sp.pcache_note = Some(format!("prompt cache not used ({e:#})"));
            }
        }
    }
    let prefill_all = ids.len() - lcp;
    let _ = &prefill_all;
    // an engine with recurrent state (Qwen4) can save it only where a forward ends: run the shared prefix on its own
    // time of that separate prefix pass: it is part of reading the prompt (the stats used to leave it out)
    let mut split_ms = 0.0;
    if let Some(c) = pc.as_ref().filter(|c| eng.prefix_split() && !loaded && !c.file.exists() && lcp < c.prefix.len()) {
        let ts = Instant::now();
        let bs = eng.batch().max(1);
        for ch in ids[lcp..c.prefix.len()].chunks(bs) {
            if let Err(e) = eng.forward(ch, 0, false) {
                reset(eng, draft, fed);
                return Err(e);
            }
        }
        lcp = c.prefix.len();
        split_ms = ts.elapsed().as_secs_f64() * 1e3;
    }
    // sliding rings cannot roll back: mark a ledger restore point at the end of the prompt (retry / edit resume there)
    if sp.ledger.is_some() && draft.is_none() && eng.wants_ring_marks() && ids.len() - lcp > 1 {
        let ts = Instant::now();
        let bs = eng.batch().max(1);
        for ch in ids[lcp..ids.len() - 1].chunks(bs) {
            if let Err(e) = eng.forward(ch, 0, false) {
                reset(eng, draft, fed);
                return Err(e);
            }
        }
        eng.ledger_mark(&ids[..ids.len() - 1]);
        lcp = ids.len() - 1;
        split_ms += ts.elapsed().as_secs_f64() * 1e3;
    }
    let new = &ids[lcp..];
    stop.store(false, Ordering::SeqCst);
    let st2 = stop.clone();
    let mut cb = |o: &[u32]| -> bool {
        on_tok(o);
        st2.load(Ordering::SeqCst)
    };
    sp.last = None;
    let tree = (sp.tree_w > 1 || sp.tree_budget > 0) && eng.supports_tree();
    sp.last_tree = tree;
    let topts = cube_engine::spec::TreeOpts {
        w: sp.tree_w,
        depth: sp.k,
        budget: sp.tree_budget,
        temp,
        topp,
        topk,
        seed,
        verify: if sp.tree_rrs { cube_engine::spec::TreeVerify::Rrs } else { cube_engine::spec::TreeVerify::Match },
    };
    let r = match draft.as_mut() {
        Some(d) if tree => cube_engine::spec::generate_tree(eng.as_mut(), d.as_mut(), &topts, new, max_new, eos, &mut cb).map(|(o, e, st, ss)| {
            sp.last = Some(ss);
            (o, e, st)
        }),
        Some(d) => cube_engine::spec::generate(eng.as_mut(), d.as_mut(), sp.k, new, max_new, temp, topp, topk, seed, eos, &mut cb).map(|(o, e, st, ss)| {
            sp.last = Some(ss);
            (o, e, st)
        }),
        None => cube_engine::backend::generate(eng.as_mut(), new, max_new, temp, topp, topk, seed, eos, &mut cb),
    };
    let (out, end, mut st) = match r {
        Ok(x) => x,
        Err(e) => {
            reset(eng, &mut sp.draft, fed);
            return Err(e);
        }
    };
    st.prefill_tokens = prefill_all;
    st.prefill_ms += split_ms;
    if let (Some(c), Some(d)) = (pc.as_ref(), draft.as_ref()) {
        if let Some(f) = c.draft_file.as_ref().filter(|f| !f.exists() && d.pos() >= c.prefix.len()) {
            if std::fs::create_dir_all(f.parent().unwrap()).is_ok() {
                let _ = d.save_kv(f, &c.prefix);
            }
        }
    }
    if let Some(c) = pc.as_ref().filter(|c| !loaded && !c.file.exists() && eng.pos() >= c.prefix.len()) {
        let t0 = Instant::now();
        let r = std::fs::create_dir_all(c.file.parent().unwrap()).map_err(anyhow::Error::from).and_then(|_| eng.save_kv(&c.file, &c.prefix));
        sp.pcache_note = Some(match r {
            Ok(()) => {
                prune_kv_cache(c.file.parent().unwrap(), c.cap_mb, &c.file);
                format!("prompt cache: {} tokens saved in {:.1} s", c.prefix.len(), t0.elapsed().as_secs_f64())
            }
            Err(e) => format!("prompt cache not saved ({e:#})"),
        });
    }
    // what the engine actually forwarded: everything except a final token that ended the turn (eos / ctx)
    *fed = ids.to_vec();
    if matches!(end, End::Max | End::Stop) {
        fed.extend_from_slice(&out);
    } else {
        fed.extend_from_slice(&out[..out.len().saturating_sub(1)]);
    }
    Ok((out, end, st))
}

/// The engine for this configuration: `mode` auto | cpu | gpu | split (`gpu_layers` layers on the GPU, the rest on the CPU).
/// auto: the whole model on the GPU when it is dense and fits in free VRAM (with 400 MB to spare), else the CPU engine.
/// Config `keel`: the KEEL KV-codec spec (`LK,LV[,S,W][,post]`, keel.rs), None when off / blank / none. A spec that
/// does not parse is an error, not a silent "off".
pub fn keel_spec(cfg: &Config) -> Result<Option<String>> {
    let s = cfg.str("keel");
    let s = s.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    // 'auto' is resolved in Session::open (keel_auto); anywhere else it means "not decided yet" = off
    if s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    cube_engine::keel::KeelCfg::parse(s).map_err(|e| anyhow::anyhow!("Config keel: {e} (off, or LK,LV[,S,W][,post], e.g. 16,4 or 8,3,post)"))?;
    Ok(Some(s.to_string()))
}

/// Config greedy: Some(on/off), None = auto. Old configs hold true / false.
pub fn greedy_setting(cfg: &Config) -> Option<bool> {
    match cfg.get("greedy") {
        J::Bool(b) => Some(*b),
        J::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => None,
            "on" | "true" | "1" | "yes" => Some(true),
            _ => Some(false),
        },
        J::Null => Some(false),
        v => Some(v.as_f64().unwrap_or(0.0) != 0.0),
    }
}

/// Config keel 'auto': (spec, why). Off. Measured on gpt-oss-20b (RTX 3060 Laptop, 16K context, 3,397-token prompt):
/// fp16 decode attention on the GPU (Config kv_dev) decoded at 5.81 tok/s against 5.62 / 4.91 with KEEL 8,3,post, kept
/// the CPU's answer word for word while KEEL changed it, and the KV device takes the same VRAM either way (it holds
/// fp16 rows and code buffers). KEEL stays available as an explicit spec.
pub fn keel_auto(_arch: cube_vault::meta::Arch, _ctx: usize, _gpu: bool) -> (Option<String>, String) {
    (None, "fp16 attention on the GPU is as fast and keeps the answer exact".into())
}

/// Config kv_dev 'auto' attaches the KV device (fp16 decode attention on the GPU) when it takes at most this share of
/// the GPU's memory: the experts get the rest. gpt-oss-20b, 6 GB: up to about 64K tokens of context.
pub const KV_DEV_AUTO_SHARE: f64 = 1.0 / 3.0;

/// Config `kv_dev`: decode attention on the GPU (the KV device of `serve --kv-dev`).
#[derive(Debug, PartialEq, Clone, Copy)]
enum KvDev {
    Off,
    On,
    /// with a CUDA device: always with KEEL, else when the device fits in KV_DEV_AUTO_SHARE of the VRAM
    Auto,
}
fn want_kv_dev(cfg: &Config, gpu: bool) -> Result<KvDev> {
    keel_spec(cfg)?;
    match cfg.str("kv_dev").trim() {
        "on" => {
            anyhow::ensure!(gpu, "kv_dev on: no CUDA device found");
            Ok(KvDev::On)
        }
        "off" => Ok(KvDev::Off),
        "" | "auto" => Ok(if gpu { KvDev::Auto } else { KvDev::Off }),
        x => anyhow::bail!("Config kv_dev: auto, on or off, not '{x}'"),
    }
}

/// VRAM the KV device takes (GpuKv::open): fp16 K/V rows, code buffers and scales per full-attention layer, RoPE tables.
pub fn kv_dev_bytes(layers: usize, ctx: usize, nkv: usize, hd: usize, nh: usize) -> usize {
    let kvd = nkv * hd;
    let per = 2 * ctx * kvd * 2 + 2 * ctx * nkv * hd / 2 + 2 * ctx * nkv * 2 + 2 * kvd * 4 + nh * 4;
    per * layers + 2 * ctx * (hd / 2) * 4
}

/// kv_dev auto without KEEL: Ok when the device fits (KV_DEV_AUTO_SHARE of `total` VRAM bytes), else why not.
fn kv_dev_auto_fits(need: usize, total: usize, hd: usize) -> std::result::Result<(), String> {
    if hd != 64 {
        return Err(format!("head dim {hd}: the KV device kernels need 64"));
    }
    if need as f64 > total as f64 * KV_DEV_AUTO_SHARE {
        return Err(format!("the KV device would take {:.0} MB of {:.0} MB VRAM, more than a third", need as f64 / 1e6, total as f64 / 1e6));
    }
    Ok(())
}

/// Attach the KV device to a CPU-attention engine when Config kv_dev asks for it: a note for the "how" line.
fn attach_kv_dev_cfg(e: &mut Engine, cfg: &Config, gpu: bool) -> Result<Option<String>> {
    let want = want_kv_dev(cfg, gpu)?;
    if want == KvDev::Off {
        return Ok(None);
    }
    if want == KvDev::Auto && keel_spec(cfg)?.is_none() {
        let m = e.meta().clone();
        let need = kv_dev_bytes(e.full_layers().len(), e.opt.ctx, m.kv_heads, m.head_dim, m.heads);
        let total = cube_gpu::vram().map_or(0, |v| v.1);
        if let Err(why) = kv_dev_auto_fits(need, total, m.head_dim) {
            return Ok(Some(format!("decode attention on the CPU (kv_dev auto: {why})")));
        }
    }
    Ok(Some(match cube_gpu::attach_kv_dev(e) {
        Ok(d) => format!("KV device: {d}"),
        Err(err) => {
            anyhow::ensure!(want != KvDev::On, "kv_dev on: {err:#}");
            format!("no KV device ({err:#})")
        }
    }))
}

pub fn open_backend(vault: Vault, o: Options, cfg: &Config, how_cpu: String) -> Result<(Box<dyn Backend>, String)> {
    let mode = match cfg.str("mode").as_str() {
        "" => "auto".to_string(),
        m => m.to_string(),
    };
    let dense = vault.meta().arch == cube_vault::meta::Arch::Dense;
    // rank-1 weight patches (Config 'Weight patch file'): every engine that runs layers gets them
    let pt = match cfg.str("patch").trim() {
        "" => None,
        f => Some(std::sync::Arc::new(cube_engine::patch::Patches::load(std::path::Path::new(f), vault.meta())?)),
    };
    let how_cpu = match &pt {
        Some(p) => format!("{how_cpu}; {} rank-1 weight patch(es) from {}", p.list.len(), p.source),
        None => how_cpu.to_string(),
    };
    let how_cpu = how_cpu.as_str();
    if vault.meta().arch == cube_vault::meta::Arch::Graph {
        anyhow::ensure!(pt.is_none(), "weight patches are not supported for architecture-file models yet");
        let name = vault.meta().graph.as_ref().map_or(String::new(), |g| g.name.clone());
        let e = cube_engine::GraphEngine::open(vault, o)?;
        return Ok((Box::new(e), format!("{how_cpu}; graph engine (architecture file {name})")));
    }
    if vault.meta().arch == cube_vault::meta::Arch::Qwen4Moe {
        anyhow::ensure!(pt.is_none(), "weight patches are not supported for Qwen4-MoE yet");
        anyhow::ensure!(mode != "gpu" && mode != "split", "Qwen4-MoE runs on the CPU engine for now (mode auto or cpu)");
        let mut e = cube_engine::Qwen4Engine::open(vault, o)?;
        // VRAM: the output layer, then experts evicted from the RAM cache (computed there, not re-read from disk)
        if mode != "cpu" && cube_gpu::gpu().is_some() {
            match cube_gpu::attach_qwen4_tiers(&mut e, !cfg.bool("cpu_head"), 600_000_000, None) {
                Ok(what) => {
                    let how = if e.head.is_some() { how_cpu.replace("attention + output pinned", "attention pinned, output layer on the GPU") } else { how_cpu.to_string() };
                    return Ok((Box::new(e), format!("{how}; Qwen4-MoE engine, {what}")));
                }
                Err(err) => return Ok((Box::new(e), format!("{how_cpu}; Qwen4-MoE CPU engine (no VRAM tiers: {err:#})"))),
            }
        }
        return Ok((Box::new(e), format!("{how_cpu}; Qwen4-MoE CPU engine")));
    }
    let gpu = if mode == "cpu" { None } else { cube_gpu::gpu() };
    let free = cube_gpu::vram().map_or(0u64, |v| v.0 as u64);
    // size-level vaults have no GPU kernels yet (P4): they run on the CPU
    if let Some(g) = gpu.as_ref().filter(|_| dense && vault.meta().level.is_none()) {
        let need = cube_gpu::vram_needed(&vault, o.ctx, None);
        if mode == "gpu" || (mode == "auto" && need + 400_000_000 < free) {
            let mut d = cube_gpu::GpuDense::open(&vault, o.ctx, None)?;
            if let Some(p) = &pt {
                d.attach_patches(p)?;
            }
            let how = format!("GPU-resident on {} ({:.0} MB of compressed weights + KV in VRAM)", g.name, d.vram_bytes() as f64 / 1e6);
            return Ok((Box::new(d), how));
        }
        let want = cfg.i64("gpu_layers").max(0) as usize;
        if mode == "split" || want > 0 {
            let m = vault.meta();
            let mut n = 0;
            while n < m.layers && cube_gpu::vram_needed(&vault, o.ctx, Some(n + 1)) + 400_000_000 < free {
                n += 1;
            }
            if want > 0 {
                n = n.min(want);
            }
            if n > 0 {
                let mut d = cube_gpu::GpuDense::open(&vault, o.ctx, Some(n))?;
                let mut e = Engine::open(vault, o)?;
                if let Some(p) = &pt {
                    d.attach_patches(p)?;
                    e.attach_patches(p.clone());
                }
                let nl = e.m.layers;
                e.attach_prefix(Box::new(d));
                return Ok((Box::new(e), format!("GPU+CPU split ({n} of {nl} layers on {}, the rest on the CPU)", g.name)));
            }
        }
    }
    anyhow::ensure!(mode != "gpu" || gpu.is_some(), "mode 'gpu': no CUDA device found");
    let gptoss = vault.meta().arch == cube_vault::meta::Arch::Gptoss;
    let moe = vault.meta().moe.is_some();
    if gpu.is_some() && moe {
        // the output layer, then experts evicted from the RAM cache, in VRAM: computed there instead of on the CPU / re-read from disk
        let mut e = Engine::open(vault, o)?;
        if let Some(p) = &pt {
            e.attach_patches(p.clone());
        }
        // the KV device first: the expert tiers take the VRAM that is left
        let kvd = attach_kv_dev_cfg(&mut e, cfg, true)?.map(|x| format!("; {x}")).unwrap_or_default();
        match cube_gpu::attach_moe_tiers(&mut e, !cfg.bool("cpu_head"), 600_000_000, None) {
            Ok(what) => {
                let how = if e.head.is_some() { how_cpu.replace("attention + output pinned", "attention pinned, output layer on the GPU") } else { how_cpu.to_string() };
                return Ok((Box::new(e), format!("{how}; RAM + VRAM expert tiers ({what}){kvd}")));
            }
            Err(err) => {
                anyhow::ensure!(mode != "gpu", "mode 'gpu': {err:#}");
                return Ok((Box::new(e), format!("{how_cpu} (VRAM expert tier unavailable: {err:#}){kvd}")));
            }
        }
    }
    anyhow::ensure!(mode != "gpu" || dense || moe, "mode 'gpu': no CUDA device found");
    let _ = gptoss;
    // a dense model that streams: its matrix products on the GPU as the layers pass through VRAM (Config gpu_offload:
    // auto | on | off). Measured, lossless 14B + 1.7B draft, 24-node trees: 5.83 s per pass vs 7.37 s on the CPU
    // (1.01 tok/s, output identical on this path); 256-token prompt at 128 per pass 23.5 s vs 49.4 s.
    let off_cfg = match cfg.str("gpu_offload").trim() {
        "" => "auto".to_string(),
        x => x.to_string(),
    };
    let total: u64 = (0..vault.n_streams()).map(|i| vault.stream(i).padded).sum();
    let streams = o.resident_mb * 1e6 < total as f64;
    let mut offload = None;
    if dense && vault.meta().level.is_none() && off_cfg != "off" && (off_cfg == "on" || streams) {
        if let Some(g) = gpu.as_ref() {
            let need = cube_gpu::GpuOffload::vram_needed(&vault) + 300_000_000;
            if off_cfg == "on" || need < free {
                match cube_gpu::GpuOffload::open(&vault) {
                    Ok(x) => offload = Some((x, g.name.clone())),
                    Err(err) => anyhow::ensure!(off_cfg != "on", "gpu_offload on: {err:#}"),
                }
            }
        } else {
            anyhow::ensure!(off_cfg != "on", "gpu_offload on: no CUDA device found");
        }
    }
    let mut o = o;
    if offload.is_some() && cfg.i64("prefill_batch") <= 0 {
        // measured, 14B, 512-token prompt, products decoded once per pass: 128 per pass 13.3 tok/s, 256 16.6, 512 18.7
        o.batch = 512;
    }
    let (ctx, batch) = (o.ctx, o.batch);
    let mut e = Engine::open(vault, o)?;
    if let Some(p) = &pt {
        e.attach_patches(p.clone());
    }
    let kvd = attach_kv_dev_cfg(&mut e, cfg, gpu.is_some())?.map(|x| format!("; {x}")).unwrap_or_default();
    let how_cpu = format!("{how_cpu}{kvd}");
    let how_cpu = how_cpu.as_str();
    if let Some((mut x, name)) = offload {
        // Config gpu_hold: auto (default) fills the VRAM left after the draft and this offload with layers, keeping
        // 400 MB + the attention buffers spare; a number caps the layers; off holds none. Held layers are never read
        // from disk and their RAM pins go to other layers. Same kernels on the same bytes: output unchanged.
        let hold_cfg = match cfg.str("gpu_hold").trim() {
            "" => "auto".to_string(),
            h => h.to_string(),
        };
        let mut held = String::new();
        if hold_cfg != "off" {
            let free = cube_gpu::vram().map_or(0u64, |v| v.0 as u64);
            let spare = 400_000_000 + cube_gpu::GpuOffload::attention_reserve(&e.vault, ctx, batch);
            let mut plan = cube_gpu::GpuOffload::hold_plan(&e.vault, free.saturating_sub(spare));
            if let Ok(n) = hold_cfg.parse::<usize>() {
                plan.truncate(n);
            }
            if !plan.is_empty() {
                held = match x.hold(&e.vault, &plan) {
                    Ok(b) => format!("; {} of {} layers resident in VRAM ({:.2} GB)", cube_engine::backend::LayerOffload::held(&x).len(), e.m.layers, b as f64 / 1e9),
                    Err(err) => format!("; no layers resident in VRAM ({err:#})"),
                };
            }
        }
        e.attach_offload(Box::new(x))?;
        let pinned = e.pinned_bytes() as f64 / 1e6;
        return Ok((Box::new(e), format!("{how_cpu}; matrix products on {name} as the layers stream through VRAM{held}; {pinned:.0} MB pinned in RAM")));
    }
    Ok((Box::new(e), how_cpu.to_string()))
}

/// The speculative draft (Config 'draft'): `none` / `off`; a vault name or path; `auto` (default): when the target is
/// dense and streams weights from the SSD, a dense vault with the same vocabulary and end tokens, at most 1/4 of the
/// target's size, that fits in free VRAM (the largest such: on the 14B, Qwen3-1.7B kept more tokens per pass than
/// Qwen3-0.6B, chain and trees). On the GPU when it fits (with 600 MB to spare), else (named
/// drafts only) on the CPU, all of it pinned.
pub fn open_draft(p: &Paths, cfg: &Config, target_path: &std::path::Path, target: &Vault, o: &Options, streams: bool) -> Result<Option<(Box<dyn Backend>, String, PathBuf)>> {
    use cube_vault::meta::Arch;
    let choice = match cfg.str("draft").trim() {
        "" => "auto".to_string(),
        x => x.to_string(),
    };
    if matches!(choice.as_str(), "none" | "off") {
        return Ok(None);
    }
    let tm = target.meta();
    let eos_set = |m: &cube_vault::meta::ModelMeta| {
        let mut e: Vec<i64> = m.eos.iter().copied().filter(|&x| x >= 0).collect();
        e.sort();
        e.dedup();
        e
    };
    let fits = |v: &Vault| -> bool {
        v.meta().arch == Arch::Dense && v.meta().vocab == tm.vocab && eos_set(v.meta()) == eos_set(tm)
    };
    let auto = choice == "auto";
    let gpu = if cfg.str("mode") == "cpu" && auto { None } else { cube_gpu::gpu() };
    let free = cube_gpu::vram().map_or(0u64, |v| v.0 as u64);
    let on_gpu = |v: &Vault| gpu.is_some() && v.meta().level.is_none() && cube_gpu::vram_needed(v, o.ctx, None) + 600_000_000 < free;
    let dv = if auto {
        if !streams || tm.arch != Arch::Dense || gpu.is_none() {
            return Ok(None);
        }
        // a target that runs GPU-resident gets the VRAM, not a draft
        let mode = cfg.str("mode");
        if mode == "gpu" || (matches!(mode.as_str(), "" | "auto") && cube_gpu::vram_needed(target, o.ctx, None) + 400_000_000 < free) {
            return Ok(None);
        }
        match draft_candidates(p, cfg, target_path, target, o.ctx).into_iter().next() {
            Some(d) => Vault::open(&d)?,
            None => return Ok(None),
        }
    } else {
        let d = crate::paths::resolve_vault(p, cfg, &choice)?;
        let v = Vault::open(&d).with_context(|| format!("draft {}", d.display()))?;
        anyhow::ensure!(fits(&v), "draft {} does not match the target (needs a dense model with the same vocabulary and end tokens)", d.display());
        v
    };
    let name = dv.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dir = dv.dir.clone();
    if let Some(g) = gpu.as_ref().filter(|_| on_gpu(&dv)) {
        let d = cube_gpu::GpuDense::open(&dv, o.ctx, None)?;
        let mb = d.vram_bytes() as f64 / 1e6;
        return Ok(Some((Box::new(d), format!("draft {name} on {} ({mb:.0} MB VRAM)", g.name), dir)));
    }
    let e = Engine::open(dv, Options { ctx: o.ctx, resident_mb: 1e9, threads: o.threads, ..Default::default() })?;
    Ok(Some((Box::new(e), format!("draft {name} on the CPU"), dir)))
}

/// Drafts `auto` may pick for `target`, largest first: dense, same vocabulary and end tokens, at most 1/4 of the
/// target's size, and on the GPU with 600 MB to spare in the VRAM free now.
pub fn draft_candidates(p: &Paths, cfg: &Config, target_path: &std::path::Path, target: &Vault, ctx: usize) -> Vec<PathBuf> {
    use cube_vault::meta::Arch;
    let tm = target.meta();
    let size = |v: &Vault| (0..v.n_streams()).map(|i| v.stream(i).padded).sum::<u64>();
    let eos_set = |m: &cube_vault::meta::ModelMeta| {
        let mut e: Vec<i64> = m.eos.iter().copied().filter(|&x| x >= 0).collect();
        e.sort();
        e.dedup();
        e
    };
    if cube_gpu::gpu().is_none() {
        return Vec::new();
    }
    let free = cube_gpu::vram().map_or(0u64, |v| v.0 as u64);
    let tsize = size(target);
    let tp = crate::paths::canon(target_path);
    let mut c: Vec<(u64, PathBuf)> = Vec::new();
    for (_, d) in crate::paths::find_vaults(p, cfg) {
        if crate::paths::canon(&d) == tp {
            continue;
        }
        if let Ok(v) = Vault::open(&d) {
            let m = v.meta();
            let s = size(&v);
            let fits = m.arch == Arch::Dense && m.vocab == tm.vocab && eos_set(m) == eos_set(tm);
            if fits && s * 4 <= tsize && m.level.is_none() && cube_gpu::vram_needed(&v, ctx, None) + 600_000_000 < free {
                c.push((s, d));
            }
        }
    }
    c.sort_by_key(|x| std::cmp::Reverse(x.0));
    c.into_iter().map(|x| x.1).collect()
}

/// RAM (MB) for pinned weights + the expert cache when the config leaves it automatic: free RAM minus a 1.5 GB reserve
/// and the KV cache, x 0.8.
pub fn auto_resident_mb(m: &cube_vault::meta::ModelMeta, ctx: usize, kv16: bool, free_mb: f64) -> f64 {
    (free_mb - 1500.0 - crate::hw::kv_bytes(m, ctx, kv16) / 1e6).max(0.0) * 0.8
}

/// 12345 -> "12,345" (Python's `{:,}`)
pub fn fmt_int(n: i64) -> String {
    let s = n.abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

#[cfg(test)]
mod think_shape_tests {
    use super::*;

    #[test]
    fn hermes_style_split_gets_a_think_block() {
        let tpl = "{%- set content = '<think> </think>' + content.split('</think>', 1)[1] -%}";
        let msgs = vec![json!({"role": "user", "content": "q"}), json!({"role": "assistant", "content": "a", "thinking": "t"}), json!({"role": "assistant", "content": "<think>x</think>b"})];
        let out = think_shape(tpl, true, &msgs);
        assert_eq!(out[0], msgs[0]);
        assert_eq!(out[1]["content"], "<think>\nt\n</think>\n\na");
        assert_eq!(out[2], msgs[2]);
        assert_eq!(think_shape(tpl, false, &msgs), msgs);
        assert_eq!(think_shape("{{ content }}", true, &msgs), msgs);
    }
}

#[cfg(test)]
mod keel_config_tests {
    use super::*;

    fn cfg(keel: &str, kv_dev: &str) -> Config {
        let mut c = Config(crate::paths::defaults());
        c.set("keel", json!(keel));
        c.set("kv_dev", json!(kv_dev));
        c
    }

    #[test]
    fn auto_modes() {
        use cube_vault::meta::Arch;
        // KEEL auto: off everywhere (fp16 attention on the GPU instead)
        assert_eq!(keel_auto(Arch::Gptoss, 50000, true).0, None);
        assert_eq!(keel_auto(Arch::Dense, 16384, true).0, None);
        assert_eq!(keel_spec(&cfg("auto", "auto")).unwrap(), None);
        // greedy: old booleans, on / off / auto strings
        let g = |v: J| {
            let mut c = Config(crate::paths::defaults());
            c.set("greedy", v);
            greedy_setting(&c)
        };
        assert_eq!(g(json!(true)), Some(true));
        assert_eq!(g(json!(false)), Some(false));
        assert_eq!(g(json!("auto")), None);
        assert_eq!(g(json!("on")), Some(true));
        assert_eq!(g(json!("off")), Some(false));
        assert_eq!(g(J::Null), Some(false));
    }

    #[test]
    fn keel_setting_parses_or_fails_loudly() {
        for off in ["off", "", "none", "OFF"] {
            assert_eq!(keel_spec(&cfg(off, "auto")).unwrap(), None);
        }
        assert_eq!(keel_spec(&cfg("16,4", "auto")).unwrap().as_deref(), Some("16,4"));
        assert_eq!(keel_spec(&cfg(" 8,3,post ", "auto")).unwrap().as_deref(), Some("8,3,post"));
        assert!(keel_spec(&cfg("5,3", "auto")).is_err());
        assert!(keel_spec(&cfg("16", "auto")).is_err());
        // defaults: KEEL off, KV device auto
        assert_eq!(keel_spec(&Config(crate::paths::defaults())).unwrap(), None);
        assert_eq!(Config(crate::paths::defaults()).str("kv_dev"), "auto");
    }

    #[test]
    fn route_scores_follow_the_end_of_the_prompt() {
        // 1000 tokens, top-2 of 4 experts: expert 0 on every token of the first 900, expert 1 on the last 100, expert 2
        // on every token, expert 3 never
        let t = 1000;
        let mut ids = Vec::new();
        for i in 0..t {
            ids.push(if i < 900 { 0 } else { 1 });
            ids.push(2);
        }
        let s = route_scores(&ids, t, 4);
        assert!(s[2] > s[1] && s[1] > s[0] && s[0] > s[3], "{s:?}");
        assert_eq!(s[3], 0.0);
        // a token's weight halves every 32 tokens: always-used reaches about 64 (32 per halving step, doubled)
        assert!((s[2] - 64.0).abs() < 1.5, "{}", s[2]);
        // used long ago still ranks above never used, even past 1000 halvings
        let long: Vec<i32> = (0..40000).flat_map(|i| [if i < 100 { 0 } else { 1 }, 2]).collect();
        let s = route_scores(&long, 40000, 4);
        assert!(s[0] > 0.0 && s[3] == 0.0);
    }

    #[test]
    fn kv_dev_follows_keel_and_the_gpu() {
        assert_eq!(want_kv_dev(&cfg("off", "auto"), true).unwrap(), KvDev::Auto);
        assert_eq!(want_kv_dev(&cfg("16,4", "auto"), true).unwrap(), KvDev::Auto);
        assert_eq!(want_kv_dev(&cfg("16,4", "auto"), false).unwrap(), KvDev::Off);
        assert_eq!(want_kv_dev(&cfg("off", "auto"), false).unwrap(), KvDev::Off);
        assert_eq!(want_kv_dev(&cfg("16,4", "off"), true).unwrap(), KvDev::Off);
        assert_eq!(want_kv_dev(&cfg("off", "on"), true).unwrap(), KvDev::On);
        assert!(want_kv_dev(&cfg("off", "on"), false).is_err());
        assert!(want_kv_dev(&cfg("off", "sometimes"), true).is_err());
        assert!(want_kv_dev(&cfg("5,3", "auto"), true).is_err());
        // the device's size as GpuKv::open allocates it: gpt-oss-20b at 16384 tokens = the 514 MB the run reported
        let b = kv_dev_bytes(12, 16384, 8, 64, 64);
        assert!((b as f64 / 1e6 - 514.0).abs() < 2.0, "{b}");
        // auto without KEEL: fits up to a third of the VRAM, head dim 64 only
        let six = 6_441_926_656usize;
        assert!(kv_dev_auto_fits(kv_dev_bytes(12, 32768, 8, 64, 64), six, 64).is_ok());
        assert!(kv_dev_auto_fits(kv_dev_bytes(12, 65536, 8, 64, 64), six, 64).is_ok());
        assert!(kv_dev_auto_fits(kv_dev_bytes(12, 131072, 8, 64, 64), six, 64).is_err());
        assert!(kv_dev_auto_fits(1, six, 128).is_err());
    }
}
