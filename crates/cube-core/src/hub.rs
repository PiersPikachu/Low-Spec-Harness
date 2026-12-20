//! Hugging Face models this harness can run on THIS machine: search, assess (architecture -> weights format -> compressed
//! size -> disk -> memory tier -> speed -> verdict), install (download -> pack losslessly -> check every stream -> tune),
//! and tune (short benchmark of the candidate engine settings, the fastest sane one saved to <vault>/tuned.json).

use crate::paths::{default_model_dir, Config, Paths};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value as J};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DENSE: [&str; 4] = ["llama", "qwen2", "qwen3", "mistral"];
pub const MOE: [&str; 4] = ["qwen3_moe", "gpt_oss", "qwen4_moe", "qwen4_moe_text"];
const K_MOE_MXF: f64 = 0.065; // s per billion active parameters, MXFP4 experts
const K_MOE_BF16: f64 = 0.136; // s per billion active parameters, huffman bf16 experts (CPU)
const GPU_GBPS: f64 = 45e9;

/// An NVFP4 / FP8 release the packer keeps as released: ModelOpt (`quant_algo` NVFP4, W4A16_NVFP4, FP8 or
/// MIXED_PRECISION) or compressed-tensors (`nvfp4-pack-quantized`, `float-quantized`, `mixed-precision`). Some(description).
/// Block-wise FP8 (`weight_block_size`) is not one: the packer refuses it.
fn lowbit_release(q: &serde_json::Value) -> Option<String> {
    let qm = q["quant_method"].as_str().unwrap_or("").to_lowercase();
    if q["weight_block_size"].is_array() {
        return None;
    }
    match qm.as_str() {
        "modelopt" => {
            let algo = q["quant_algo"].as_str().or_else(|| q["quantization"]["quant_algo"].as_str()).unwrap_or("").to_uppercase();
            ["NVFP4", "W4A16_NVFP4", "FP8", "MIXED_PRECISION"].contains(&algo.as_str()).then(|| format!("ModelOpt {algo}"))
        }
        "compressed-tensors" => {
            let f = q["format"].as_str().unwrap_or("").to_lowercase();
            ["nvfp4-pack-quantized", "float-quantized", "mixed-precision"].contains(&f.as_str()).then(|| format!("compressed-tensors {f}"))
        }
        _ => None,
    }
}

fn bytes_of(dt: &str) -> f64 {
    match dt {
        "BF16" | "F16" => 2.0,
        "F32" | "I32" => 4.0,
        "U8" | "I8" | "F8_E4M3" => 1.0,
        "I64" => 8.0,
        _ => 2.0,
    }
}

pub fn token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN") {
        if !t.trim().is_empty() {
            return Some(t.trim().to_string());
        }
    }
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).ok()?;
    let p = PathBuf::from(home).join(".cache").join("huggingface").join("token");
    std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(120)).try_proxy_from_env(true).build()
}

fn get(url: &str) -> Result<ureq::Response> {
    let mut r = agent().get(url).set("User-Agent", "cube-harness-rs/0.1");
    if let Some(t) = token() {
        r = r.set("Authorization", &format!("Bearer {t}"));
    }
    r.call().map_err(|e| match e {
        ureq::Error::Status(c, resp) => anyhow!("HTTP {c} for {url}: {}", resp.into_string().unwrap_or_default().chars().take(200).collect::<String>()),
        e => anyhow!("{url}: {e}"),
    })
}

fn get_json(url: &str) -> Result<J> {
    Ok(get(url)?.into_json()?)
}

#[derive(Clone, Debug, Default)]
pub struct Found {
    pub repo: String,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub params: Option<f64>,
}

/// Text-generation models, most downloaded first.
pub fn search(query: &str, limit: usize) -> Result<Vec<Found>> {
    let q: String = query.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c.to_string() } else { format!("%{:02X}", c as u32 & 0xFF) }).collect();
    let url = format!(
        "https://huggingface.co/api/models?search={q}&pipeline_tag=text-generation&sort=downloads&direction=-1&limit={limit}&expand[]=downloads&expand[]=likes&expand[]=gated&expand[]=safetensors"
    );
    let v = get_json(&url)?;
    Ok(v.as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|m| Found {
            repo: m["id"].as_str().unwrap_or("").to_string(),
            downloads: m["downloads"].as_u64().unwrap_or(0),
            likes: m["likes"].as_u64().unwrap_or(0),
            gated: m["gated"].as_bool().unwrap_or(false) || m["gated"].is_string(),
            params: m["safetensors"]["total"].as_f64(),
        })
        .collect())
}

#[derive(Clone, Debug)]
pub struct Hw {
    pub ram_w: f64,
    pub vram: f64,
    pub vault_dir: PathBuf,
    pub dl_dir: PathBuf,
    pub vault_free: f64,
    pub dl_free: f64,
    pub disk_bps: f64,
    pub cpu_bps: f64,
}

pub fn hardware(p: &Paths, c: &Config) -> Hw {
    let (tot, _) = crate::hw::ram_mb();
    let gpu = crate::hw::gpu();
    let vd = default_model_dir(p, c);
    let dd = match c.str("hub_download_dir") {
        s if !s.is_empty() && s != "null" => PathBuf::from(s),
        _ => {
            if cfg!(windows) && Path::new("D:/models").is_dir() {
                PathBuf::from("D:\\models")
            } else {
                p.data.join("downloads")
            }
        }
    };
    let _ = std::fs::create_dir_all(&vd);
    let _ = std::fs::create_dir_all(&dd);
    let prof: J = std::fs::read(p.data.join("hw_profile.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(J::Null);
    Hw {
        ram_w: ((tot - 6500.0) * 1048576.0).max(2e9),
        vram: gpu.map_or(0.0, |g| ((g.vram_free_mb - 900.0) * 1048576.0).max(0.0)),
        vault_free: crate::storage::free_bytes(&vd) as f64,
        dl_free: crate::storage::free_bytes(&dd) as f64,
        vault_dir: vd,
        dl_dir: dd,
        disk_bps: 2.5e9,
        cpu_bps: prof["cpu_decode_GBps"].as_f64().unwrap_or(14.5) * 1e9,
    }
}

#[derive(Clone, Debug, Default)]
pub struct Assessment {
    pub repo: String,
    pub ok: bool,
    /// "dense" | "moe" | "gptoss"; None = cannot be installed
    pub kind: Option<String>,
    pub est_tok_s: Option<f64>,
    pub vault_gb: Option<f64>,
    pub download_gb: Option<f64>,
    pub verdict: String,
    /// (question, answer, "ok" | "warn" | "bad")
    pub tree: Vec<(String, String, String)>,
}

pub fn assess(repo: &str, hw: &Hw) -> Assessment {
    let mut r = Assessment { repo: repo.into(), ..Default::default() };
    let step = |r: &mut Assessment, q: &str, a: String, s: &str| r.tree.push((q.into(), a, s.into()));
    let info = match get_json(&format!("https://huggingface.co/api/models/{repo}?expand[]=safetensors&expand[]=gated&expand[]=config")) {
        Ok(v) => v,
        Err(e) => {
            step(&mut r, "Repository", format!("cannot read it: {e}"), "bad");
            r.verdict = "unavailable".into();
            return r;
        }
    };
    let gated = info["gated"].as_bool().unwrap_or(false) || info["gated"].is_string();
    if gated {
        step(&mut r, "Access", "gated: accept the licence on huggingface.co and put your token in HF_TOKEN (or ~/.cache/huggingface/token) before installing".into(), "warn");
    }
    let st = &info["safetensors"];
    if st.is_null() {
        step(&mut r, "Weights", "no safetensors weights (GGUF-only or PyTorch .bin) - this harness packs safetensors".into(), "bad");
        r.verdict = "not compatible".into();
        return r;
    }
    let c = match get_json(&format!("https://huggingface.co/{repo}/resolve/main/config.json")) {
        Ok(v) => v,
        Err(e) => {
            if gated {
                step(&mut r, "config.json", "hidden until you accept the licence and log in, so compatibility cannot be checked yet".into(), "warn");
                r.verdict = "needs Hugging Face login".into();
            } else {
                step(&mut r, "config.json", format!("missing or unreadable: {}", e.to_string().chars().take(160).collect::<String>()), "bad");
                r.verdict = "not compatible".into();
            }
            return r;
        }
    };
    if let Some(n) = draft_note(&c) {
        step(&mut r, "Architecture", n, "bad");
        r.verdict = "not compatible".into();
        return r;
    }
    let c = if c["text_config"].is_object() { c["text_config"].clone() } else { c };
    let mt = c["model_type"].as_str().unwrap_or("?").to_string();
    let q = if c["quantization_config"].is_object() { c["quantization_config"].clone() } else { info["config"]["quantization_config"].clone() };
    let kind = if MOE.contains(&mt.as_str()) {
        if mt == "gpt_oss" { "gptoss" } else { "moe" }
    } else if DENSE.contains(&mt.as_str()) && !(mt == "mistral" && !c["sliding_window"].is_null()) {
        "dense"
    } else if let Some(af) = crate::adapter::for_model_type(&Paths::discover(), &mt) {
        let gate = crate::adapter::gate_record(&Paths::discover(), &af, &mt);
        step(&mut r, "Architecture", format!("{mt}: no built-in engine; architecture file {} runs it on the CPU graph engine ({})", af.arch.name, gate.as_ref().map_or("parity gate not run yet: Models > Adapter".to_string(), |g| format!("parity gate {}", g["result"].as_str().unwrap_or("?")))), if gate.as_ref().is_some_and(|g| g["result"] == "PASS") { "ok" } else { "warn" });
        "graph"
    } else {
        let mut sup: Vec<&str> = DENSE.iter().chain(MOE.iter()).copied().collect();
        sup.sort();
        step(&mut r, "Architecture", format!("{mt}: not supported by this engine (supported: {}), and no architecture file lists it (docs/ADAPTER.md)", sup.join(", ")), "bad");
        r.verdict = "not compatible".into();
        return r;
    };
    // the graph engine's speed: a dense or MoE decoder on the CPU
    let graph_moe = kind == "graph" && (c["num_experts"].is_number() || c["num_local_experts"].is_number());
    if kind != "graph" {
        step(&mut r, "Architecture", format!("{mt} ({}) - supported", if kind != "dense" { "mixture of experts" } else { "dense decoder" }), "ok");
    }
    let params: Vec<(String, f64)> = st["parameters"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
    let total = st["total"].as_f64().unwrap_or_else(|| params.iter().map(|x| x.1).sum());
    let qm = q["quant_method"].as_str().unwrap_or("").to_lowercase();
    let lowbit = lowbit_release(&q);
    if !qm.is_empty() && !(qm == "mxfp4" && kind == "gptoss") && lowbit.is_none() {
        step(&mut r, "Weights format", format!("pre-quantized ({qm}): the packer needs bf16/fp16, NVFP4 / FP8 (ModelOpt, compressed-tensors) or gpt-oss MXFP4 weights - look for the original repo"), "bad");
        r.verdict = "not compatible".into();
        return r;
    }
    // Hugging Face counts gpt-oss MXFP4 tensors (U8) in weights, not bytes: 4.25 bits each on disk; NVFP4 codes are
    // U8 byte arrays (two weights each) and FP8 weights / scales one byte each
    let raw: f64 = params.iter().map(|(k, n)| n * if k == "U8" && kind == "gptoss" && lowbit.is_none() { 4.25 / 8.0 } else { bytes_of(k) }).sum();
    step(&mut r, "Weights format", params.iter().map(|(k, n)| format!("{k} {:.2}B", n / 1e9)).collect::<Vec<_>>().join(", ") + &format!(" = {:.1} GB to download", raw / 1e9), "ok");
    let pget = |k: &str| params.iter().find(|x| x.0 == k).map_or(0.0, |x| x.1);
    let vault = if let Some(what) = &lowbit {
        let lb = pget("U8") + pget("F8_E4M3");
        let v = (pget("BF16") + pget("F16")) * 2.0 * 0.67 + lb + pget("F32") * 4.0;
        step(&mut r, "Compression", format!("{what}: low-bit matrices kept as released (codes and scales byte for byte, verify-source checks them), bf16 parts huffman4 (lossless, ~67%) -> vault ~{:.1} GB", v / 1e9), "ok");
        v
    } else if kind == "gptoss" {
        let v = pget("BF16") * 2.0 * 0.67 + pget("U8") * 4.25 / 8.0 * 0.965;
        step(&mut r, "Compression", format!("bf16 parts huffman4 (lossless, ~67%), MXFP4 experts MXF2 (exact to the release, ~96.5%) -> vault ~{:.1} GB", v / 1e9), "ok");
        v
    } else {
        let v = raw * if params.iter().any(|x| x.0 == "BF16" || x.0 == "F16") { 0.67 } else { 0.335 };
        step(&mut r, "Compression", format!("huffman4, lossless (every matrix verified bit-exact) -> vault ~{:.1} GB (~67% of bf16)", v / 1e9), "ok");
        v
    };
    r.kind = Some(kind.into());
    r.vault_gb = Some(vault / 1e9);
    r.download_gb = Some(raw / 1e9);
    let mut ok_disk = true;
    if hw.dl_free < raw * 1.05 + 2e9 {
        step(&mut r, "Disk: download", format!("{} has {:.0} GB free, needs ~{:.0} GB", hw.dl_dir.display(), hw.dl_free / 1e9, raw / 1e9 * 1.05 + 2.0), "bad");
        ok_disk = false;
    } else {
        step(&mut r, "Disk: download", format!("{}: {:.0} GB free", hw.dl_dir.display(), hw.dl_free / 1e9), "ok");
    }
    if hw.vault_free < vault + 2e9 {
        step(&mut r, "Disk: vault", format!("{} has {:.0} GB free, needs ~{:.0} GB (fast NVMe)", hw.vault_dir.display(), hw.vault_free / 1e9, vault / 1e9 + 2.0), "bad");
        ok_disk = false;
    } else {
        step(&mut r, "Disk: vault", format!("{}: {:.0} GB free", hw.vault_dir.display(), hw.vault_free / 1e9), "ok");
    }
    let l = c["num_hidden_layers"].as_f64().unwrap_or(0.0);
    let hid = c["hidden_size"].as_f64().unwrap_or(0.0);
    let fast = hw.ram_w + hw.vram;
    let (tier, tps);
    if kind == "dense" || (kind == "graph" && !graph_moe) {
        if kind == "dense" && vault <= hw.vram - 0.5e9 && crate::gpu_available() {
            tier = "fits in GPU memory".to_string();
            tps = GPU_GBPS / vault;
        } else if vault <= hw.ram_w {
            tier = "fits in RAM (CPU decode)".to_string();
            tps = 0.95 * hw.cpu_bps / vault;
        } else {
            tier = format!("streams {:.1} GB per pass from the SSD", (vault - hw.ram_w) / 1e9);
            let t_pass = (vault - hw.ram_w) / hw.disk_bps + 0.6 * vault / hw.cpu_bps;
            tps = 1.0 / t_pass;
        }
    } else {
        let e = c["num_experts"].as_f64().or_else(|| c["num_local_experts"].as_f64()).unwrap_or(1.0);
        let k = c["num_experts_per_tok"].as_f64().unwrap_or(1.0);
        let i = c["moe_intermediate_size"].as_f64().or_else(|| c["intermediate_size"].as_f64()).unwrap_or(0.0);
        let per_exp = 3.0 * i * hid;
        let ex_total = l * e * per_exp;
        let active = if total > ex_total { total - ex_total + l * k * per_exp } else { total };
        let bpp = if kind == "gptoss" { 4.25 / 8.0 * 0.965 } else { 2.0 * 0.67 };
        let ex_bytes = ex_total * bpp;
        let c_frac = ((fast - (vault - ex_bytes)) / ex_bytes.max(1.0)).clamp(0.0, 1.0);
        let hit = if c_frac >= 1.0 { 1.0 } else if c_frac < 0.525 { 0.95 * (c_frac / 0.525).sqrt() } else { 0.95 + 0.05 * (c_frac - 0.525) / 0.475 };
        let io = (1.0 - hit) * l * k * per_exp * bpp / hw.disk_bps;
        let comp = active / 1e9 * if kind == "gptoss" { K_MOE_MXF } else { K_MOE_BF16 };
        tps = 1.0 / (io.max(comp) + 0.3 * io.min(comp) + 0.05);
        tier = format!("{e:.0} experts/layer, top {k:.0}, ~{:.1}B active; RAM + VRAM hold ~{:.0}% of experts (~{:.0}% hits)", active / 1e9, 100.0 * c_frac, 100.0 * hit);
    }
    step(&mut r, "Memory", tier, if tps >= 0.5 { "ok" } else { "warn" });
    step(&mut r, "Speed (estimate +-30%)", format!("~{tps:.2} tokens/s on this machine"), if tps >= 2.0 { "ok" } else if tps >= 0.5 { "warn" } else { "bad" });
    if let Some(m) = c["max_position_embeddings"].as_i64() {
        step(&mut r, "Context", format!("model maximum {} tokens; the harness sizes it to the KV cache it can afford", crate::session::fmt_int(m)), "ok");
    }
    r.est_tok_s = Some(tps);
    r.ok = ok_disk && tps >= 0.5;
    r.verdict = format!("{}{}", if tps >= 2.0 { "runs well" } else if tps >= 0.5 { "runs slowly" } else { "too slow" }, if ok_disk { "" } else { " - not enough disk space" });
    r
}

fn wanted(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    if path.starts_with("original/") || path.starts_with("metal/") || name.ends_with(".pth") {
        return false;
    }
    name.ends_with(".json") || name.ends_with(".safetensors") || name.ends_with(".jinja") || name.starts_with("tokenizer") || name.ends_with(".model") || name.ends_with(".txt")
}

/// A download folder's record of its files (`.cube_download.json`): for each file the hub id it was fetched as,
/// complete and checked (`done`), or still being fetched (`partial`). A local file whose id is not recorded - an older
/// revision of the repo, or a folder filled some other way - is never resumed: it is checked by hash when its size
/// matches, else fetched again from the start.
const DL_STATE: &str = ".cube_download.json";

/// what a hub file must hash to: LFS files by sha256 of the content, others by their git blob id (sha1 of
/// "blob <len>\0" + content)
#[derive(Clone)]
enum HubId {
    Sha256(String),
    GitBlob(String),
}

impl HubId {
    fn key(&self) -> String {
        match self {
            HubId::Sha256(h) => format!("sha256:{h}"),
            HubId::GitBlob(h) => format!("git:{h}"),
        }
    }
}

enum Hasher {
    Sha256(ring::digest::Context),
    Sha1(sha1_smol::Sha1),
}

impl Hasher {
    fn new(id: &HubId, size: u64) -> Hasher {
        match id {
            HubId::Sha256(_) => Hasher::Sha256(ring::digest::Context::new(&ring::digest::SHA256)),
            HubId::GitBlob(_) => {
                let mut h = sha1_smol::Sha1::new();
                h.update(format!("blob {size}\0").as_bytes());
                Hasher::Sha1(h)
            }
        }
    }
    fn update(&mut self, b: &[u8]) {
        match self {
            Hasher::Sha256(c) => c.update(b),
            Hasher::Sha1(h) => h.update(b),
        }
    }
    /// true when the content hashed so far is the hub's file
    fn matches(self, id: &HubId) -> bool {
        match (self, id) {
            (Hasher::Sha256(c), HubId::Sha256(want)) => c.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>() == *want,
            (Hasher::Sha1(h), HubId::GitBlob(want)) => h.digest().to_string() == *want,
            _ => false,
        }
    }
}

/// hash the first `n` bytes of a local file into `h`
fn hash_prefix(path: &Path, n: u64, h: &mut Hasher, stop: &dyn Fn() -> bool) -> Result<()> {
    let mut f = std::fs::File::open(path)?.take(n);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if stop() {
            bail!("stopped");
        }
        let k = f.read(&mut buf)?;
        if k == 0 {
            return Ok(());
        }
        h.update(&buf[..k]);
    }
}

fn load_state(dst: &Path) -> J {
    std::fs::read_to_string(dst.join(DL_STATE)).ok().and_then(|t| serde_json::from_str(&t).ok()).filter(|j: &J| j.is_object()).unwrap_or_else(|| json!({"done": {}, "partial": {}}))
}

fn save_state(dst: &Path, st: &J) -> Result<()> {
    let tmp = dst.join(format!("{DL_STATE}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(st)?)?;
    std::fs::rename(&tmp, dst.join(DL_STATE))?;
    Ok(())
}

fn set_state(st: &mut J, table: &str, path: &str, key: Option<&str>) {
    if !st[table].is_object() {
        st[table] = json!({});
    }
    let m = st[table].as_object_mut().unwrap();
    match key {
        Some(k) => {
            m.insert(path.to_string(), json!(k));
        }
        None => {
            m.remove(path);
        }
    }
}

/// files at least this big are fetched over several connections (the hub's speed per connection is often far below the
/// line's: measured 8 x 20 MB ranges 18.6 MB/s vs 8.2 MB/s for one, 2026-12-12)
const SEG_MIN: u64 = 64 << 20;

/// parallel connections per large file: `CUBE_DL_CONN` (1-32), default 8
fn dl_conns() -> u64 {
    std::env::var("CUBE_DL_CONN").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &u64| (1..=32).contains(&n)).unwrap_or(8)
}

/// Fetch bytes [a, b) of `url` into `out` (already `b` or more bytes long), from `a + prog` on, retrying a dropped
/// connection from where it stopped. `prog` counts the bytes of [a, b) written so far.
fn fetch_range(url: &str, out: &Path, a: u64, b: u64, prog: &std::sync::atomic::AtomicU64, abort: &std::sync::atomic::AtomicBool) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    use std::sync::atomic::Ordering::SeqCst;
    let mut fails = 0u32;
    while a + prog.load(SeqCst) < b {
        let r: Result<()> = (|| {
            let from = a + prog.load(SeqCst);
            let mut req = agent().get(url).set("User-Agent", "cube-harness-rs/0.1").set("Range", &format!("bytes={from}-{}", b - 1));
            if let Some(t) = token() {
                req = req.set("Authorization", &format!("Bearer {t}"));
            }
            let resp = req.call().map_err(|e| anyhow!("{e}"))?;
            anyhow::ensure!(resp.status() == 206, "the server ignored the range request (HTTP {})", resp.status());
            let mut f = std::fs::OpenOptions::new().write(true).open(out)?;
            f.seek(SeekFrom::Start(from))?;
            let mut rd = resp.into_reader();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                if abort.load(SeqCst) {
                    bail!("stopped");
                }
                let room = b - a - prog.load(SeqCst);
                if room == 0 {
                    break;
                }
                let n = rd.read(&mut buf[..room.min(1 << 20) as usize])?;
                if n == 0 {
                    break;
                }
                f.write_all(&buf[..n])?;
                prog.fetch_add(n as u64, SeqCst);
            }
            f.flush()?;
            Ok(())
        })();
        if abort.load(SeqCst) {
            bail!("stopped");
        }
        if let Err(e) = r {
            if e.to_string().contains("ignored the range") {
                return Err(e);
            }
            fails += 1;
            anyhow::ensure!(fails <= 8, "bytes {a}-{b}: {e} (gave up after 8 tries)");
            std::thread::sleep(Duration::from_secs(2 * fails as u64));
        }
    }
    Ok(())
}

/// Download the files a vault needs. Resumable, but only onto a partial file of the same hub revision of that file;
/// every file is checked against the hub's sha256 (LFS) or git blob id before it counts as downloaded. Large files come
/// over `dl_conns()` connections at once; their progress per range is kept in the folder's record, so a stopped or
/// failed download continues every range where it stopped.
pub fn download(repo: &str, dst: &Path, log: &mut dyn FnMut(String), stop: &dyn Fn() -> bool) -> Result<()> {
    let tree = get_json(&format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=1"))?;
    let files: Vec<(String, u64, HubId)> = tree
        .as_array()
        .context("file list")?
        .iter()
        .filter(|f| f["type"] == "file")
        .filter_map(|f| {
            let path = f["path"].as_str().unwrap_or("").to_string();
            let size = f["lfs"]["size"].as_u64().or_else(|| f["size"].as_u64()).unwrap_or(0);
            let id = match (f["lfs"]["oid"].as_str(), f["oid"].as_str()) {
                (Some(h), _) => HubId::Sha256(h.to_ascii_lowercase()),
                (None, Some(h)) => HubId::GitBlob(h.to_ascii_lowercase()),
                _ => return None,
            };
            Some((path, size, id))
        })
        .filter(|(p, _, _)| wanted(p))
        .collect();
    let total: u64 = files.iter().map(|f| f.1).sum();
    log(format!("{} files, {:.2} GB", files.len(), total as f64 / 1e9));
    std::fs::create_dir_all(dst)?;
    let mut st = load_state(dst);
    // until every file is in, the folder is marked incomplete (compress refuses it)
    st["complete"] = json!(false);
    save_state(dst, &st)?;
    let mut done_all = 0u64;
    let t0 = Instant::now();
    for (path, size, id) in files {
        let key = id.key();
        let out = dst.join(&path);
        if let Some(d) = out.parent() {
            std::fs::create_dir_all(d)?;
        }
        let have = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        if have == size && st["done"][&path].as_str() == Some(key.as_str()) {
            done_all += size;
            continue;
        }
        // a parallel download of this revision in progress is preallocated to full size: continue it, don't hash it
        let ranged = st["partial"][&path].as_str() == Some(key.as_str()) && st["segments"][&path].is_array();
        if have == size && have > 0 && !ranged {
            // complete size but not recorded as this revision: keep it only if it hashes to the hub's file
            log(format!("  {path}: checking the local copy against the hub ({})", if matches!(id, HubId::Sha256(_)) { "sha256" } else { "git blob id" }));
            let mut h = Hasher::new(&id, size);
            hash_prefix(&out, size, &mut h, stop)?;
            if h.matches(&id) {
                set_state(&mut st, "done", &path, Some(&key));
                set_state(&mut st, "partial", &path, None);
                save_state(dst, &st)?;
                done_all += size;
                continue;
            }
            log(format!("  {path}: differs from the hub's current file (another revision): fetching it again"));
        }
        let resume_ok = have > 0 && have < size && st["partial"][&path].as_str() == Some(key.as_str());
        if have > 0 && !resume_ok && have != size {
            log(format!("  {path}: the local {have} bytes are not a partial download of the hub's current file: fetching it again"));
        }
        let url = format!("https://huggingface.co/{repo}/resolve/main/{path}");
        if size >= SEG_MIN && dl_conns() > 1 {
            match download_parallel(&url, &path, &out, size, &id, &key, have, dst, &mut st, done_all, total, t0, log, stop) {
                Ok(()) => {
                    done_all += size;
                    continue;
                }
                Err(e) if e.to_string().contains("ignored the range") => log(format!("  {path}: {e}; fetching it over one connection")),
                Err(e) => return Err(e),
            }
        }
        let have = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        let resume = have > 0 && have < size && st["partial"][&path].as_str() == Some(key.as_str()) && st["segments"][&path].is_null();
        set_state(&mut st, "done", &path, None);
        set_state(&mut st, "partial", &path, Some(&key));
        set_state(&mut st, "segments", &path, None);
        save_state(dst, &st)?;
        let mut req = agent().get(&url).set("User-Agent", "cube-harness-rs/0.1");
        if let Some(t) = token() {
            req = req.set("Authorization", &format!("Bearer {t}"));
        }
        if resume {
            req = req.set("Range", &format!("bytes={have}-"));
        }
        let resp = req.call().map_err(|e| anyhow!("download {path}: {e}"))?;
        let partial = resume && resp.status() == 206;
        let mut h = Hasher::new(&id, size);
        if partial {
            hash_prefix(&out, have, &mut h, stop)?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).write(true).append(partial).truncate(!partial).open(&out)?;
        let mut rd = resp.into_reader();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = if partial { have } else { 0 };
        let mut last = Instant::now();
        loop {
            if stop() {
                bail!("stopped");
            }
            let n = rd.read(&mut buf)?;
            if n == 0 {
                break;
            }
            f.write_all(&buf[..n])?;
            h.update(&buf[..n]);
            got += n as u64;
            if last.elapsed().as_secs_f64() > 2.0 {
                last = Instant::now();
                let all = done_all + got;
                log(format!("  {path}: {:.0}/{:.0} MB  (total {:.1}/{:.1} GB, {:.0} MB/s)", got as f64 / 1e6, size as f64 / 1e6, all as f64 / 1e9, total as f64 / 1e9, all as f64 / 1e6 / t0.elapsed().as_secs_f64()));
            }
        }
        f.flush()?;
        drop(f);
        anyhow::ensure!(size == 0 || got == size, "{path}: got {got} bytes, expected {size}");
        if !h.matches(&id) {
            // never resume onto it: the next run fetches it from the start
            set_state(&mut st, "partial", &path, None);
            save_state(dst, &st)?;
            bail!("{path}: the downloaded file does not match the hub's {} - run the download again", if matches!(id, HubId::Sha256(_)) { "sha256" } else { "git blob id" });
        }
        set_state(&mut st, "partial", &path, None);
        set_state(&mut st, "done", &path, Some(&key));
        save_state(dst, &st)?;
        done_all += size.max(got);
    }
    st["complete"] = json!(true);
    save_state(dst, &st)?;
    log(format!("downloaded and checked {:.2} GB in {:.0} s", total as f64 / 1e9, t0.elapsed().as_secs_f64()));
    Ok(())
}

/// One large file over several ranges at once (see `download`). `have` = its local length now.
#[allow(clippy::too_many_arguments)]
fn download_parallel(
    url: &str,
    path: &str,
    out: &Path,
    size: u64,
    id: &HubId,
    key: &str,
    have: u64,
    dst: &Path,
    st: &mut J,
    done_all: u64,
    total: u64,
    t0: Instant,
    log: &mut dyn FnMut(String),
    stop: &dyn Fn() -> bool,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
    let same = st["partial"][path].as_str() == Some(key);
    let split = |a: u64, b: u64| -> Vec<[u64; 3]> {
        let n = dl_conns().min((b - a).div_ceil(8 << 20)).max(1);
        (0..n).map(|i| [a + (b - a) * i / n, a + (b - a) * (i + 1) / n, 0]).collect()
    };
    // ranges [start, end, written]: this revision's own record, or a single-connection prefix of it, or fresh
    let rec: Option<Vec<[u64; 3]>> = st["segments"][path].as_array().map(|a| a.iter().filter_map(|s| Some([s[0].as_u64()?, s[1].as_u64()?, s[2].as_u64()?])).collect());
    let segs: Vec<[u64; 3]> = match rec {
        Some(r) if same && have == size && !r.is_empty() && r.iter().all(|s| s[0] <= s[1] && s[2] <= s[1] - s[0]) && r.last().unwrap()[1] == size => r,
        _ if same && st["segments"][path].is_null() && have > 0 && have < size => {
            let mut v = vec![[0, have, have]];
            v.extend(split(have, size));
            v
        }
        _ => {
            if have > 0 {
                std::fs::OpenOptions::new().write(true).truncate(true).open(out)?;
            }
            split(0, size)
        }
    };
    {
        let f = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(out)?;
        if f.metadata()?.len() != size {
            f.set_len(size)?;
        }
    }
    let save = |st: &mut J, segs: &[[u64; 3]]| -> Result<()> {
        set_state(st, "done", path, None);
        set_state(st, "partial", path, Some(key));
        if !st["segments"].is_object() {
            st["segments"] = json!({});
        }
        st["segments"][path] = json!(segs);
        save_state(dst, st)
    };
    save(st, &segs)?;
    let prog: Vec<AtomicU64> = segs.iter().map(|s| AtomicU64::new(s[2])).collect();
    let abort = AtomicBool::new(false);
    let open = segs.iter().filter(|s| s[2] < s[1] - s[0]).count();
    log(format!("  {path}: {} of {:.0} MB to fetch over {open} connections", segs.iter().map(|s| s[1] - s[0] - s[2]).sum::<u64>() / 1_000_000, size as f64 / 1e6));
    let snapshot = |prog: &[AtomicU64]| -> Vec<[u64; 3]> { segs.iter().zip(prog).map(|(s, p)| [s[0], s[1], p.load(SeqCst)]).collect() };
    let errs: Vec<anyhow::Error> = std::thread::scope(|sc| {
        let hs: Vec<_> = segs.iter().zip(&prog).filter(|(s, p)| p.load(SeqCst) < s[1] - s[0]).map(|(s, p)| { let abort = &abort; sc.spawn(move || fetch_range(url, out, s[0], s[1], p, abort)) }).collect();
        let (mut last_log, mut last_save) = (Instant::now(), Instant::now());
        let t_file = Instant::now();
        let start_bytes: u64 = segs.iter().map(|s| s[2]).sum();
        while hs.iter().any(|h| !h.is_finished()) {
            std::thread::sleep(Duration::from_millis(250));
            if stop() {
                abort.store(true, SeqCst);
            }
            let got: u64 = prog.iter().map(|p| p.load(SeqCst)).sum();
            if last_log.elapsed().as_secs_f64() > 2.0 {
                last_log = Instant::now();
                let all = done_all + got;
                let rate = (got - start_bytes) as f64 / 1e6 / t_file.elapsed().as_secs_f64().max(1e-3);
                log(format!("  {path}: {:.0}/{:.0} MB  (total {:.1}/{:.1} GB, {rate:.0} MB/s over {open} connections)", got as f64 / 1e6, size as f64 / 1e6, all as f64 / 1e9, total as f64 / 1e9));
            }
            if last_save.elapsed().as_secs_f64() > 5.0 {
                last_save = Instant::now();
                let _ = save(st, &snapshot(&prog));
            }
        }
        hs.into_iter().filter_map(|h| match h.join() {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some(anyhow!("a download thread panicked")),
        }).collect()
    });
    save(st, &snapshot(&prog))?;
    if let Some(e) = errs.into_iter().next() {
        return Err(e.context(format!("{path}: download stopped; run it again to continue every range where it stopped")));
    }
    log(format!("  {path}: checking it against the hub ({})", if matches!(id, HubId::Sha256(_)) { "sha256" } else { "git blob id" }));
    let mut h = Hasher::new(id, size);
    hash_prefix(out, size, &mut h, stop)?;
    if !h.matches(id) {
        set_state(st, "partial", path, None);
        set_state(st, "segments", path, None);
        save_state(dst, st)?;
        bail!("{path}: the downloaded file does not match the hub's sha256 - run the download again (it starts this file over)");
    }
    set_state(st, "partial", path, None);
    set_state(st, "segments", path, None);
    set_state(st, "done", path, Some(key));
    save_state(dst, st)?;
    log(format!("  {path}: done ({:.0} s for the file)", t0.elapsed().as_secs_f64()));
    Ok(())
}

pub fn vault_name(repo: &str, kind: &str) -> String {
    let name: String = repo.rsplit('/').next().unwrap_or(repo).chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    format!("vault_{}{}", name.to_lowercase().replace('.', "_"), if kind == "gptoss" { "_mxf2" } else { "_huff" })
}

/// A downloaded Hugging Face checkpoint (config.json + safetensors) found in a model folder, maybe not compressed yet.
#[derive(Clone, Debug)]
pub struct Local {
    pub dir: PathBuf,
    pub name: String,
    pub model_type: String,
    /// "dense" | "moe" | "gptoss"; None = this engine cannot run it
    pub kind: Option<String>,
    pub bytes: u64,
    /// its vault, when one with the expected name exists in a model folder
    pub vault: Option<PathBuf>,
    /// kind "graph": the architecture file's name and its parity-gate result for this model type (None: not run)
    pub arch: Option<String>,
    pub gate: Option<String>,
}

pub fn kind_of(cfg: &J) -> (String, Option<String>) {
    let c = if cfg["text_config"].is_object() { &cfg["text_config"] } else { cfg };
    let mt = c["model_type"].as_str().unwrap_or("?").to_string();
    let k = if mt == "gpt_oss" {
        Some("gptoss")
    } else if c["use_sliding_window"] == true {
        // sliding-window attention: the built-in Qwen/Llama engines have none, the architecture files do
        None
    } else if mt == "qwen3_moe" || mt.starts_with("qwen4_moe") {
        Some("moe")
    } else if DENSE.contains(&mt.as_str()) && !(mt == "mistral" && !c["sliding_window"].is_null()) {
        Some("dense")
    } else {
        None
    };
    (mt, k.map(str::to_string))
}

/// `kind_of`, then an architecture file for the model type ("graph": the graph engine runs it).
/// A speculative-decoding draft (DFlash, EAGLE, MTP heads...): its config names a model type, but it is not a model on
/// its own: it proposes tokens from a target model's hidden states. `Some(reason)` for one.
pub fn draft_note(cfg: &J) -> Option<String> {
    let arch = cfg["architectures"].as_array().and_then(|a| a.first()).and_then(|x| x.as_str()).unwrap_or("");
    let a = arch.to_lowercase();
    let is = a.contains("draft") || a.contains("dflash") || a.contains("eagle") || a.contains("medusa") || cfg["dflash_config"].is_object();
    is.then(|| format!("{arch} is a speculative-decoding draft, not a model on its own: it proposes tokens for a target model from that model's hidden states, which this harness does not support yet"))
}

pub fn kind_of_p(p: &Paths, cfg: &J) -> (String, Option<String>) {
    let (mt, k) = kind_of(cfg);
    if k.is_some() {
        return (mt, k);
    }
    let g = crate::adapter::for_model_type(p, &mt).map(|_| "graph".to_string());
    (mt, g)
}

/// Checkpoint folders directly inside every model folder and the download folder.
pub fn local_checkpoints(p: &Paths, c: &Config) -> Vec<Local> {
    let hw = hardware(p, c);
    let mut bases: Vec<PathBuf> = crate::paths::model_dirs(p, c).into_iter().map(|m| m.path).collect();
    if !bases.contains(&hw.dl_dir) {
        bases.push(hw.dl_dir.clone());
    }
    let vaults = crate::paths::find_vaults(p, c);
    let mut out: Vec<Local> = Vec::new();
    for b in bases {
        let Ok(rd) = std::fs::read_dir(&b) else { continue };
        let mut ds: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|d| d.is_dir()).collect();
        ds.sort();
        for d in ds {
            if crate::paths::is_vault(&d) || !d.join("config.json").exists() || out.iter().any(|x| x.dir == d) {
                continue;
            }
            let st: Vec<PathBuf> = std::fs::read_dir(&d).map(|r| r.flatten().map(|e| e.path()).filter(|f| f.extension().map_or(false, |x| x == "safetensors")).collect()).unwrap_or_default();
            if st.is_empty() {
                continue;
            }
            let cfg: J = std::fs::read(d.join("config.json")).ok().and_then(|x| serde_json::from_slice(&x).ok()).unwrap_or(J::Null);
            let (mt, kind) = kind_of_p(p, &cfg);
            let name = d.file_name().unwrap().to_string_lossy().into_owned();
            let vn = vault_name(&name, kind.as_deref().unwrap_or(""));
            let af = if kind.as_deref() == Some("graph") { crate::adapter::for_model_type(p, &mt) } else { None };
            out.push(Local {
                arch: af.as_ref().map(|a| a.arch.name.clone()),
                gate: af.as_ref().and_then(|a| crate::adapter::gate_record(p, a, &mt)).and_then(|g| g["result"].as_str().map(String::from)),
                bytes: st.iter().map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0)).sum(),
                vault: vaults.iter().find(|(n, _)| *n == vn).map(|x| x.1.clone()),
                dir: d,
                name,
                model_type: mt,
                kind,
            });
        }
    }
    out
}

/// pack -> check -> tune a checkpoint folder into `dst_dir`; returns the vault path
pub fn compress_local(p: &Paths, c: &Config, src: &Path, dst_dir: &Path, repo: Option<&str>, tune_after: bool, log: &mut dyn FnMut(String), stop: &(dyn Fn() -> bool + Sync)) -> Result<PathBuf> {
    if let Ok(t) = std::fs::read_to_string(src.join(DL_STATE)) {
        let st: J = serde_json::from_str(&t).unwrap_or(J::Null);
        if st["complete"] == json!(false) {
            let mid: Vec<&String> = st["partial"].as_object().map(|m| m.keys().collect()).unwrap_or_default();
            bail!("the download into {} is not finished{} - download it again first (it continues where it stopped)", src.display(), if mid.is_empty() { String::new() } else { format!(" (stopped in {})", mid.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")) });
        }
    }
    let cfg: J = serde_json::from_slice(&std::fs::read(src.join("config.json")).context("config.json")?).with_context(|| format!("{}: not valid JSON", src.join("config.json").display()))?;
    if let Some(n) = draft_note(&cfg) {
        bail!("{n}");
    }
    let (mt, kind) = kind_of_p(p, &cfg);
    let kind = kind.ok_or_else(|| anyhow!("{mt}: not supported by this engine, and no architecture file lists it (docs/ADAPTER.md)"))?;
    let arch_file = if kind == "graph" { crate::adapter::for_model_type(p, &mt) } else { None };
    if let Some(af) = &arch_file {
        let r = crate::adapter::report(p, src)?;
        anyhow::ensure!(r.can_pack(), "architecture file {} does not cover this checkpoint:\n{}", af.path.display(), r.lines().join("\n"));
        log(format!("{mt}: no built-in engine; architecture file {} ({}) - {}", af.arch.name, af.path.display(), r.gate.as_ref().map_or("parity gate not run yet".to_string(), |g| format!("parity gate {}", g["result"].as_str().unwrap_or("?")))));
    }
    let name = src.file_name().unwrap().to_string_lossy().into_owned();
    let vd = dst_dir.join(vault_name(&name, &kind));
    let need: u64 = std::fs::read_dir(src)?.flatten().filter(|e| e.path().extension().map_or(false, |x| x == "safetensors")).map(|e| e.metadata().map(|m| m.len()).unwrap_or(0)).sum();
    std::fs::create_dir_all(dst_dir)?;
    let free = crate::storage::free_bytes(dst_dir);
    anyhow::ensure!(free > need + 2_000_000_000, "{} has {:.1} GB free; the vault needs up to {:.1} GB + 2 GB margin", dst_dir.display(), free as f64 / 1e9, need as f64 / 1e9);
    log(format!("[1/3] compressing {} into {} ({})", src.display(), vd.display(), if kind == "gptoss" { "huffman4 + MXF2 experts, exact to the release" } else if kind == "graph" { "huffman4, lossless, by tensor name with the architecture file" } else { "huffman4, lossless" }));
    if vd.exists() {
        std::fs::remove_dir_all(&vd)?;
    }
    let opt = cube_pack::Options { codec: cube_vault::Codec::Huff4, convert: false, mxf2: true, repo: repo.map(str::to_string).or(Some(name.clone())), level: None };
    let t0 = Instant::now();
    let last = std::cell::Cell::new(Instant::now());
    let lg = std::cell::RefCell::new(&mut *log);
    let progress = |s: &str| {
        if last.get().elapsed().as_secs_f64() > 2.0 {
            last.set(Instant::now());
            (lg.borrow_mut())(format!("  {}", s.trim()));
        }
    };
    let r = match &arch_file {
        Some(af) => cube_pack::pack_with_arch(src, &vd, &opt, &af.path, &progress),
        None => cube_pack::pack(src, &vd, &opt, &progress),
    };
    drop(lg);
    let r = match r {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&vd);
            return Err(e);
        }
    };
    log(format!("  packed {:?}: {} streams, {:.2} GB -> {:.2} GB ({:.4}), lossless={}, {:.1} min", r.arch, r.streams, r.raw as f64 / 1e9, r.stored as f64 / 1e9, r.stored as f64 / r.raw.max(1) as f64, !r.lossy, t0.elapsed().as_secs_f64() / 60.0));
    log("[2/3] checking every stream of the vault".into());
    let (_, bad) = crate::storage::check_vault(&vd, log)?;
    anyhow::ensure!(bad == 0, "{bad} streams failed their checksum");
    if tune_after && !stop() {
        log("[3/3] tuning the engine settings for this machine".into());
        tune(p, c, &vd, 64, log)?;
    }
    log(format!("ready: {}  (the source checkpoint {} is no longer needed to run it)", vd.display(), src.display()));
    Ok(vd)
}

/// download -> pack -> check -> tune; returns the vault path
pub fn install(p: &Paths, c: &Config, repo: &str, tune_after: bool, log: &mut dyn FnMut(String), stop: &(dyn Fn() -> bool + Sync)) -> Result<PathBuf> {
    let hw = hardware(p, c);
    let a = assess(repo, &hw);
    a.kind.clone().ok_or_else(|| anyhow!("{repo}: {}", a.verdict))?;
    let name: String = repo.rsplit('/').next().unwrap_or(repo).chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    let src = hw.dl_dir.join(&name);
    log(format!("downloading {repo} (~{:.1} GB) to {}", a.download_gb.unwrap_or(0.0), src.display()));
    download(repo, &src, log, stop)?;
    if stop() {
        bail!("stopped");
    }
    compress_local(p, c, &src, &hw.vault_dir, Some(repo), tune_after, log, stop)
}

const PROMPTS: [&str; 2] = ["In two sentences, explain what a compiler does.", "Write a Python function that reverses a string."];

fn loops(text: &str) -> bool {
    let t: Vec<char> = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
    if t.len() <= 200 {
        return false;
    }
    let s: String = t.iter().collect();
    (0..t.len().saturating_sub(24)).step_by(12).any(|i| {
        let w: String = t[i..i + 24].iter().collect();
        s.matches(&w).count() >= 5
    })
}

/// Measure the candidate engine settings on short greedy replies; the fastest sane one goes to <vault>/tuned.json.
pub fn tune(p: &Paths, base: &Config, vault: &Path, tokens: i64, log: &mut dyn FnMut(String)) -> Result<Option<J>> {
    let (rec, _) = crate::settings::recommended(vault)?;
    let mut cfg = base.clone();
    for (k, v) in rec {
        cfg.set(&k, v);
    }
    cfg.set("vault", json!(vault.to_string_lossy()));
    cfg.set("greedy", json!(true));
    cfg.set("max_new", json!(tokens));
    cfg.set("think", json!(false));
    let n = crate::hw::threads();
    let mut cands: Vec<J> = vec![json!({"threads": n.saturating_sub(2).max(1)}), json!({"threads": n.saturating_sub(1).max(1)}), json!({"threads": n})];
    cands.dedup();
    if let Some(sp) = crate::storage::read_speed(p, vault.parent().unwrap_or(vault), false) {
        if sp < 500.0 {
            log(format!("note: {} is on a slow drive ({sp:.0} MB/s) - tuning will measure the drive; move it to an SSD folder first for real numbers", vault.display()));
        }
    }
    // one RAM budget for every candidate: free RAM drifts between loads, and the cache size would change with it
    if cfg.f64("resident_mb") <= 0.0 {
        if let Ok(v) = cube_vault::Vault::open(vault) {
            let free = crate::hw::ram_mb().1;
            let mb = crate::session::auto_resident_mb(v.meta(), cfg.i64("ctx").max(64) as usize, cfg.bool("kv16"), free).round();
            cfg.set("resident_mb", json!(mb));
            log(format!("RAM budget {mb:.0} MB for every candidate (from {free:.0} MB free now), so only the settings under test change"));
        }
    }
    // A dense model that streams from disk with a GPU: the memory plan ("cube"). What decides speed there is what RAM
    // and VRAM hold, so the candidates are the drafts that fit (each takes VRAM the target's resident layers could
    // use) with gpu_hold auto, then the largest draft with no layers held (the baseline). Threads stay at n - 2.
    let mut plan_mode = false;
    // the candidate the plan is measured against (no layers / experts in VRAM)
    let mut base_settings: Option<serde_json::Value> = None;
    if let Ok(v) = cube_vault::Vault::open(vault) {
        let m = v.meta();
        let total: u64 = (0..v.n_streams()).map(|i| v.stream(i).padded).sum();
        let streams = (cfg.f64("resident_mb") * 1e6) < total as f64;
        let ctx = cfg.i64("ctx").max(64) as usize;
        let gpu_fits_all = cube_gpu::vram().map_or(false, |f| cube_gpu::vram_needed(&v, ctx, None) + 400_000_000 < f.0 as u64);
        if m.arch == cube_vault::meta::Arch::Dense && m.level.is_none() && streams && cube_gpu::gpu().is_some() && !gpu_fits_all && cfg.str("mode") != "cpu" {
            plan_mode = true;
            let th = n.saturating_sub(2).max(1);
            let ds = crate::session::draft_candidates(p, &cfg, vault, &v, ctx);
            let name = |d: &PathBuf| d.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
            // draft depth k: the Config value and 12 (measured, 14B + 1.7B, 24-node trees: code reply 0.78 -> 1.10 tok/s
            // at 12, a short explanation 1.00 -> 0.70 - it depends on the text, so the tuner's two prompts decide)
            let k0 = cfg.i64("k").max(1);
            let ks: Vec<i64> = if k0 == 12 { vec![12] } else { vec![k0, 12] };
            cands = Vec::new();
            for (i, d) in ds.iter().take(3).enumerate() {
                for &k in if i == 0 { &ks[..] } else { &ks[..1] } {
                    cands.push(json!({"threads": th, "draft": name(d), "gpu_hold": "auto", "k": k}));
                }
            }
            match ds.first() {
                Some(d) => cands.push(json!({"threads": th, "draft": name(d), "gpu_hold": "off", "k": k0})),
                None => {
                    cands = vec![json!({"threads": th, "draft": "none", "gpu_hold": "auto"}), json!({"threads": th, "draft": "none", "gpu_hold": "off"})];
                }
            }
            base_settings = cands.last().cloned();
            log(format!(
                "memory plan: {} streams {:.1} GB per token from disk with {:.0} MB pinned in RAM; trying {} draft(s) with layers held in VRAM \
                 (the largest at draft depth k {} and 12), then no layers held. Every candidate must reply with exactly the same greedy text.",
                vault.file_name().unwrap_or_default().to_string_lossy(),
                total as f64 / 1e9,
                cfg.f64("resident_mb"),
                ds.len().min(3),
                cfg.i64("k").max(1)
            ));
        } else if m.moe.is_some() && m.arch != cube_vault::meta::Arch::Qwen4Moe && m.arch != cube_vault::meta::Arch::Graph && m.level.is_none() && (cube_gpu::gpu().is_some() || std::env::var_os("CUBE_PLAN_TEST").is_some()) && cfg.str("mode") != "cpu" {
            // (CUBE_PLAN_TEST: run the MoE plan's candidates and gate without a GPU - every candidate then runs on the CPU)
            // A mixture-of-experts model: attention (+ output) pinned, the most-used experts cached in RAM, experts evicted from it
            // kept in VRAM (the free VRAM - 600 MB), the rest read from disk. What the plan can move: the output layer
            // (on the GPU it takes VRAM the expert tier could hold; on the CPU it costs CPU time per token), and how many
            // layers ahead experts are prefetched (Config moe_prefetch; auto = 2 for gpt-oss, 0 for Qwen3-MoE). Baseline:
            // no VRAM tiers at all (mode cpu). Same rule as dense: every candidate must give the same greedy text.
            plan_mode = true;
            let th = n.saturating_sub(2).max(1);
            let auto_pf: i64 = if m.arch == cube_vault::meta::Arch::Gptoss { 2 } else { 0 };
            let alt_pf: Vec<i64> = if auto_pf == 0 { vec![1] } else { vec![0, auto_pf + 1] };
            cands = vec![
                json!({"threads": th, "mode": "auto", "cpu_head": false, "moe_prefetch": -1}),
                json!({"threads": th, "mode": "auto", "cpu_head": true, "moe_prefetch": -1}),
            ];
            for pf in alt_pf {
                cands.push(json!({"threads": th, "mode": "auto", "cpu_head": false, "moe_prefetch": pf}));
            }
            cands.push(json!({"threads": th, "mode": "cpu", "cpu_head": false, "moe_prefetch": -1}));
            base_settings = cands.last().cloned();
            log(format!(
                "memory plan (mixture of experts): {} has {:.1} GB of weights, {:.0} MB of RAM for pins + the expert cache; trying \
                 the output layer on the GPU vs the CPU (more VRAM for experts) and expert prefetch auto ({auto_pf}) vs others, \
                 then no VRAM tiers (CPU only). Every candidate must reply with exactly the same greedy text.",
                vault.file_name().unwrap_or_default().to_string_lossy(),
                total as f64 / 1e9,
                cfg.f64("resident_mb"),
            ));
        }
    }
    log(format!("{} configuration(s) to test: {}", cands.len(), cands.iter().map(|c| c.to_string()).collect::<Vec<_>>().join("; ")));
    let tools = crate::tools::Tools { list: Vec::new(), extra: Default::default(), artifacts: std::sync::Arc::new(crate::tools::artifact::Artifacts::new(p.artifacts())) };
    // each candidate runs twice, in order then in reverse (A B C C B A): whatever drifts during tuning (the OS file
    // cache warming, other programs, heat) then weighs on every candidate alike, and the two runs measure the noise
    let mut runs: Vec<Vec<J>> = vec![Vec::new(); cands.len()];
    let mut best = 0.0f64;
    let mut reference: Option<Vec<String>> = None;
    let order: Vec<(usize, usize)> = (0..cands.len()).map(|i| (1, i)).chain((0..cands.len()).rev().map(|i| (2, i))).collect();
    for (pass, ci) in order {
        let cd = &cands[ci];
        if pass == 2 && runs[ci].first().map_or(true, |r| r["sane"] != true || r["early_stop"] == true) {
            continue;
        }
        let mut c2 = cfg.clone();
        for (k, v) in cd.as_object().unwrap() {
            c2.set(k, v.clone());
        }
        log(format!("  run {pass}/2, before {cd}: {}", crate::hw::mem_report()));
        let t0 = Instant::now();
        let r = (|| -> Result<J> {
            let mut s = crate::session::Session::open(p, &c2)?;
            log(format!("  loaded {cd}, context {}: {}", c2.i64("ctx"), crate::hw::mem_report()));
            let (mut speeds, mut texts, mut early) = (Vec::new(), Vec::new(), false);
            for (i, pr) in PROMPTS.iter().enumerate() {
                let (new, st) = s.reply(p, &[json!({"role": "user", "content": pr})], "", &tools, &[], 0, &mut |_| {}, &|| false)?;
                let sp = st.split(" tok/s").next().and_then(|x| x.rsplit(' ').next()).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                speeds.push(sp);
                let last = new.last().cloned().unwrap_or(J::Null);
                texts.push(format!("{}{}", last["content"].as_str().unwrap_or(""), last["thinking"].as_str().unwrap_or("")));
                if pass == 1 && i == 0 && best > 0.0 && speeds[0] < 0.6 * best {
                    early = true;
                    break;
                }
            }
            let sane = texts.iter().all(|t| !t.trim().is_empty()) && !texts.iter().any(|t| loops(t));
            let tok_s = (speeds.iter().sum::<f64>() / speeds.len() as f64 * 1000.0).round() / 1000.0;
            Ok(json!({"settings": cd, "run": pass, "tok_s": tok_s, "sane": sane, "how": s.how, "secs": t0.elapsed().as_secs(), "early_stop": early, "texts": texts}))
        })()
        .unwrap_or_else(|e| json!({"settings": cd, "run": pass, "tok_s": 0.0, "sane": false, "error": e.to_string(), "secs": t0.elapsed().as_secs()}));
        let mut r = r;
        // memory plan: greedy output must not depend on where the weights sit or which draft verifies (lossless).
        // The first complete reply set is the reference; any candidate that differs is rejected.
        if plan_mode && r["sane"] == true {
            let texts: Vec<String> = r["texts"].as_array().map(|a| a.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
            match &reference {
                None if r["early_stop"] != true => reference = Some(texts),
                Some(rf) if rf.iter().zip(&texts).any(|(a, b)| a != b) => {
                    r["sane"] = json!(false);
                    r["error"] = json!("greedy reply differs from the first candidate's: not lossless");
                }
                _ => {}
            }
        }
        if let Some(o) = r.as_object_mut() {
            o.remove("texts");
        }
        if r["sane"] == true && r["early_stop"] != true {
            best = best.max(r["tok_s"].as_f64().unwrap_or(0.0));
        }
        log(format!(
            "  {} {} run {pass}: {} tok/s in {} s{}{}",
            r["how"].as_str().unwrap_or(""),
            cd,
            r["tok_s"],
            r["secs"],
            if r["early_stop"] == true { "  (stopped early: slower)" } else { "" },
            if r["sane"] == true { String::new() } else { format!("  (rejected: {})", r["error"].as_str().unwrap_or("empty or looping reply")) }
        ));
        runs[ci].push(r);
    }
    log(format!("  after the last run: {}", crate::hw::mem_report()));
    // per candidate: mean of its sane runs; noise: the largest relative gap between a candidate's two runs
    let mut results = Vec::new();
    let mut noise = 0.0f64;
    for (ci, rs) in runs.iter().enumerate() {
        let ok: Vec<f64> = rs.iter().filter(|r| r["sane"] == true && r["early_stop"] != true).filter_map(|r| r["tok_s"].as_f64()).collect();
        let sane = !ok.is_empty() && rs.iter().all(|r| r["sane"] == true);
        let mean = if ok.is_empty() { 0.0 } else { ok.iter().sum::<f64>() / ok.len() as f64 };
        if ok.len() == 2 && mean > 0.0 {
            noise = noise.max((ok[0] - ok[1]).abs() / mean);
        }
        results.push(json!({"settings": cands[ci], "tok_s": (mean * 1000.0).round() / 1000.0, "runs": ok, "sane": sane, "detail": rs}));
    }
    let mut good: Vec<&J> = results.iter().filter(|r| r["sane"] == true).collect();
    good.sort_by(|a, b| b["tok_s"].as_f64().partial_cmp(&a["tok_s"].as_f64()).unwrap());
    let Some(top) = good.first().copied() else {
        log("tuning found no working setting - keeping the recommended defaults".into());
        return Ok(None);
    };
    let tops = top["tok_s"].as_f64().unwrap_or(0.0);
    for r in &good {
        log(format!("  {}: mean {} tok/s over runs {}", r["settings"], r["tok_s"], r["runs"]));
    }
    log(format!("  noise: the two runs of one setting differed by up to {:.1}%", 100.0 * noise));
    // a tie within the noise goes to the earliest candidate (fewest threads: leaves the machine more responsive)
    let tied: Vec<&J> = good.iter().copied().filter(|r| tops - r["tok_s"].as_f64().unwrap_or(0.0) <= noise * tops).collect();
    let b = results.iter().filter(|r| tied.iter().any(|t| std::ptr::eq(*t, *r))).next().unwrap_or(top);
    if tied.len() > 1 {
        log(format!(
            "  {} setting(s) within the noise of the fastest ({}): choosing {} (fewest threads)",
            tied.len(),
            top["settings"],
            b["settings"]
        ));
    }
    let mut out = json!({"date": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "settings": b["settings"], "tok_s": b["tok_s"], "results": results});
    if plan_mode {
        // the baseline (no layers held) for the record: what the plan gains on this machine
        // A baseline far slower than the best is stopped after one prompt ("stopped early: slower"), so it has no mean:
        // take its measured runs then (each one a real, gated reply set), and say so. A rejected run never counts.
        let base_runs: Vec<f64> = results
            .iter()
            .find(|r| Some(&r["settings"]) == base_settings.as_ref())
            .and_then(|r| r["detail"].as_array())
            .map(|d| d.iter().filter(|x| x["sane"] == true && x["tok_s"].as_f64().map_or(false, |t| t > 0.0)).filter_map(|x| x["tok_s"].as_f64()).collect())
            .unwrap_or_default();
        let base = (!base_runs.is_empty()).then(|| (base_runs.iter().sum::<f64>() / base_runs.len() as f64 * 1000.0).round() / 1000.0);
        let base_note = match base_runs.len() {
            0 => "baseline not measured".to_string(),
            1 => "baseline: 1 run (stopped early: slower)".to_string(),
            k => format!("baseline: mean of {k} runs"),
        };
        // (the baseline keeps the Config depth k, so the gain counts both the held layers and the depth)
        let how = b["detail"].as_array().and_then(|d| d.first()).and_then(|d| d["how"].as_str()).unwrap_or("").to_string();
        out["plan"] = json!({"kind": "memory plan (weights unchanged, lossless)", "how": how, "baseline_tok_s": base,
                             "baseline": base_settings, "baseline_note": base_note, "gain_pct": base.filter(|&x| x > 0.0).map(|x| ((b["tok_s"].as_f64().unwrap_or(0.0) / x - 1.0) * 1000.0).round() / 10.0)});
        if let Some(x) = base {
            let bs = base_settings.as_ref().map(|v| v.to_string()).unwrap_or_default();
            log(format!("  memory plan: {} tok/s vs {x} tok/s for the baseline {bs} ({:+.1}%; {base_note})", b["tok_s"], 100.0 * (b["tok_s"].as_f64().unwrap_or(0.0) / x - 1.0)));
        }
        log(format!("  plan: {how}"));
    }
    std::fs::write(cube_vault::side_file(&vault, "tuned.json"), serde_json::to_string_pretty(&out)?)?;
    log(format!("best: {} -> {} tok/s (saved to {})", b["settings"], b["tok_s"], cube_vault::side_file(&vault, "tuned.json").display()));
    Ok(Some(out))
}

// ---------------------------------------------------------------- uninstall (Models tab)

fn tree_bytes(p: &Path) -> u64 {
    if p.is_file() {
        return std::fs::metadata(p).map_or(0, |m| m.len());
    }
    std::fs::read_dir(p).map(|r| r.flatten().map(|e| tree_bytes(&e.path())).sum()).unwrap_or(0)
}

/// Refuse anything that is not a single model inside a folder: a model folder itself, the harness, a drive root.
fn removable(p: &Paths, c: &Config, d: &Path) -> Result<PathBuf> {
    let d = crate::paths::canon(d);
    anyhow::ensure!(d.exists(), "{} does not exist", d.display());
    anyhow::ensure!(d.parent().map_or(false, |x| x.parent().is_some()), "{} is a drive root", d.display());
    let roots: Vec<PathBuf> = [p.root.clone(), p.data.clone()].into_iter().chain(crate::paths::model_dirs(p, c).into_iter().map(|m| m.path)).map(|x| crate::paths::canon(&x)).collect();
    anyhow::ensure!(!roots.contains(&d), "{} is a model folder (or the harness), not one model", d.display());
    anyhow::ensure!(!roots.iter().any(|r| r.starts_with(&d)), "{} holds a model folder or the harness", d.display());
    Ok(d)
}

/// Delete a downloaded checkpoint folder (config.json + *.safetensors). Its vault, if any, stays. Returns bytes freed.
pub fn remove_checkpoint(p: &Paths, c: &Config, dir: &Path) -> Result<u64> {
    let d = removable(p, c, dir)?;
    anyhow::ensure!(d.is_dir() && !crate::paths::is_vault(&d), "{} is not a checkpoint folder", d.display());
    let has_st = std::fs::read_dir(&d)?.flatten().any(|e| e.path().extension().map_or(false, |x| x == "safetensors"));
    anyhow::ensure!(d.join("config.json").exists() && has_st, "{} has no config.json + .safetensors: not a checkpoint", d.display());
    let n = tree_bytes(&d);
    std::fs::remove_dir_all(&d).with_context(|| format!("deleting {}", d.display()))?;
    Ok(n)
}

/// Delete an installed vault: its folder, or a single-file `x.cv8` and the files kept beside it (`x.cv8.tuned.json`).
/// The checkpoint it was made from, if downloaded, stays. Returns bytes freed.
pub fn remove_vault(p: &Paths, c: &Config, path: &Path) -> Result<u64> {
    let d = removable(p, c, path)?;
    anyhow::ensure!(crate::paths::is_vault(&d), "{} is not a vault", d.display());
    if d.is_file() {
        let mut n = tree_bytes(&d);
        let stem = d.file_name().unwrap().to_string_lossy().into_owned();
        let side: Vec<PathBuf> = std::fs::read_dir(d.parent().unwrap())?.flatten().map(|e| e.path()).filter(|f| f.file_name().map_or(false, |x| x.to_string_lossy().starts_with(&format!("{stem}.")))).collect();
        std::fs::remove_file(&d).with_context(|| format!("deleting {}", d.display()))?;
        for f in side.into_iter().filter(|f| f.is_file()) {
            n += tree_bytes(&f);
            let _ = std::fs::remove_file(f);
        }
        return Ok(n);
    }
    let n = tree_bytes(&d);
    std::fs::remove_dir_all(&d).with_context(|| format!("deleting {}", d.display()))?;
    Ok(n)
}

#[cfg(test)]
mod uninstall_tests {
    use super::*;
    #[test]
    fn guards_and_deletes() {
        let root = std::env::temp_dir().join(format!("cube_uninst_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p = Paths::at(root.clone());
        p.ensure_dirs();
        let c = Config::load(&p);
        // a checkpoint and a vault in the built-in model folder
        let ck = p.vaults().join("Qwen3-0.6B");
        std::fs::create_dir_all(&ck).unwrap();
        std::fs::write(ck.join("config.json"), "{}").unwrap();
        std::fs::write(ck.join("model.safetensors"), vec![0u8; 1000]).unwrap();
        let v = p.vaults().join("vault_x");
        std::fs::create_dir_all(&v).unwrap();
        std::fs::write(v.join("vault.bin"), vec![0u8; 500]).unwrap();
        std::fs::write(v.join("vault.idx"), "x").unwrap();
        // refused: model folder itself, harness, data, a vault as a checkpoint, a checkpoint as a vault
        assert!(remove_vault(&p, &c, &p.vaults()).is_err());
        assert!(remove_checkpoint(&p, &c, &p.vaults()).is_err());
        assert!(remove_checkpoint(&p, &c, &root).is_err());
        assert!(remove_vault(&p, &c, &p.data).is_err());
        assert!(remove_checkpoint(&p, &c, &v).is_err());
        assert!(remove_vault(&p, &c, &ck).is_err());
        assert!(ck.exists() && v.exists());
        assert_eq!(remove_checkpoint(&p, &c, &ck).unwrap(), 1002);
        assert!(!ck.exists() && v.exists());
        assert_eq!(remove_vault(&p, &c, &v).unwrap(), 501);
        assert!(!v.exists() && p.vaults().exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
