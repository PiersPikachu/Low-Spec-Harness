//! The adapter: model types the engines have no code for, run from an architecture file (`cube_vault::arch`).
//!
//! - Files: `data/architectures/*.json` (yours, searched first), then `architectures/*.json` (shipped).
//! - `report`: for a checkpoint folder, the file that matches its model type and what the file and the checkpoint
//!   disagree on (tensors no op uses, tensors the ops miss) - empty lists mean it can be packed.
//! - `run_gate`: the parity gate (tools/adapter/check_arch.py) in the harness's Python venv (`.venv`, made by
//!   scripts\adapter\venv_setup.bat): a tiny random model with the checkpoint's own config settings, packed with the
//!   file and run against transformers. Results are kept in `data/adapter_gates.json`, per file content.

use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use cube_vault::arch::Arch;
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ArchFile {
    pub path: PathBuf,
    pub arch: Arch,
    pub text: String,
}

impl ArchFile {
    /// content hash (gate results belong to this exact text)
    pub fn hash(&self) -> String {
        format!("{:016x}", cube_vault::hash::xxh3(self.text.as_bytes()))
    }
}

pub fn arch_dirs(p: &Paths) -> Vec<PathBuf> {
    vec![p.data.join("architectures"), p.root.join("architectures")]
}

/// Every readable architecture file (yours first); unreadable ones are skipped with their error.
pub fn list(p: &Paths) -> (Vec<ArchFile>, Vec<String>) {
    let (mut out, mut errs) = (vec![], vec![]);
    for d in arch_dirs(p) {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut fs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|f| f.extension().is_some_and(|x| x == "json")).collect();
        fs.sort();
        for f in fs {
            match std::fs::read_to_string(&f).map_err(anyhow::Error::from).and_then(|t| Arch::parse(&t).map(|a| (a, t))) {
                Ok((arch, text)) => out.push(ArchFile { path: f, arch, text }),
                Err(e) => errs.push(format!("{}: {e:#}", f.display())),
            }
        }
    }
    (out, errs)
}

/// The text model type of a config.json
pub fn model_type(cfg: &J) -> String {
    let c = if cfg["text_config"].is_object() { &cfg["text_config"] } else { cfg };
    c["model_type"].as_str().unwrap_or("?").to_string()
}

/// The first architecture file (yours before the shipped ones) that lists this model type.
pub fn for_model_type(p: &Paths, mt: &str) -> Option<ArchFile> {
    list(p).0.into_iter().find(|a| a.arch.model_types.iter().any(|m| m == mt))
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub model_type: String,
    /// "dense" | "moe" | "gptoss" when a built-in engine runs it
    pub native: Option<String>,
    pub arch: Option<PathBuf>,
    pub arch_name: Option<String>,
    pub unused: Vec<String>,
    pub missing: Vec<String>,
    pub error: Option<String>,
    pub gate: Option<J>,
    /// a speculative-decoding draft (`hub::draft_note`): not a model on its own
    pub draft: Option<String>,
}

impl Report {
    pub fn can_pack(&self) -> bool {
        self.draft.is_none() && (self.native.is_some() || (self.arch.is_some() && self.unused.is_empty() && self.missing.is_empty() && self.error.is_none()))
    }

    pub fn lines(&self) -> Vec<String> {
        let mut v = vec![format!("model type: {}", self.model_type)];
        if let Some(d) = &self.draft {
            v.push(d.clone());
            return v;
        }
        if let Some(k) = &self.native {
            v.push(format!("built-in engine ({k}): no architecture file needed"));
            return v;
        }
        match (&self.arch, &self.arch_name) {
            (Some(p), Some(n)) => v.push(format!("architecture file: {n} ({})", p.display())),
            _ => {
                v.push(format!("no architecture file lists `{}` (in data/architectures or architectures): write one (docs/ADAPTER.md)", self.model_type));
                return v;
            }
        }
        if let Some(e) = &self.error {
            v.push(format!("the file does not apply: {e}"));
        }
        let show = |x: &[String]| x.iter().take(20).cloned().collect::<Vec<_>>().join(", ") + if x.len() > 20 { ", ..." } else { "" };
        if !self.unused.is_empty() {
            v.push(format!("tensors no op uses ({}) - blocks the file is missing: {}", self.unused.len(), show(&self.unused)));
        }
        if !self.missing.is_empty() {
            v.push(format!("tensors the ops need that the checkpoint lacks ({}): {}", self.missing.len(), show(&self.missing)));
        }
        if self.can_pack() {
            v.push("the file covers every tensor: it can be packed".into());
        }
        v.push(match &self.gate {
            Some(g) => format!("parity gate of this file (on its own tiny test model, not this checkpoint): {} ({})", g["result"].as_str().unwrap_or("?"), g["date"].as_str().unwrap_or("")),
            None => "parity gate of this file: not run for this model type".into(),
        });
        v
    }
}

pub fn report(p: &Paths, ck: &Path) -> Result<Report> {
    let cfg: J = serde_json::from_slice(&std::fs::read(ck.join("config.json")).with_context(|| format!("{}: no config.json", ck.display()))?)?;
    let mt = model_type(&cfg);
    let mut r = Report { model_type: mt.clone(), native: crate::hub::kind_of(&cfg).1, draft: crate::hub::draft_note(&cfg), ..Default::default() };
    if r.draft.is_some() {
        r.native = None;
        return Ok(r);
    }
    if r.native.is_some() {
        return Ok(r);
    }
    let Some(af) = for_model_type(p, &mt) else { return Ok(r) };
    r.arch = Some(af.path.clone());
    r.arch_name = Some(af.arch.name.clone());
    r.gate = gate_record(p, &af, &mt);
    let ckp = cube_pack::safetensors::Checkpoint::open(ck)?;
    let names: Vec<String> = ckp.tensors.keys().cloned().collect();
    let shape = |n: &str| ckp.tensors.get(n).map(|t| t.shape.clone());
    match cube_pack::graph::check_with_shapes(&af.arch, &names, &ckp.config, &shape) {
        Ok((u, m)) => {
            r.unused = u;
            r.missing = m;
        }
        Err(e) => r.error = Some(format!("{e:#}")),
    }
    Ok(r)
}

fn gates_file(p: &Paths) -> PathBuf {
    p.data.join("adapter_gates.json")
}

pub fn gate_record(p: &Paths, af: &ArchFile, mt: &str) -> Option<J> {
    let g: J = std::fs::read(gates_file(p)).ok().and_then(|b| serde_json::from_slice(&b).ok())?;
    g.get(format!("{}|{}|{mt}", af.arch.name, af.hash())).cloned()
}

/// The venv's Python (`.venv` in the harness folder), or CUBE_ADAPTER_PY.
pub fn venv_python(p: &Paths) -> Option<PathBuf> {
    if let Ok(x) = std::env::var("CUBE_ADAPTER_PY") {
        return Some(PathBuf::from(x));
    }
    [p.root.join(".venv").join("Scripts").join("python.exe"), p.root.join(".venv").join("bin").join("python")].into_iter().find(|x| x.exists())
}

/// `cube` next to the running executable (the app and the CLI share target\release)
pub fn cube_exe() -> PathBuf {
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_default();
    dir.join(if cfg!(windows) { "cube.exe" } else { "cube" })
}

/// The parity gate for an architecture file and model type: a tiny random model (with `config`'s settings when given,
/// e.g. the checkpoint's own config.json), packed with the file, against transformers. Records and returns PASS.
pub fn run_gate(p: &Paths, af: &ArchFile, mt: &str, config: Option<&Path>, log: &mut dyn FnMut(String)) -> Result<bool> {
    let py = venv_python(p).context("no Python venv for the gate: run scripts\\adapter\\venv_setup.bat (installs transformers + torch into .venv)")?;
    let script = p.root.join("tools").join("adapter").join("check_arch.py");
    if !script.exists() {
        bail!("{} is missing", script.display());
    }
    let work = p.data.join("adapter_gate");
    std::fs::create_dir_all(&work)?;
    let mut cmd = std::process::Command::new(&py);
    cmd.arg(&script).arg(cube_exe()).arg(mt).arg(&af.path).arg(&work);
    if let Some(c) = config {
        cmd.arg("--from").arg(c);
    }
    cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    log(format!("parity gate: {} for {mt} ({}), Python {}", af.arch.name, af.path.display(), py.display()));
    let out = cmd.output().with_context(|| format!("running {}", py.display()))?;
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    for l in text.lines().filter(|l| !l.contains("Warning") && !l.trim().is_empty()) {
        log(format!("  {l}"));
    }
    let pass = out.status.success() && text.contains("PASS");
    let result = if pass {
        "PASS"
    } else if text.contains(": ERROR") {
        "ERROR"
    } else {
        "FAIL"
    };
    let f = gates_file(p);
    let mut g: J = std::fs::read(&f).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!({}));
    g[format!("{}|{}|{mt}", af.arch.name, af.hash())] = json!({
        "result": result,
        "date": chrono::Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        "file": af.path.display().to_string(),
        "from_config": config.map(|c| c.display().to_string()),
        "detail": text.lines().filter(|l| l.contains("relL2") || l.contains("greedy") || l.contains("GATE") || l.contains("mismatches")).collect::<Vec<_>>().join(" | "),
    });
    std::fs::create_dir_all(f.parent().unwrap())?;
    std::fs::write(&f, serde_json::to_vec_pretty(&g)?)?;
    log(format!("parity gate {result} - kept in {}", f.display()));
    Ok(pass)
}
