//! Storage optimizer for cube files (the app's Optimizer tab).
//!
//! The optimizer itself is the Python tool set in `tools/storage_optimizer` (dimensional step ladder for text cubes:
//! S1 minified, S4 compact, S5 folder bundle; every step gated on the real Hermes reader and an exact inverse). This
//! module only configures and runs it: paths go to the scripts through `CUBE_OPT_*` env vars, output lines stream to
//! a log, and `optimizer_status.py --json` is parsed into [`Status`]. Nothing runs while `optimizer_enabled` is off.
//!
//! Exit codes of every script: 0 ok, 1 a gate failed, 2 refused by policy, 3 error.

use crate::paths::{Config, Paths};
use anyhow::{bail, Context, Result};
use serde_json::Value as J;
use std::io::BufRead;
use std::path::{Path, PathBuf};

pub const LOG_FILE: &str = "optimizer_log.txt";

/// The optimizer's settings, read from `harness_config.json` with defaults for missing keys.
#[derive(Clone, Debug, PartialEq)]
pub struct OptConfig {
    pub enabled: bool,
    /// folder holding the scripts (default `tools/storage_optimizer` in the harness folder)
    pub dir: PathBuf,
    /// Python interpreter ("python" from PATH when empty)
    pub python: String,
    /// plans, manifest, backups (default `data/optimizer`)
    pub state: PathBuf,
    /// folders scanned for cubes (empty: the scripts' own defaults)
    pub roots: Vec<PathBuf>,
    pub cte_dir: Option<PathBuf>,
    pub hermes_skills: Option<PathBuf>,
    pub cubes: Option<PathBuf>,
    /// hermes | cte | any
    pub compat: String,
    pub min_gain: f64,
    pub plan_on_open: bool,
}

fn opt_path(p: &Paths, c: &Config, k: &str) -> Option<PathBuf> {
    let s = c.str(k);
    let s = s.trim();
    if s.is_empty() {
        None
    } else {
        Some(p.absolute(s))
    }
}

impl OptConfig {
    pub fn from(p: &Paths, c: &Config) -> OptConfig {
        let compat = c.str("optimizer_compat");
        let roots = match c.get("optimizer_roots") {
            J::Array(a) => a.iter().filter_map(|x| x.as_str()).filter(|s| !s.trim().is_empty()).map(|s| p.absolute(s.trim())).collect(),
            J::String(s) => s.split(';').filter(|x| !x.trim().is_empty()).map(|x| p.absolute(x.trim())).collect(),
            _ => Vec::new(),
        };
        OptConfig {
            enabled: c.bool("optimizer_enabled"),
            dir: opt_path(p, c, "optimizer_dir").unwrap_or_else(|| p.root.join("tools").join("storage_optimizer")),
            python: Some(c.str("optimizer_python")).filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "python".into()),
            state: opt_path(p, c, "optimizer_state").unwrap_or_else(|| p.data.join("optimizer")),
            roots,
            cte_dir: opt_path(p, c, "optimizer_cte_dir"),
            hermes_skills: opt_path(p, c, "optimizer_hermes_skills"),
            cubes: opt_path(p, c, "optimizer_cubes"),
            compat: if ["hermes", "cte", "any"].contains(&compat.as_str()) { compat } else { "hermes".into() },
            min_gain: if c.get("optimizer_min_gain").is_null() { 0.10 } else { c.f64("optimizer_min_gain").clamp(0.0, 0.99) },
            plan_on_open: c.bool("optimizer_plan_on_open"),
        }
    }

    /// The `CUBE_OPT_*` variables the scripts read (unset ones fall back to the scripts' defaults).
    pub fn env(&self) -> Vec<(String, String)> {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let mut e = vec![("CUBE_OPT_STATE".to_string(), self.state.display().to_string())];
        if !self.roots.is_empty() {
            e.push(("CUBE_OPT_ROOTS".into(), self.roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(sep)));
        }
        for (k, v) in [("CUBE_OPT_CTE_DIR", &self.cte_dir), ("CUBE_OPT_HERMES_SKILLS", &self.hermes_skills), ("CUBE_OPT_CUBES", &self.cubes)] {
            if let Some(v) = v {
                e.push((k.into(), v.display().to_string()));
            }
        }
        e.push(("PY".into(), self.python.clone())); // the bat files use %PY% when it is set
        e.push(("PYTHONIOENCODING".into(), "utf-8".into()));
        e.push(("CUBE_NOPAUSE".into(), "1".into()));
        e
    }

    /// Problems that stop every action (missing scripts folder etc.).
    pub fn problems(&self) -> Vec<String> {
        let mut v = Vec::new();
        if !self.dir.join("optimizer_status.py").exists() {
            v.push(format!("no optimizer scripts in {}", self.dir.display()));
        }
        for r in &self.roots {
            if !r.is_dir() {
                v.push(format!("scan folder not found: {}", r.display()));
            }
        }
        v
    }
}

/// One thing the tab can ask the optimizer to do.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// `optimizer_status.py --json` (read-only, file reads only)
    Status,
    /// plan every scan folder: trial-encode candidate steps, write optimizer_plan.json (read-only on cubes)
    Plan,
    /// S1 (Hermes-readable minified cubes): dry run / apply / revert to the original bytes
    MigrateDry,
    MigrateApply,
    MigrateRevert,
    /// S5 (one bundle per folder + a stub per cube): dry run / apply (or rebundle) / revert
    BundleDry(PathBuf),
    BundleApply(PathBuf),
    BundleRevert(PathBuf),
    /// folders of .skill files (bundle_folders.py): move to (src, new path), delete into the backups, merge (src, into),
    /// write each cube's text as a harness skill (folder, skills dir), remove the skills this wrote (skills dir)
    FolderMove(PathBuf, PathBuf),
    FolderDelete(PathBuf),
    FolderMerge(PathBuf, PathBuf),
    SkillsFromFolder(PathBuf, PathBuf),
    SkillsRemove(PathBuf),
    /// Skill compressor tab: copy the .skill files listed in a file (one path per line; folders searched) into a
    /// folder, compress each copy, optionally bundle the folder; apply = write (else measure only)
    Compress { list: PathBuf, dest: PathBuf, bundle: bool, apply: bool },
    /// audit every migrated cube against the manifest
    Audit,
    /// all regression suites on temp copies of the originals (Windows: run_tests.bat)
    Tests,
}

impl Action {
    pub fn label(&self) -> String {
        match self {
            Action::Status => "status".into(),
            Action::Plan => "plan".into(),
            Action::MigrateDry => "minify skill cubes (dry run)".into(),
            Action::MigrateApply => "minify skill cubes".into(),
            Action::MigrateRevert => "un-minify skill cubes".into(),
            Action::BundleDry(d) => format!("bundle {} (dry run)", d.display()),
            Action::BundleApply(d) => format!("bundle {}", d.display()),
            Action::BundleRevert(d) => format!("unbundle {}", d.display()),
            Action::FolderMove(a, b) => format!("move {} to {}", a.display(), b.display()),
            Action::FolderDelete(d) => format!("delete {} (into the backups)", d.display()),
            Action::FolderMerge(a, b) => format!("merge {} into {}", a.display(), b.display()),
            Action::SkillsFromFolder(d, _) => format!("harness skills from {}", d.display()),
            Action::SkillsRemove(_) => "remove the optimizer's harness skills".into(),
            Action::Compress { dest, apply, .. } => format!("compress into {}{}", dest.display(), if *apply { "" } else { " (dry run)" }),
            Action::Audit => "audit".into(),
            Action::Tests => "tests".into(),
        }
    }

    /// Writes cube files (needs a confirmation in the UI).
    pub fn writes(&self) -> bool {
        matches!(
            self,
            Action::MigrateApply
                | Action::MigrateRevert
                | Action::BundleApply(_)
                | Action::BundleRevert(_)
                | Action::FolderMove(..)
                | Action::FolderDelete(_)
                | Action::FolderMerge(..)
                | Action::SkillsFromFolder(..)
                | Action::SkillsRemove(_)
                | Action::Compress { apply: true, .. }
        )
    }

    /// (program, args) relative to the scripts folder.
    pub fn command(&self, o: &OptConfig) -> (String, Vec<String>) {
        let py = |a: &[&str]| (o.python.clone(), a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let gain = format!("{:.4}", o.min_gain);
        match self {
            Action::Status => py(&["optimizer_status.py", "--json"]),
            Action::Plan => py(&["storage_optimizer.py", "--compat", &o.compat, "--min-gain", &gain]),
            Action::MigrateDry => py(&["cube_translate.py", "--to", "ccs_v1_min", "--compat", &o.compat]),
            Action::MigrateApply => py(&["cube_translate.py", "--to", "ccs_v1_min", "--compat", &o.compat, "--apply"]),
            Action::MigrateRevert => py(&["cube_translate.py", "--to", "ccs_v1", "--apply"]),
            Action::BundleDry(d) => py(&["cube_bundle.py", &d.display().to_string()]),
            Action::BundleApply(d) => py(&["cube_bundle.py", &d.display().to_string(), "--apply"]),
            Action::BundleRevert(d) => py(&["cube_bundle.py", &d.display().to_string(), "--revert"]),
            Action::FolderMove(a, b) => py(&["bundle_folders.py", "move", &a.display().to_string(), "--to", &b.display().to_string(), "--apply"]),
            Action::FolderDelete(d) => py(&["bundle_folders.py", "delete", &d.display().to_string(), "--apply"]),
            Action::FolderMerge(a, b) => py(&["bundle_folders.py", "merge", &a.display().to_string(), "--into", &b.display().to_string(), "--apply"]),
            Action::SkillsFromFolder(d, k) => py(&["bundle_folders.py", "skills", &d.display().to_string(), "--skills", &k.display().to_string(), "--apply"]),
            Action::SkillsRemove(k) => py(&["bundle_folders.py", "unskills", "--skills", &k.display().to_string(), "--apply"]),
            Action::Compress { list, dest, bundle, apply } => {
                let mut v = vec!["compress_into.py".to_string(), "--list".into(), list.display().to_string(), "--dest".into(), dest.display().to_string()];
                if *bundle {
                    v.push("--bundle".into());
                }
                if *apply {
                    v.push("--apply".into());
                }
                (o.python.clone(), v)
            }
            Action::Audit => py(&["verify_applied.py"]),
            Action::Tests => ("cmd.exe".into(), vec!["/D".into(), "/C".into(), "run_tests.bat".into()]),
        }
    }
}

/// How a run ended (the scripts' exit codes).
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Ok,
    GateFailed,
    Refused,
    Error(i32),
}

impl Outcome {
    pub fn from_code(c: Option<i32>) -> Outcome {
        match c {
            Some(0) => Outcome::Ok,
            Some(1) => Outcome::GateFailed,
            Some(2) => Outcome::Refused,
            Some(x) => Outcome::Error(x),
            None => Outcome::Error(-1),
        }
    }
    pub fn text(&self) -> String {
        match self {
            Outcome::Ok => "done".into(),
            Outcome::GateFailed => "a gate failed - nothing unsafe was written".into(),
            Outcome::Refused => "refused by policy - nothing was written".into(),
            Outcome::Error(c) => format!("error (exit {c})"),
        }
    }
}

/// Run one action in the scripts folder: every output line goes to `log` and to data/logs/optimizer_log.txt.
/// Returns (outcome, full stdout).
pub fn run(p: &Paths, o: &OptConfig, a: &Action, log: &mut dyn FnMut(String)) -> Result<(Outcome, String)> {
    if !o.enabled {
        bail!("the storage optimizer is disabled (Optimizer tab)");
    }
    if let Some(e) = o.problems().into_iter().next() {
        bail!("{e}");
    }
    if *a == Action::Tests && !cfg!(windows) {
        bail!("the test suites run on Windows (run_tests.bat)");
    }
    std::fs::create_dir_all(&o.state).ok();
    std::fs::create_dir_all(p.logs()).ok();
    let (prog, args) = a.command(o);
    let mut c = std::process::Command::new(&prog);
    c.args(&args).current_dir(&o.dir).envs(o.env());
    c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(p.logs().join(LOG_FILE)).ok();
    let quiet = *a == Action::Status; // the tab refreshes status often: keep it out of the log
    let mut out_line = |s: String, log: &mut dyn FnMut(String)| {
        if quiet {
            return;
        }
        if let Some(f) = file.as_mut() {
            let _ = std::io::Write::write_all(f, format!("{s}\n").as_bytes());
        }
        log(s);
    };
    out_line(format!("> {} {} ({})", prog, args.join(" "), crate::local_time(std::time::SystemTime::now())), log);
    let mut ch = c.spawn().with_context(|| format!("cannot run {prog} in {}", o.dir.display()))?;
    let err = ch.stderr.take().map(|e| {
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = std::io::Read::read_to_string(&mut std::io::BufReader::new(e), &mut s);
            s
        })
    });
    let mut all = String::new();
    if let Some(out) = ch.stdout.take() {
        let mut r = std::io::BufReader::new(out);
        let mut line = Vec::new();
        while r.read_until(b'\n', &mut line).map_or(false, |n| n > 0) {
            let s = String::from_utf8_lossy(&line).trim_end().to_string();
            line.clear();
            all.push_str(&s);
            all.push('\n');
            out_line(s, log);
        }
    }
    let st = ch.wait()?;
    let etext = err.and_then(|h| h.join().ok()).unwrap_or_default();
    for l in etext.lines().filter(|_| !etext.trim().is_empty()) {
        out_line(format!("! {l}"), log);
    }
    // argparse exits 2 on bad arguments, the same code as "refused by policy": that is an error, not a refusal
    let bad_args = st.code() == Some(2) && etext.contains("error: argument");
    let oc = if bad_args { Outcome::Error(2) } else { Outcome::from_code(st.code()) };
    out_line(format!("= {}: {}", a.label(), oc.text()), log);
    Ok((oc, all))
}

/// `optimizer_status.py --json`, parsed.
pub fn status(p: &Paths, o: &OptConfig) -> Result<Status> {
    let (oc, out) = run(p, o, &Action::Status, &mut |_| {})?;
    if oc != Outcome::Ok {
        bail!("status: {}", oc.text());
    }
    Status::parse(&out)
}

// ------------------------------------------------------------------ status (optimizer_status.py --json, schema v1)

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Status {
    pub version: i64,
    pub ok: bool,
    pub generated: String,
    pub paths: StatusPaths,
    pub checks: Checks,
    pub plan: Option<Plan>,
    pub manifest: Manifest,
    pub tests: Option<Tests>,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct StatusPaths {
    pub python: String,
    pub python_version: String,
    pub scripts: String,
    pub state: String,
    pub roots: Vec<String>,
    pub cte_dir: String,
    pub hermes_skills: String,
    pub cubes: String,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Checks {
    pub cte_found: bool,
    pub hermes: Hermes,
    pub roots_found: Vec<bool>,
}

/// What the installed Hermes cube_context_store can read (decides which steps are safe).
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Hermes {
    pub found: bool,
    pub reads_s4: bool,
    pub reads_s5: bool,
    pub restore_snapshot: bool,
    pub integrity_error: bool,
    pub import_error: bool,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Plan {
    pub generated: String,
    pub policy: String,
    pub min_gain: f64,
    pub files: u64,
    pub status_counts: std::collections::BTreeMap<String, u64>,
    pub step_counts: std::collections::BTreeMap<String, u64>,
    pub disk_bytes: u64,
    pub planned_bytes: u64,
    pub collection: Vec<Folder>,
    pub quarantine: Vec<Quarantined>,
    pub next_steps: Vec<String>,
}

/// One folder at the collection level (S5): BUNDLED (up to date or needing a rebundle) or CANDIDATE.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Folder {
    pub folder: String,
    pub state: String,
    pub members: u64,
    pub now_bytes: u64,
    pub s5_bytes: u64,
    pub action: String,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Quarantined {
    pub file: String,
    pub path: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Manifest {
    pub entries: u64,
    pub paths: u64,
    pub latest_step: std::collections::BTreeMap<String, u64>,
    pub last_applied: Option<String>,
    pub bundles: Vec<Bundle>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Bundle {
    pub path: String,
    pub exists: bool,
    pub bytes: u64,
    pub modified: Option<String>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Tests {
    pub ran: Option<String>,
    pub pass: bool,
    pub lines: Vec<String>,
}

impl Status {
    /// The last line of `out` that is a JSON object (anything printed before it is ignored).
    pub fn parse(out: &str) -> Result<Status> {
        let line = out.lines().rev().map(str::trim).find(|l| l.starts_with('{')).context("no JSON in the status output")?;
        let s: Status = serde_json::from_str(line).context("status JSON")?;
        if s.version != 1 {
            bail!("status schema version {} (this build reads 1)", s.version);
        }
        Ok(s)
    }

    /// Folders that need a bundle step now (candidates, or bundled folders with new cubes).
    pub fn pending_folders(&self) -> Vec<&Folder> {
        self.plan.as_ref().map_or(Vec::new(), |p| {
            p.collection.iter().filter(|f| f.state == "CANDIDATE" || (f.state == "BUNDLED" && f.action != "up to date")).collect()
        })
    }
}

/// "1.4 MB", "56.8 KB", "512 B".
pub fn human_bytes(b: u64) -> String {
    match b {
        b if b >= 1 << 30 => format!("{:.2} GB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.2} MB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.1} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

/// Is `d` a folder the bundle step may be pointed at (exists, not the scripts or state folder)?
pub fn bundle_target_ok(o: &OptConfig, d: &Path) -> std::result::Result<(), String> {
    if !d.is_dir() {
        return Err(format!("not a folder: {}", d.display()));
    }
    let c = crate::paths::canon(d);
    if c == crate::paths::canon(&o.dir) || c == crate::paths::canon(&o.state) {
        return Err("that is the optimizer's own folder".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A temp folder removed on drop (no extra dependency).
    struct Tmp(PathBuf);
    impl Tmp {
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn setup() -> (Tmp, Paths, Config) {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("cube_opt_test_{}_{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
        std::fs::create_dir_all(&d).unwrap();
        let p = Paths::at(d.clone());
        (Tmp(d), p, Config(crate::paths::defaults()))
    }

    const SAMPLE: &str = r#"{"version": 1, "ok": true, "generated": "2026-11-28 11:32:10",
      "paths": {"python": "C:\\py\\python.exe", "python_version": "3.10.0rc2", "scripts": "S", "state": "T",
                "roots": ["A", "B"], "cte_dir": "C", "hermes_skills": "H", "cubes": "K"},
      "checks": {"cte_found": true, "hermes": {"found": true, "reads_s4": true, "reads_s5": true,
                 "restore_snapshot": true, "integrity_error": true}, "roots_found": [true, false]},
      "plan": {"generated": "2026-11-28 11:32:00", "policy": "cte", "min_gain": 0.1, "files": 56,
               "status_counts": {"BUNDLED": 43, "PLAN": 7, "QUARANTINE": 3}, "step_counts": {"bundle_s5": 43},
               "disk_bytes": 3274003, "planned_bytes": 190444,
               "collection": [{"folder": "X\\compressed_skills", "state": "CANDIDATE", "members": 6, "now_bytes": 66660,
                               "s5_bytes": 9294, "action": "bundle.bat apply"},
                              {"folder": "X\\cubes", "state": "BUNDLED", "members": 43, "now_bytes": 56780,
                               "s5_bytes": 56780, "action": "up to date"},
                              {"folder": "Y\\cubes2", "state": "BUNDLED", "members": 9, "now_bytes": 1000,
                               "s5_bytes": 900, "action": "2 new files -> bundle.bat apply (rebundle)"}],
               "quarantine": [{"file": "polykv_shared_pool.skill", "path": "P", "reason": "current hash mismatch"}],
               "next_steps": ["ccs_v1 -> text_compact_v3"], "unknown_future_key": 1},
      "manifest": {"path": "M", "entries": 80, "paths": 43, "latest_step": {"bundle_s5": 43},
                   "last_applied": "20261128_111755", "bundles": [{"path": "X\\cubes\\_bundle.cvb", "exists": true,
                   "bytes": 44995, "modified": "2026-11-28 11:17:55"}]},
      "tests": {"log": "L", "ran": "2026-11-28 11:32:54", "lines": ["RESULT: 28/28 checks pass"], "pass": true},
      "errors": []}"#;

    #[test]
    fn defaults_are_off_and_inside_the_harness() {
        let (_t, p, c) = setup();
        let o = OptConfig::from(&p, &c);
        assert!(!o.enabled);
        assert_eq!(o.dir, p.root.join("tools").join("storage_optimizer"));
        assert_eq!(o.state, p.data.join("optimizer"));
        assert_eq!((o.python.as_str(), o.compat.as_str(), o.min_gain), ("python", "hermes", 0.10));
        assert!(o.roots.is_empty() && o.cte_dir.is_none() && o.hermes_skills.is_none() && o.cubes.is_none() && !o.plan_on_open);
    }

    #[test]
    fn overrides_and_bad_values() {
        let (_t, p, mut c) = setup();
        c.set("optimizer_enabled", json!(true));
        c.set("optimizer_dir", json!("tools/opt"));
        c.set("optimizer_compat", json!("bogus"));
        c.set("optimizer_min_gain", json!(5.0));
        c.set("optimizer_roots", json!(["r1", " ", "r2"]));
        c.set("optimizer_hermes_skills", json!("H"));
        let o = OptConfig::from(&p, &c);
        assert!(o.enabled);
        assert_eq!(o.dir, p.root.join("tools/opt"));
        assert_eq!(o.compat, "hermes");
        assert_eq!(o.min_gain, 0.99);
        assert_eq!(o.roots, vec![p.root.join("r1"), p.root.join("r2")]);
        c.set("optimizer_roots", json!("r1; r3"));
        c.set("optimizer_min_gain", json!(0.0));
        c.set("optimizer_compat", json!("cte"));
        let o = OptConfig::from(&p, &c);
        assert_eq!(o.roots, vec![p.root.join("r1"), p.root.join("r3")]);
        assert_eq!((o.min_gain, o.compat.as_str()), (0.0, "cte"));
    }

    #[test]
    fn env_passes_only_what_is_set() {
        let (_t, p, mut c) = setup();
        let o = OptConfig::from(&p, &c);
        let e = o.env();
        let has = |k: &str| e.iter().any(|(a, _)| a == k);
        assert!(has("CUBE_OPT_STATE") && has("PY") && has("CUBE_NOPAUSE") && !has("CUBE_OPT_ROOTS") && !has("CUBE_OPT_CTE_DIR"));
        c.set("optimizer_roots", json!(["a", "b"]));
        c.set("optimizer_cubes", json!("k"));
        let e = OptConfig::from(&p, &c).env();
        let roots = e.iter().find(|(a, _)| a == "CUBE_OPT_ROOTS").unwrap().1.clone();
        assert_eq!(roots.matches(if cfg!(windows) { ';' } else { ':' }).count(), 1);
        assert!(e.iter().any(|(a, v)| a == "CUBE_OPT_CUBES" && v.ends_with('k')));
    }

    #[test]
    fn commands_and_write_guards() {
        let (_t, p, mut c) = setup();
        c.set("optimizer_compat", json!("cte"));
        c.set("optimizer_min_gain", json!(0.25));
        let o = OptConfig::from(&p, &c);
        let args = |a: Action| a.command(&o).1.join(" ");
        assert_eq!(args(Action::Status), "optimizer_status.py --json");
        assert_eq!(args(Action::Plan), "storage_optimizer.py --compat cte --min-gain 0.2500");
        assert_eq!(args(Action::MigrateDry), "cube_translate.py --to ccs_v1_min --compat cte");
        assert_eq!(args(Action::MigrateApply), "cube_translate.py --to ccs_v1_min --compat cte --apply");
        assert_eq!(args(Action::MigrateRevert), "cube_translate.py --to ccs_v1 --apply");
        let d = PathBuf::from("F");
        assert_eq!(args(Action::BundleDry(d.clone())), "cube_bundle.py F");
        assert_eq!(args(Action::BundleApply(d.clone())), "cube_bundle.py F --apply");
        assert_eq!(args(Action::BundleRevert(d.clone())), "cube_bundle.py F --revert");
        assert_eq!(Action::Tests.command(&o).1, vec!["/D", "/C", "run_tests.bat"]);
        let writes: Vec<bool> = [Action::Status, Action::Plan, Action::MigrateDry, Action::MigrateApply, Action::MigrateRevert,
            Action::BundleDry(d.clone()), Action::BundleApply(d.clone()), Action::BundleRevert(d), Action::Audit, Action::Tests]
            .iter().map(Action::writes).collect();
        assert_eq!(writes, [false, false, false, true, true, false, true, true, false, false]);
    }

    #[test]
    fn outcomes() {
        assert_eq!(Outcome::from_code(Some(0)), Outcome::Ok);
        assert_eq!(Outcome::from_code(Some(1)), Outcome::GateFailed);
        assert_eq!(Outcome::from_code(Some(2)), Outcome::Refused);
        assert_eq!(Outcome::from_code(Some(3)), Outcome::Error(3));
        assert_eq!(Outcome::from_code(None), Outcome::Error(-1));
    }

    #[test]
    fn status_parses_with_noise_and_unknown_keys() {
        let s = Status::parse(&format!("warning: something\n{}\n", SAMPLE.replace('\n', " "))).unwrap();
        assert!(s.ok && s.checks.hermes.reads_s5 && s.checks.cte_found);
        let p = s.plan.as_ref().unwrap();
        assert_eq!((p.files, p.disk_bytes, p.planned_bytes), (56, 3274003, 190444));
        assert_eq!(p.quarantine[0].file, "polykv_shared_pool.skill");
        assert_eq!(s.manifest.bundles[0].bytes, 44995);
        assert!(s.tests.as_ref().unwrap().pass);
        let pend: Vec<&str> = s.pending_folders().iter().map(|f| f.folder.as_str()).collect();
        assert_eq!(pend, vec!["X\\compressed_skills", "Y\\cubes2"]);
    }

    #[test]
    fn status_rejects_bad_output() {
        assert!(Status::parse("no json here").is_err());
        assert!(Status::parse(r#"{"version": 2}"#).is_err());
        let s = Status::parse(r#"{"version": 1, "plan": null, "tests": null}"#).unwrap();
        assert!(s.plan.is_none() && s.pending_folders().is_empty());
    }

    #[test]
    fn disabled_or_missing_scripts_never_run() {
        let (_t, p, mut c) = setup();
        let r = run(&p, &OptConfig::from(&p, &c), &Action::Plan, &mut |_| {});
        assert!(r.unwrap_err().to_string().contains("disabled"));
        c.set("optimizer_enabled", json!(true));
        let r = run(&p, &OptConfig::from(&p, &c), &Action::Plan, &mut |_| {});
        assert!(r.unwrap_err().to_string().contains("no optimizer scripts"));
    }

    #[test]
    fn human_sizes_and_bundle_targets() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(56780), "55.4 KB");
        assert_eq!(human_bytes(4_515_963), "4.31 MB");
        let (t, p, mut c) = setup();
        c.set("optimizer_enabled", json!(true));
        let o = OptConfig::from(&p, &c);
        std::fs::create_dir_all(&o.state).unwrap();
        assert!(bundle_target_ok(&o, &o.state).is_err());
        assert!(bundle_target_ok(&o, &t.path().join("missing")).is_err());
        assert!(bundle_target_ok(&o, t.path()).is_ok());
    }

    /// A real subprocess: fake scripts print status JSON / exit with the refusal code.
    #[cfg(unix)]
    #[test]
    fn runs_scripts_and_maps_exit_codes() {
        if std::process::Command::new("python3").arg("--version").output().is_err() {
            return;
        }
        let (_t, p, mut c) = setup();
        let dir = p.root.join("tools").join("storage_optimizer");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("optimizer_status.py"),
            format!("import os\nassert os.environ['CUBE_NOPAUSE'] == '1'\nprint('noise')\nprint({:?})\n", SAMPLE.replace('\n', " "))).unwrap();
        std::fs::write(dir.join("cube_translate.py"), "import sys\nprint('REFUSED: test')\nsys.exit(2)\n").unwrap();
        c.set("optimizer_enabled", json!(true));
        c.set("optimizer_python", json!("python3"));
        let o = OptConfig::from(&p, &c);
        let s = status(&p, &o).unwrap();
        assert_eq!(s.plan.unwrap().files, 56);
        let mut lines = Vec::new();
        let (oc, _) = run(&p, &o, &Action::MigrateApply, &mut |l| lines.push(l)).unwrap();
        assert_eq!(oc, Outcome::Refused);
        assert!(lines.iter().any(|l| l == "REFUSED: test"));
        let log = std::fs::read_to_string(p.logs().join(LOG_FILE)).unwrap();
        assert!(log.contains("REFUSED: test") && !log.contains("optimizer_status.py"), "status runs stay out of the log");
    }
}
