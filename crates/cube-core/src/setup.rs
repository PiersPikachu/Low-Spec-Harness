//! First-time setup: make the harness conform to the folder it sits in. For a fresh clone (no data folder yet) and for a
//! harness folder that was moved or copied to another place or machine. Nothing outside the harness folder is written.
//!
//! 1. creates the data folders (vaults, skills, logs, skill_cubes, optimizer, ...)
//! 2. a config written at another place (key `harness_root`): every setting under the old harness folder is moved to
//!    the same place under this one
//! 3. settings that point at folders or files that do not exist here are reset to their defaults (model folders,
//!    download folder, optimizer folders, Python, the selected model and draft, a patch file)
//! 4. the optimizer scans the harness's own data/skill_cubes when no scan folder is left; a Python is looked for
//!    (the harness .venv, `python`, the `py` launcher)
//! 5. records `harness_root` so the next move is recognised

use crate::paths::{canon, defaults, resolve_vault, Config, Paths};
use serde_json::{json, Value as J};
use std::path::Path;

/// When `s` is `old` or inside it: the length of the `old` part of `s` (Windows: case and / vs \\ ignored).
fn same_prefix(s: &str, old: &str) -> Option<usize> {
    let norm = |x: &str| if cfg!(windows) { x.replace('/', "\\").to_lowercase() } else { x.to_string() };
    let (a, b) = (norm(s), norm(old));
    let b = b.trim_end_matches(['\\', '/']);
    (a.starts_with(b) && (a.len() == b.len() || a[b.len()..].starts_with(['\\', '/']))).then_some(b.len())
}

/// Replace a leading `old` folder with `new` in every string of `v`. -> number of strings changed
fn rebase(v: &mut J, old: &str, new: &Path) -> usize {
    match v {
        J::String(s) => {
            let t = s.trim_start_matches(r"\\?\").to_string();
            if let Some(n) = same_prefix(&t, old) {
                let mut q = new.to_path_buf();
                for part in t[n..].split(['\\', '/']).filter(|x| !x.is_empty()) {
                    q.push(part);
                }
                *s = q.display().to_string();
                1
            } else {
                0
            }
        }
        J::Array(a) => a.iter_mut().map(|x| rebase(x, old, new)).sum(),
        J::Object(o) => o.values_mut().map(|x| rebase(x, old, new)).sum(),
        _ => 0,
    }
}

fn exists(p: &Paths, s: &str) -> bool {
    !s.trim().is_empty() && p.absolute(s.trim()).exists()
}

/// A Python the optimizer can run with: the harness .venv, else `python`, else the `py` launcher. None: no Python.
pub fn find_python(p: &Paths) -> Option<String> {
    let venv = if cfg!(windows) { p.root.join(".venv").join("Scripts").join("python.exe") } else { p.root.join(".venv").join("bin").join("python") };
    if venv.exists() {
        return Some(venv.display().to_string());
    }
    for c in ["python", "python3", "py"] {
        let ok = std::process::Command::new(c)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_or(false, |s| s.success());
        if ok {
            return Some(c.to_string());
        }
    }
    None
}

/// Run the setup. -> what it did, one line per change (the config is saved when anything changed).
pub fn first_time(p: &Paths) -> std::io::Result<Vec<String>> {
    let mut out = Vec::new();
    let fresh = !p.config().exists();
    p.ensure_dirs();
    for d in [p.data.join("skill_cubes"), p.data.join("optimizer"), p.data.join("kv_cache")] {
        std::fs::create_dir_all(d)?;
    }
    out.push(format!("harness folder: {}", p.root.display()));
    out.push(format!("data folders ready in {}", p.data.display()));
    let mut c = Config::load(p);
    let here = canon(&p.root);

    // 2. moved / copied from another place
    let old = c.str("harness_root");
    let moved = !old.trim().is_empty() && same_prefix(&here.display().to_string(), &old).is_none();
    if moved {
        let mut m = J::Object(c.0.clone());
        let n = rebase(&mut m, &old, &here);
        if let J::Object(o) = m {
            c.0 = o;
        }
        out.push(format!("moved from {old}: {n} setting(s) now point inside {}", here.display()));
    }

    // 3. settings that point at nothing here - only for a folder that moved or a fresh clone: an existing install that
    //    just has no harness_root yet is only recorded (a drive that is unplugged right now must not lose its settings)
    let check = fresh || moved;
    let d = defaults();
    let reset = |c: &mut Config, out: &mut Vec<String>, k: &str, why: String| {
        match d.get(k) {
            Some(v) => c.set(k, v.clone()),
            None => {
                c.0.remove(k);
            }
        }
        out.push(format!("reset {k}: {why}"));
    };
    if !check {
        out.push("existing settings kept as they are; this folder is now recorded as the harness folder".into());
    }
    if let (true, J::Array(md)) = (check, c.get("model_dirs").clone()) {
        let keep: Vec<J> = md
            .iter()
            .filter(|e| {
                let s = e.get("path").and_then(|x| x.as_str()).or_else(|| e.as_str()).unwrap_or("");
                exists(p, s.trim_start_matches(r"\\?\"))
            })
            .cloned()
            .collect();
        if keep.len() != md.len() {
            let gone = md.len() - keep.len();
            c.set("model_dirs", J::Array(keep));
            out.push(format!("model folders: {gone} that do not exist here removed (models go to {})", p.vaults().display()));
        }
    }
    for k in ["hub_download_dir", "optimizer_state", "optimizer_dir", "optimizer_cte_dir", "optimizer_hermes_skills", "optimizer_cubes", "patch"] {
        let s = c.str(k);
        if check && !s.trim().is_empty() && !exists(p, &s) {
            reset(&mut c, &mut out, k, format!("{s} does not exist here"));
        }
    }
    for k in ["optimizer_roots", "optimizer_s5_hidden"] {
        if let (true, J::Array(a)) = (check, c.get(k).clone()) {
            let keep: Vec<J> = a.iter().filter(|x| x.as_str().map_or(false, |s| exists(p, s))).cloned().collect();
            if keep.len() != a.len() {
                out.push(format!("{k}: {} folder(s) that do not exist here removed", a.len() - keep.len()));
                c.set(k, J::Array(keep));
            }
        }
    }
    let py = c.str("optimizer_python");
    let bare = !py.contains(['\\', '/']);
    if check && !py.trim().is_empty() && !bare && !Path::new(py.trim()).exists() {
        reset(&mut c, &mut out, "optimizer_python", format!("{py} does not exist here"));
    }
    let v = c.str("vault");
    if check && !v.trim().is_empty() && resolve_vault(p, &c, &v).is_err() {
        reset(&mut c, &mut out, "vault", format!("model {v} is not on this machine"));
    }
    let dr = c.str("draft");
    if check && !["", "auto", "none"].contains(&dr.trim()) && resolve_vault(p, &c, &dr).is_err() {
        c.set("draft", json!("auto"));
        out.push(format!("draft: {dr} is not on this machine, back to auto"));
    }

    // 4. the optimizer's own places
    let roots_empty = match c.get("optimizer_roots") {
        J::Array(a) => a.is_empty(),
        J::String(s) => s.trim().is_empty(),
        _ => true,
    };
    if roots_empty {
        c.set("optimizer_roots", json!([p.rel(&p.data.join("skill_cubes"))]));
        out.push("optimizer scan folder: data\\skill_cubes (add others in the Optimizer tab settings)".into());
    }
    if c.str("optimizer_python").trim().is_empty() {
        match find_python(p) {
            Some(x) => {
                c.set("optimizer_python", json!(x));
                out.push(format!("Python for the optimizer: {x}"));
            }
            None => out.push("no Python found: the optimizer and the Skill compressor need Python 3.10+ (python.org), then run this again".into()),
        }
    }
    if !p.root.join("tools").join("storage_optimizer").join("vendor").join("cube_text_encoder.py").exists() {
        out.push("cube_text_encoder.py not vendored: the compact (S4) step is off; Hermes-readable steps (S1, bundles) work".into());
    }
    if !p.root.join("target").join("release").join(if cfg!(windows) { "cube.exe" } else { "cube" }).exists() {
        out.push("the command-line tool is not built yet: run build.bat once".into());
    }

    // 5. remember where this is
    c.set("harness_root", json!(here.display().to_string()));
    c.save(p)?;
    out.push(if fresh { "first-time setup done: settings saved".into() } else { "setup done: settings saved".into() });
    Ok(out)
}

/// True when the app should offer the setup: no config yet, or the config was written at another place.
pub fn needed(p: &Paths) -> bool {
    if !p.config().exists() {
        return true;
    }
    let c = Config::load(p);
    let old = c.str("harness_root");
    old.trim().is_empty() || same_prefix(&canon(&p.root).display().to_string(), &old).is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn rebase_moves_inside_paths_only() {
        let mut v = json!({"a": "/old/h/data/vaults", "b": ["/old/h/data/skill_cubes", "/models"], "c": "/old/hx/y", "d": 3});
        let n = rebase(&mut v, "/old/h", Path::new("/new/h"));
        assert_eq!(n, 2);
        assert_eq!(v["a"], json!(Path::new("/new/h").join("data").join("vaults").display().to_string()));
        assert_eq!(v["b"][1], json!("/models"));
        assert_eq!(v["c"], json!("/old/hx/y"), "a sibling folder with the same prefix is not inside");
    }

    #[test]
    fn setup_on_a_fresh_and_a_moved_folder() {
        let base = std::env::temp_dir().join(format!("cube_setup_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let a = base.join("a");
        std::fs::create_dir_all(a.join("data")).unwrap();
        let p = Paths::at(a.clone());
        assert!(needed(&p));
        let r = first_time(&p).unwrap();
        assert!(r.iter().any(|l| l.contains("first-time setup done")), "{r:?}");
        assert!(p.data.join("skill_cubes").is_dir() && p.vaults().is_dir());
        assert!(!needed(&p));
        // settings pointing into the folder, then the folder is moved
        let mut c = Config::load(&p);
        c.set("optimizer_state", json!(a.join("data").join("optimizer").display().to_string()));
        c.set("hub_download_dir", json!(base.join("nowhere").display().to_string()));
        c.save(&p).unwrap();
        let b = base.join("b");
        std::fs::rename(&a, &b).unwrap();
        let q = Paths::at(b.clone());
        assert!(needed(&q));
        let r = first_time(&q).unwrap();
        let c = Config::load(&q);
        assert_eq!(PathBuf::from(c.str("optimizer_state")), canon(&b).join("data").join("optimizer"), "{r:?}");
        assert!(c.str("hub_download_dir").is_empty() || c.str("hub_download_dir") == defaults().get("hub_download_dir").map(|x| x.to_string()).unwrap_or_default());
        assert!(r.iter().any(|l| l.contains("moved from")), "{r:?}");
        assert!(!needed(&q));
        // an existing install that never recorded harness_root: settings kept, even ones pointing at nothing right now
        let mut c = Config::load(&q);
        c.0.remove("harness_root");
        c.set("hub_download_dir", json!(base.join("usb_unplugged").display().to_string()));
        c.save(&q).unwrap();
        assert!(needed(&q));
        let r = first_time(&q).unwrap();
        assert_eq!(Config::load(&q).str("hub_download_dir"), base.join("usb_unplugged").display().to_string(), "{r:?}");
        assert!(!needed(&q));
        let _ = std::fs::remove_dir_all(&base);
    }
}
