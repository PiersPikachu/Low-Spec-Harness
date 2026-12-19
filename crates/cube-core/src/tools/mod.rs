//! Tools the model may call: built-in Rust tools (artifact, calculator, clock, read_file, harness_dev) and plugins from
//! data/plugins/*.py (the Python harness's plugin format: NAME, DESCRIPTION, PARAMETERS, run(**args)), run in a Python
//! subprocess so a plugin can never crash or block the harness.

pub mod artifact;
pub mod calc;
pub mod dev;
pub mod external;

use crate::paths::Paths;
use serde_json::{json, Value as J};
use std::sync::Arc;

pub trait Tool: Send + Sync {
    fn name(&self) -> String;
    fn description(&self) -> String;
    fn parameters(&self) -> J;
    fn run(&self, args: &J) -> String;
    /// a plugin that failed to load (shown in the Plugins tab, never offered to the model)
    fn broken(&self) -> Option<String> {
        None
    }
    fn builtin(&self) -> bool {
        true
    }
}

pub const BUILTIN: [&str; 6] = ["artifact", "calculator", "clock", "read_file", "harness_dev", "skill"];

/// Agent Skills on demand (progressive disclosure): the description lists each skill's name and purpose; the model
/// reads a skill's SKILL.md body, then any file it points to (references/, scripts/, assets/), only when it needs them.
pub struct SkillTool(pub std::path::PathBuf, pub Option<Arc<artifact::Artifacts>>);
impl Tool for SkillTool {
    fn name(&self) -> String {
        "skill".into()
    }
    fn description(&self) -> String {
        let sk = crate::skills::load(&self.0);
        let list: Vec<String> = sk.iter().filter(|s| !s.always_on && s.applies_when.is_empty()).map(|s| format!("- {}: {}", s.name, s.description.chars().take(200).collect::<String>())).collect();
        format!(
            "Instructions for specialised tasks. Before doing a task one of these covers, call read with its name and follow what it says; read_file opens a file the skill mentions. Skills:\n{}",
            if list.is_empty() { "(none installed)".to_string() } else { list.join("\n") }
        )
    }
    fn parameters(&self) -> J {
        json!({"type": "object", "properties": {
            "action": {"type": "string", "enum": ["list", "read", "read_file"]},
            "name": {"type": "string", "description": "the skill's name"},
            "path": {"type": "string", "description": "read_file: a file inside the skill's folder, e.g. references/forms.md"}
        }, "required": ["action"]})
    }
    fn run(&self, a: &J) -> String {
        let sk = crate::skills::load(&self.0);
        let name = a["name"].as_str().unwrap_or("").trim().trim_start_matches('/');
        let find = || sk.iter().find(|s| s.name == name);
        match a["action"].as_str().unwrap_or("list") {
            "list" => sk.iter().map(|s| format!("{}: {}", s.name, s.description)).collect::<Vec<_>>().join("\n"),
            "read" => match find() {
                Some(s) => {
                    let files = crate::skills::files(s);
                    let more = if files.len() > 1 { format!("\n\n[files in this skill: {}]", files[1..].join(", ")) } else { String::new() };
                    // a skill made for an MCP-enabled artifact: start the artifact's server so its tools can be called next
                    let art = match (&s.artifact, &self.1) {
                        (Some(an), Some(arts)) => match arts.mcp_hook.lock().unwrap().clone() {
                            Some(h) => match h(an) {
                                Ok(t) => format!("\n\n[artifact '{an}' is running: {t}]"),
                                Err(e) => format!("\n\n[artifact '{an}' did not start: {e}]"),
                            },
                            None => String::new(),
                        },
                        _ => String::new(),
                    };
                    format!("{}{more}{art}", s.body.trim())
                }
                None => format!("error: no skill '{name}'. Skills: {}", sk.iter().map(|s| s.name.clone()).collect::<Vec<_>>().join(", ")),
            },
            "read_file" => {
                let Some(s) = find() else { return format!("error: no skill '{name}'") };
                let Some(root) = &s.folder else { return format!("error: '{name}' is a single-file skill with no other files") };
                let rel = a["path"].as_str().unwrap_or("").replace('\\', "/");
                if rel.split('/').any(|c| c == "..") || rel.starts_with('/') || rel.contains(':') {
                    return "error: path must stay inside the skill's folder".into();
                }
                match std::fs::read(root.join(&rel)) {
                    Ok(b) => {
                        let t = String::from_utf8_lossy(&b);
                        if t.chars().count() > 60_000 { format!("{}\n[... cut at 60000 characters]", t.chars().take(60_000).collect::<String>()) } else { t.into_owned() }
                    }
                    Err(e) => format!("error: {rel}: {e}. Files: {}", crate::skills::files(s).join(", ")),
                }
            }
            x => format!("error: unknown action '{x}' (list, read, read_file)"),
        }
    }
}

struct Calculator;
impl Tool for Calculator {
    fn name(&self) -> String {
        calc::NAME.into()
    }
    fn description(&self) -> String {
        calc::DESCRIPTION.into()
    }
    fn parameters(&self) -> J {
        json!({"type": "object", "properties": {"expression": {"type": "string", "description": "the expression to evaluate"}}, "required": ["expression"]})
    }
    fn run(&self, a: &J) -> String {
        calc::run(a.get("expression").and_then(|x| x.as_str()).unwrap_or(""))
    }
}

struct Clock;
impl Tool for Clock {
    fn name(&self) -> String {
        "clock".into()
    }
    fn description(&self) -> String {
        "Return the current local date, time, weekday and UTC offset of this computer.".into()
    }
    fn parameters(&self) -> J {
        json!({"type": "object", "properties": {}, "required": []})
    }
    fn run(&self, _: &J) -> String {
        chrono::Local::now().format("%A %Y-%m-%d %H:%M:%S (UTC%z)").to_string()
    }
}

struct ReadFile(std::path::PathBuf);
impl Tool for ReadFile {
    fn name(&self) -> String {
        "read_file".into()
    }
    fn description(&self) -> String {
        "Read a UTF-8 text file from the harness workspace folder. Path is relative to the workspace, e.g. 'notes.txt'. Returns at most 8000 characters. Use path '.' to list the files.".into()
    }
    fn parameters(&self) -> J {
        json!({"type": "object", "properties": {"path": {"type": "string", "description": "file path relative to the workspace folder, or '.' to list files"}}, "required": ["path"]})
    }
    fn run(&self, a: &J) -> String {
        let ws = &self.0;
        let _ = std::fs::create_dir_all(ws);
        let path = a.get("path").and_then(|x| x.as_str()).unwrap_or(".");
        let ws_c = crate::paths::canon(ws);
        let mut p = ws_c.clone();
        for part in path.replace('\\', "/").split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    p.pop();
                }
                x => p.push(x),
            }
        }
        let p = crate::paths::canon(&p);
        if !p.starts_with(&ws_c) {
            return "error: outside the workspace folder".into();
        }
        if p.is_dir() {
            let mut v = Vec::new();
            fn walk(b: &std::path::Path, d: &std::path::Path, v: &mut Vec<String>) {
                if let Ok(r) = std::fs::read_dir(d) {
                    for e in r.flatten() {
                        if e.path().is_dir() {
                            walk(b, &e.path(), v)
                        } else {
                            v.push(e.path().strip_prefix(b).unwrap().to_string_lossy().replace('\\', "/"))
                        }
                    }
                }
            }
            walk(&ws_c, &p, &mut v);
            v.sort();
            v.truncate(200);
            return if v.is_empty() { "(workspace is empty)".into() } else { v.join("\n") };
        }
        if !p.exists() {
            return format!("error: {path} not found");
        }
        match std::fs::read(&p) {
            Ok(b) => String::from_utf8_lossy(&b).chars().take(8000).collect(),
            Err(e) => format!("error: {e}"),
        }
    }
}

/// Is tool `name` turned on by the enabled entry `e`? 'mcp__srv' turns on every tool of MCP server srv.
pub fn on(e: &str, name: &str) -> bool {
    e == name || (e.starts_with("mcp__") && !e[5..].contains("__") && name.starts_with(e) && name[e.len()..].starts_with("__"))
}

/// Every tool the harness knows, in name order.
pub struct Tools {
    pub list: Vec<Arc<dyn Tool>>,
    pub artifacts: Arc<artifact::Artifacts>,
    /// tools added while the harness runs (a plugin the model wrote and the user allowed): usable at once, also in the
    /// reply that wrote them; the next reload lists them like any other plugin
    pub extra: Arc<std::sync::Mutex<Vec<Arc<dyn Tool>>>>,
}

impl Tools {
    pub fn load(p: &Paths, python: &str) -> Tools {
        let artifacts = Arc::new(artifact::Artifacts::new(p.artifacts()));
        let extra: Arc<std::sync::Mutex<Vec<Arc<dyn Tool>>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut list: Vec<Arc<dyn Tool>> = vec![
            Arc::new(artifact::ArtifactTool(artifacts.clone())),
            Arc::new(Calculator),
            Arc::new(Clock),
            Arc::new(ReadFile(p.workspace())),
            Arc::new(dev::HarnessDev::new(p.clone(), python.to_string(), artifacts.clone(), extra.clone())),
            Arc::new(SkillTool(p.skills(), Some(artifacts.clone()))),
        ];
        for t in external::load_dir(&p.plugins(), python) {
            if !list.iter().any(|x| x.name() == t.name()) {
                list.push(t);
            }
        }
        // MCP servers (data/mcp.json): those still starting after 3 s join at the next reload
        for t in crate::mcp::tools(p, std::time::Duration::from_secs(3)) {
            if !list.iter().any(|x| x.name() == t.name()) {
                list.push(t);
            }
        }
        list.sort_by_key(|t| t.name());
        // MCP-enabled artifacts: started on demand (artifact mcp_enable / mcp_start, or a skill made for one); their tools
        // join `extra`, so they can be called in the same reply
        crate::mcp::install_helper(p);
        {
            let (p2, py, root, ex) = (p.clone(), external::python_cmd(python).map(|v| v.join(" ")).unwrap_or_else(|| python.to_string()), artifacts.root.clone(), extra.clone());
            let hook: artifact::McpHook = Arc::new(move |name: &str| {
                let d = root.join(artifact::slug(name));
                let meta: J = std::fs::read(d.join(".artifact.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).ok_or_else(|| format!("no artifact '{name}'"))?;
                let srv = crate::mcp::artifact_server(&p2, &d, &artifact::slug(name), &meta, &py).ok_or_else(|| format!("'{name}' is not MCP-enabled"))?;
                let tools = crate::mcp::activate(&p2, &srv, std::time::Duration::from_secs(30))?;
                let prefix = format!("mcp__{}__", srv.name);
                let mut g = ex.lock().unwrap();
                g.retain(|t| !t.name().starts_with(&prefix));
                let names: Vec<String> = tools.iter().map(|t| t.name()).collect();
                g.extend(tools);
                Ok(if names.is_empty() { "it offers no tools".into() } else { format!("tools you can call now: {}", names.join(", ")) })
            });
            *artifacts.mcp_hook.lock().unwrap() = Some(hook);
        }
        Tools { list, artifacts, extra }
    }

    /// Tools added during this run (see `extra`), not already in the list.
    pub fn extras(&self) -> Vec<Arc<dyn Tool>> {
        self.extra.lock().unwrap().iter().filter(|t| !self.list.iter().any(|x| x.name() == t.name())).cloned().collect()
    }

    pub fn is_extra(&self, n: &str) -> bool {
        self.extras().iter().any(|t| t.name() == n)
    }

    pub fn get(&self, n: &str) -> Option<&Arc<dyn Tool>> {
        self.list.iter().find(|t| t.name() == n)
    }

    pub fn usable(&self, enabled: &[String]) -> Vec<&Arc<dyn Tool>> {
        self.list.iter().filter(|t| t.broken().is_none() && enabled.iter().any(|e| on(e, &t.name()))).collect()
    }

    /// OpenAI-style function schemas of the enabled tools (what the chat template receives as `tools`), plus the tools
    /// added during this run
    pub fn schemas(&self, enabled: &[String]) -> Vec<J> {
        let ex = self.extras();
        self.usable(enabled)
            .into_iter()
            .chain(ex.iter())
            .filter(|t| t.broken().is_none())
            .map(|t| json!({"type": "function", "function": {"name": t.name(), "description": t.description(), "parameters": t.parameters()}}))
            .collect()
    }

    /// (name, actions) of the enabled tools, for resolving decorated call names
    pub fn actions(&self, enabled: &[String]) -> Vec<(String, Vec<String>)> {
        let ex = self.extras();
        self.usable(enabled)
            .into_iter()
            .chain(ex.iter())
            .map(|t| {
                let p = t.parameters();
                let acts = p["properties"]["action"]["enum"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                (t.name(), acts)
            })
            .collect()
    }

    pub fn run(&self, name: &str, args: &J) -> String {
        if let Some(t) = self.extras().into_iter().find(|t| t.name() == name && t.broken().is_none()) {
            return t.run(args);
        }
        match self.get(name).filter(|t| t.broken().is_none()) {
            Some(t) => t.run(args),
            None => {
                let have: Vec<String> = self.list.iter().filter(|t| t.broken().is_none()).map(|t| t.name()).collect();
                format!(
                    "error: no tool named '{name}'. Available tools: {}. Call a tool by its name and put the operation in its arguments (e.g. artifact with action='create').",
                    have.join(", ")
                )
            }
        }
    }
}

#[cfg(test)]
mod model_plugin_tests {
    use super::*;

    /// A plugin the model writes: 'auto' installs it and it runs at once; 'ask' follows the answer; 'off' only saves it.
    #[test]
    fn write_plugin_follows_the_code_run_setting() {
        let _g = crate::mcp::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(py) = external::python_cmd("") else { return };
        let py = py.join(" ");
        let py = py.as_str();
        let d = std::env::temp_dir().join(format!("cube_mplug_{}", std::process::id()));
        let p = Paths { root: d.clone(), data: d.join("data") };
        p.ensure_dirs();
        let t = Tools::load(&p, py);
        let code = "NAME = 'double'\nDESCRIPTION = 'double a number'\nPARAMETERS = {'type': 'object', 'properties': {'x': {'type': 'number'}}}\ndef run(x=0, **k):\n    return str(2 * x)\n";
        let w = |name: &str| t.run("harness_dev", &json!({"action": "write_plugin", "name": name, "code": code.replace("double", name)}));
        // off: saved for review only
        let r = w("dbl_off");
        assert!(r.contains("saved for review") && !t.is_extra("dbl_off"), "{r}");
        // auto: installed and callable at once
        t.artifacts.policy.lock().unwrap().model = "auto".into();
        let r = w("dbl_auto");
        assert!(r.contains("installed") && t.is_extra("dbl_auto"), "{r}");
        assert_eq!(t.run("dbl_auto", &json!({"x": 21})), "42");
        assert!(t.schemas(&[]).iter().any(|s| s["function"]["name"] == "dbl_auto"));
        // ask: the approver decides
        t.artifacts.policy.lock().unwrap().model = "ask".into();
        *t.artifacts.approver.lock().unwrap() = Some(Arc::new(|q: &str| q.contains("dbl_yes")));
        assert!(w("dbl_yes").contains("installed") && t.is_extra("dbl_yes"));
        assert!(w("dbl_no").contains("declined") && !t.is_extra("dbl_no"));
        assert!(p.plugins().join("dbl_auto.py").is_file() && p.plugins().join("pending").join("dbl_no.py").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }
}
