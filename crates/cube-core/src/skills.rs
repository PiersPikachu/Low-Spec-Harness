//! Skills: instruction snippets in data/skills/*.md (front matter + body). '/name' at the start of a message inserts one;
//! 'always_on' adds it to the system prompt; 'applies_when: tools' skills are added whenever tools are on,
//! 'applies_when: tool:NAME' skills whenever the tool NAME is on.
//!
//! Agent Skills (agentskills.io, the format Claude and Hermes use) are folders data/skills/<name>/SKILL.md with optional
//! scripts/, references/ and assets/: they load the same way (front matter + body), and the 'skill' tool lets the
//! model read a skill's body and files on demand (progressive disclosure: only names and descriptions are listed).

use regex::Regex;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub always_on: bool,
    pub author: String,
    pub applies_when: String,
    pub body: String,
    pub file: PathBuf,
    /// an Agent Skills folder (SKILL.md inside): its root
    pub folder: Option<PathBuf>,
    /// front matter `artifact: NAME`: the skill operates that MCP-enabled artifact - using the skill starts its server
    pub artifact: Option<String>,
}

pub fn parse(text: &str) -> (Vec<(String, String)>, String) {
    let re = Regex::new(r"(?s)^---\s*\n(.*?)\n---\s*\n?(.*)$").unwrap();
    if let Some(c) = re.captures(text) {
        let meta = c[1]
            .lines()
            .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
            .collect();
        return (meta, c[2].trim().to_string());
    }
    (Vec::new(), text.trim().to_string())
}

pub fn author(f: &Path) -> String {
    let t = std::fs::read_to_string(f).unwrap_or_default();
    parse(&t).0.into_iter().find(|(k, _)| k == "author").map(|x| x.1).unwrap_or_default()
}

pub fn load(dir: &Path) -> Vec<Skill> {
    let mut fs: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|r| {
            r.flatten()
                .map(|e| e.path())
                .filter_map(|p| if p.is_dir() { Some(p.join("SKILL.md")).filter(|f| f.is_file()) } else { Some(p).filter(|p| p.extension().map_or(false, |e| e == "md")) })
                .collect()
        })
        .unwrap_or_default();
    fs.sort();
    let mut out: Vec<Skill> = Vec::new();
    for f in fs {
        let folder = if f.file_name().map_or(false, |n| n == "SKILL.md") { f.parent().map(Path::to_path_buf) } else { None };
        let t = std::fs::read_to_string(&f).unwrap_or_default();
        let (meta, body) = parse(&t);
        let g = |k: &str| meta.iter().find(|(a, _)| a == k).map(|x| x.1.clone());
        let stem = match &folder {
            Some(d) => d.file_name().unwrap().to_string_lossy().into_owned(),
            None => f.file_stem().unwrap().to_string_lossy().into_owned(),
        };
        let name = g("name").filter(|n| !n.is_empty()).unwrap_or(stem);
        let s = Skill {
            folder,
            description: g("description").unwrap_or_default(),
            always_on: g("always_on").map_or(false, |v| v.to_lowercase() == "true"),
            author: g("author").unwrap_or_default(),
            applies_when: g("applies_when").unwrap_or_default(),
            artifact: g("artifact").filter(|a| !a.trim().is_empty()),
            body,
            file: f,
            name: name.clone(),
        };
        out.retain(|x| x.name != name);
        out.push(s);
    }
    out
}

pub fn save(dir: &Path, name: &str, description: &str, always_on: bool, body: &str, old_name: Option<&str>) -> std::io::Result<String> {
    let mut n: String = name.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '-' }).collect();
    if n.is_empty() {
        n = "skill".into();
    }
    let _ = std::fs::create_dir_all(dir);
    // an Agent Skills folder: rewrite its SKILL.md, keeping the other front-matter keys (license, metadata, ...)
    let folder = dir.join(old_name.unwrap_or(&n));
    if folder.join("SKILL.md").is_file() {
        let (meta, _) = parse(&std::fs::read_to_string(folder.join("SKILL.md")).unwrap_or_default());
        let keep: String = meta.iter().filter(|(k, _)| !["name", "description", "always_on"].contains(&k.as_str())).map(|(k, v)| format!("{k}: {v}\n")).collect();
        let dst = dir.join(&n);
        if dst != folder {
            std::fs::rename(&folder, &dst)?;
        }
        std::fs::write(
            dst.join("SKILL.md"),
            format!("---\nname: {n}\ndescription: {}\n{}{keep}---\n{}\n", description.trim(), if always_on { "always_on: true\n" } else { "" }, body.trim()),
        )?;
        return Ok(n);
    }
    let mut keep = String::new();
    let mut srcs = vec![dir.join(format!("{n}.md"))];
    if let Some(o) = old_name {
        srcs.push(dir.join(format!("{o}.md")));
    }
    for s in &srcs {
        if s.exists() {
            let (meta, _) = parse(&std::fs::read_to_string(s).unwrap_or_default());
            for k in ["author", "applies_when"] {
                if let Some((_, v)) = meta.iter().find(|(a, _)| a == k).filter(|x| !x.1.is_empty()) {
                    keep.push_str(&format!("{k}: {v}\n"));
                }
            }
            break;
        }
    }
    if let Some(o) = old_name {
        if o != n && dir.join(format!("{o}.md")).exists() {
            std::fs::remove_file(dir.join(format!("{o}.md")))?;
        }
    }
    std::fs::write(
        dir.join(format!("{n}.md")),
        format!("---\nname: {n}\ndescription: {}\nalways_on: {}\n{keep}---\n{}\n", description.trim(), if always_on { "true" } else { "false" }, body.trim()),
    )?;
    Ok(n)
}

pub fn delete(dir: &Path, name: &str) {
    let _ = std::fs::remove_file(dir.join(format!("{name}.md")));
    if dir.join(name).join("SKILL.md").is_file() {
        let _ = std::fs::remove_dir_all(dir.join(name));
    }
}

/// Problems with a skill against the Agent Skills rules (name: 1-64 chars of a-z, 0-9 and '-', no leading, trailing or
/// doubled '-', the folder's name; description: 1-1024 chars). Warnings, not refusals, as the spec advises.
pub fn validate(s: &Skill) -> Vec<String> {
    let mut w = Vec::new();
    let n = &s.name;
    if n.is_empty() || n.len() > 64 || !n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') || n.starts_with('-') || n.ends_with('-') || n.contains("--") {
        w.push(format!("name '{n}': 1-64 characters of a-z, 0-9 and single hyphens"));
    }
    if let Some(d) = &s.folder {
        if d.file_name().map_or(true, |f| f.to_string_lossy() != *n) {
            w.push(format!("name '{n}' differs from its folder '{}'", d.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()));
        }
    }
    if s.description.trim().is_empty() {
        w.push("no description: the model cannot tell when to use it".into());
    } else if s.description.chars().count() > 1024 {
        w.push(format!("description is {} characters (max 1024)", s.description.chars().count()));
    }
    let words = s.body.split_whitespace().count();
    if words > 3500 {
        w.push(format!("body is ~{words} words: keep SKILL.md short and move detail to references/"));
    }
    w
}

/// Copy a skill folder (one holding SKILL.md) into `dir`; returns its name.
pub fn import_folder(src: &Path, dir: &Path) -> std::io::Result<String> {
    if !src.join("SKILL.md").is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{} has no SKILL.md", src.display())));
    }
    let (meta, _) = parse(&std::fs::read_to_string(src.join("SKILL.md"))?);
    let name = meta.iter().find(|(k, _)| k == "name").map(|x| x.1.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| src.file_name().unwrap().to_string_lossy().into_owned());
    let name: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    fn copy(a: &Path, b: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(b)?;
        for e in std::fs::read_dir(a)?.flatten() {
            let t = b.join(e.file_name());
            if e.path().is_dir() {
                copy(&e.path(), &t)?;
            } else {
                std::fs::copy(e.path(), t)?;
            }
        }
        Ok(())
    }
    copy(src, &dir.join(&name))?;
    Ok(name)
}

/// Files of a folder skill (relative paths, SKILL.md first), for the 'skill' tool and the Skills page.
pub fn files(s: &Skill) -> Vec<String> {
    let Some(d) = &s.folder else { return Vec::new() };
    let mut v = Vec::new();
    fn walk(b: &Path, d: &Path, v: &mut Vec<String>) {
        if let Ok(r) = std::fs::read_dir(d) {
            for e in r.flatten() {
                if e.path().is_dir() {
                    walk(b, &e.path(), v);
                } else if let Ok(rel) = e.path().strip_prefix(b) {
                    v.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    walk(d, d, &mut v);
    v.sort_by_key(|f| (f != "SKILL.md", f.clone()));
    v
}

/// '/name rest of message' -> skill body + rest; several /names may lead the message.
pub fn expand(text: &str, skills: &[Skill]) -> (String, Vec<String>) {
    let re = Regex::new(r"^\s*/([A-Za-z0-9_\-]+)\b\s*").unwrap();
    let mut used: Vec<String> = Vec::new();
    let mut t = text.to_string();
    loop {
        let Some(c) = re.captures(&t) else { break };
        let n = c[1].to_string();
        if !skills.iter().any(|s| s.name == n) {
            break;
        }
        let end = c.get(0).unwrap().end();
        used.push(n);
        t = t[end..].to_string();
    }
    if used.is_empty() {
        return (t, used);
    }
    let bodies: Vec<String> = used.iter().map(|u| skills.iter().find(|s| s.name == *u).unwrap().body.clone()).collect();
    (bodies.join("\n\n") + &if t.trim().is_empty() { String::new() } else { format!("\n\n{t}") }, used)
}

/// Bodies of 'applies_when: tools' skills with {tools} filled in, keeping only the sections for this model's call format.
pub fn tool_skill_text(dir: &Path, tools: &[serde_json::Value], harmony: bool) -> String {
    let mut lines = Vec::new();
    for t in tools {
        let f = &t["function"];
        let acts = f["parameters"]["properties"]["action"]["enum"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default();
        let d = f["description"].as_str().unwrap_or("");
        let first: String = d.split(". ").next().unwrap_or("").chars().take(140).collect();
        lines.push(format!("- {}{}: {first}", f["name"].as_str().unwrap_or(""), if acts.is_empty() { String::new() } else { format!(" (actions: {acts})") }));
    }
    let fmt = Regex::new(r"^##\s*format:\s*(\w+)").unwrap();
    let mut out = Vec::new();
    let names: Vec<&str> = tools.iter().filter_map(|t| t["function"]["name"].as_str()).collect();
    for sk in load(dir) {
        // 'tools': whenever any tool is on; 'tool:NAME': whenever that tool is on (a plugin's own instructions)
        let on_for = sk.applies_when.strip_prefix("tool:").map(str::trim);
        if sk.applies_when != "tools" && !on_for.map_or(false, |n| names.contains(&n)) {
            continue;
        }
        let body = sk.body.replace("{tools}", &lines.join("\n"));
        let mut keep = Vec::new();
        let mut on = true;
        for ln in body.lines() {
            if let Some(c) = fmt.captures(ln) {
                on = (&c[1] == "harmony") == harmony;
                continue;
            }
            if ln.starts_with("## ") {
                on = true;
            }
            if on {
                keep.push(ln);
            }
        }
        out.push(keep.join("\n").trim().to_string());
    }
    out.join("\n\n")
}

#[cfg(test)]
mod tool_skill_tests {
    #[test]
    fn tool_specific_skill_only_with_its_tool() {
        let d = std::env::temp_dir().join(format!("cube_sk_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.md"), "---\nname: a\napplies_when: tools\n---\nALL TOOLS {tools}").unwrap();
        std::fs::write(d.join("w.md"), "---\nname: w\napplies_when: tool:web\n---\nWEB ONLY").unwrap();
        let t = |n: &str| serde_json::json!({"type": "function", "function": {"name": n, "description": "d", "parameters": {}}});
        let calc = super::tool_skill_text(&d, &[t("calculator")], false);
        assert!(calc.contains("ALL TOOLS") && !calc.contains("WEB ONLY"));
        let web = super::tool_skill_text(&d, &[t("calculator"), t("web")], false);
        assert!(web.contains("ALL TOOLS") && web.contains("WEB ONLY"));
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod agent_skill_tests {
    use crate::tools::Tool;

    #[test]
    fn skill_md_folders_load_validate_and_read() {
        let d = std::env::temp_dir().join(format!("cube_sk2_{}", std::process::id()));
        let f = d.join("pdf-forms");
        std::fs::create_dir_all(f.join("references")).unwrap();
        std::fs::write(f.join("SKILL.md"), "---\nname: pdf-forms\ndescription: Fill PDF forms. Use when the user has a PDF form.\nlicense: MIT\n---\n# Steps\nRead references/fields.md first.").unwrap();
        std::fs::write(f.join("references/fields.md"), "FIELD LIST").unwrap();
        std::fs::write(d.join("flat.md"), "---\nname: flat\ndescription: a flat skill\n---\nFLAT").unwrap();
        let sk = super::load(&d);
        assert_eq!(sk.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), vec!["flat", "pdf-forms"]);
        let pf = sk.iter().find(|s| s.name == "pdf-forms").unwrap();
        assert!(pf.folder.is_some() && super::validate(pf).is_empty());
        assert_eq!(super::files(pf), vec!["SKILL.md", "references/fields.md"]);
        let t = crate::tools::SkillTool(d.clone(), None);
        assert!(t.description().contains("pdf-forms: Fill PDF forms"));
        let r = t.run(&serde_json::json!({"action": "read", "name": "pdf-forms"}));
        assert!(r.starts_with("# Steps") && r.contains("references/fields.md"));
        assert_eq!(t.run(&serde_json::json!({"action": "read_file", "name": "pdf-forms", "path": "references/fields.md"})), "FIELD LIST");
        assert!(t.run(&serde_json::json!({"action": "read_file", "name": "pdf-forms", "path": "../flat.md"})).starts_with("error"));
        // editing a folder skill keeps its other front-matter keys
        super::save(&d, "pdf-forms", "Fill forms", false, "NEW BODY", Some("pdf-forms")).unwrap();
        let txt = std::fs::read_to_string(f.join("SKILL.md")).unwrap();
        assert!(txt.contains("license: MIT") && txt.contains("NEW BODY") && txt.contains("description: Fill forms"), "{txt}");
        let bad = super::Skill { name: "Bad Name".into(), ..pf.clone() };
        assert!(!super::validate(&bad).is_empty());
        // import a folder from elsewhere
        let d2 = d.join("other");
        assert_eq!(super::import_folder(&f, &d2).unwrap(), "pdf-forms");
        assert!(d2.join("pdf-forms/references/fields.md").is_file());
        super::delete(&d, "pdf-forms");
        assert!(!f.exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
