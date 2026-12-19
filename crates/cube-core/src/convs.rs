//! Conversations: data/conversations/<id>.json ({id, title, created, updated, vault, messages}), same files as the Python harness.

use serde_json::{json, Value as J};
use std::path::Path;

pub fn now_f() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub fn new_id() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let x = (t as u64) ^ ((t >> 64) as u64) ^ (std::process::id() as u64).rotate_left(32);
    let mut s = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    s ^= s >> 29;
    format!("{:012x}", s & 0xFFFF_FFFF_FFFF)
}

pub fn new_conversation(vault: &str) -> J {
    let t = now_f();
    json!({"id": new_id(), "title": "New chat", "created": t, "updated": t, "vault": vault, "messages": []})
}

pub fn list(dir: &Path) -> Vec<J> {
    let mut v: Vec<J> = std::fs::read_dir(dir)
        .map(|r| r.flatten().filter(|e| e.path().extension().map_or(false, |x| x == "json")).filter_map(|e| std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice(&b).ok())).collect())
        .unwrap_or_default();
    sort_pinned(&mut v);
    v
}

pub fn save(dir: &Path, c: &mut J) -> std::io::Result<()> {
    c["updated"] = json!(now_f());
    let _ = std::fs::create_dir_all(dir);
    std::fs::write(dir.join(format!("{}.json", c["id"].as_str().unwrap_or("x"))), serde_json::to_string_pretty(c).unwrap())
}

pub fn delete(dir: &Path, id: &str) {
    let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
}

/// A new conversation holding the first `upto` messages of `c` (a branch from that point), saved.
pub fn fork(dir: &Path, c: &J, upto: usize) -> J {
    let mut n = new_conversation(c["vault"].as_str().unwrap_or(""));
    let msgs: Vec<J> = c["messages"].as_array().map(|m| m.iter().take(upto).cloned().collect()).unwrap_or_default();
    n["messages"] = json!(msgs);
    n["title"] = json!(format!("{} (fork)", c["title"].as_str().unwrap_or("chat")));
    n["forked_from"] = c["id"].clone();
    // the conversation memory still covers the fork when it summarised only messages the fork keeps
    if c["memory"]["upto"].as_u64().map_or(false, |u| u as usize <= upto) {
        n["memory"] = c["memory"].clone();
    }
    let _ = save(dir, &mut n);
    // the KV ledger: hard links (a save writes new files and renames them, so the two never share a changed file)
    if let (Some(a), Some(b)) = (c["id"].as_str(), n["id"].as_str()) {
        let root = dir.parent().map(|d| d.join("kv_ledger"));
        if let Some(root) = root.filter(|r| r.join(a).is_dir()) {
            let dst = root.join(b);
            if std::fs::create_dir_all(&dst).is_ok() {
                for e in std::fs::read_dir(root.join(a)).into_iter().flatten().flatten() {
                    let t = dst.join(e.file_name());
                    if std::fs::hard_link(e.path(), &t).is_err() {
                        let _ = std::fs::copy(e.path(), &t);
                    }
                }
            }
        }
    }
    n
}

/// Case-insensitive search over the title and every message's text (typed text, content, thinking).
pub fn matches(c: &J, q: &str) -> bool {
    let q = q.trim().to_lowercase();
    if q.is_empty() {
        return true;
    }
    if c["title"].as_str().unwrap_or("").to_lowercase().contains(&q) {
        return true;
    }
    c["messages"].as_array().map_or(false, |ms| {
        ms.iter().any(|m| {
            [m["meta"]["typed"].as_str(), m["content"].as_str(), m["thinking"].as_str()].into_iter().flatten().any(|t| t.to_lowercase().contains(&q))
        })
    })
}

/// The first message line containing `q`, shortened around the match (for search results).
pub fn snippet(c: &J, q: &str) -> Option<String> {
    let q = q.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    for m in c["messages"].as_array()? {
        for t in [m["meta"]["typed"].as_str(), m["content"].as_str()].into_iter().flatten() {
            for line in t.lines() {
                let l = line.to_lowercase();
                if let Some(i) = l.find(&q) {
                    let chars: Vec<char> = line.chars().collect();
                    let ci = l[..i].chars().count();
                    let s = ci.saturating_sub(24);
                    let e = (ci + q.chars().count() + 40).min(chars.len());
                    return Some(format!("{}{}{}", if s > 0 { "…" } else { "" }, chars[s..e].iter().collect::<String>(), if e < chars.len() { "…" } else { "" }));
                }
            }
        }
    }
    None
}

/// The conversation as Markdown (export).
pub fn to_markdown(c: &J) -> String {
    let mut s = format!("# {}\n\n", c["title"].as_str().unwrap_or("chat"));
    for m in c["messages"].as_array().cloned().unwrap_or_default() {
        match m["role"].as_str().unwrap_or("") {
            "user" => s += &format!("**You:**\n\n{}\n\n", m["meta"]["typed"].as_str().or(m["content"].as_str()).unwrap_or("")),
            "assistant" => {
                if let Some(t) = m["thinking"].as_str().filter(|t| !t.is_empty()) {
                    s += &format!("<details><summary>Thinking</summary>\n\n{t}\n\n</details>\n\n");
                }
                for tc in m["tool_calls"].as_array().cloned().unwrap_or_default() {
                    let f = if tc["function"].is_object() { tc["function"].clone() } else { tc.clone() };
                    s += &format!("`{}({})`\n\n", f["name"].as_str().unwrap_or(""), serde_json::to_string(&f["arguments"]).unwrap_or_default());
                }
                if let Some(t) = m["content"].as_str().filter(|t| !t.is_empty()) {
                    s += &format!("**Assistant:**\n\n{t}\n\n");
                }
            }
            "tool" => s += &format!("```text\n[{}] {}\n```\n\n", m["meta"]["tool"].as_str().unwrap_or("tool"), m["content"].as_str().unwrap_or("")),
            _ => {}
        }
    }
    s
}

/// Pinned conversations first, the rest by last update (newest first).
pub fn sort_pinned(v: &mut [J]) {
    v.sort_by(|a, b| {
        let (pa, pb) = (a["pinned"].as_bool().unwrap_or(false), b["pinned"].as_bool().unwrap_or(false));
        pb.cmp(&pa).then(b["updated"].as_f64().unwrap_or(0.0).partial_cmp(&a["updated"].as_f64().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_search_export() {
        let d = std::env::temp_dir().join(format!("cube_convs_{}", std::process::id()));
        let mut c = new_conversation("v");
        c["title"] = json!("Trip plan");
        c["messages"] = json!([
            {"role": "user", "content": "expanded", "meta": {"typed": "Plan a weekend in Lisbon"}},
            {"role": "assistant", "content": "Day one: Alfama and the castle."},
            {"role": "user", "content": "cheaper?"}
        ]);
        save(&d, &mut c).unwrap();
        let f = fork(&d, &c, 2);
        assert_eq!(f["messages"].as_array().unwrap().len(), 2);
        assert_eq!(f["forked_from"], c["id"]);
        assert!(matches(&c, "lisbon") && matches(&c, "ALFAMA") && matches(&c, "trip") && !matches(&c, "porto"));
        assert_eq!(snippet(&c, "castle").unwrap(), "Day one: Alfama and the castle.");
        let md = to_markdown(&c);
        assert!(md.starts_with("# Trip plan") && md.contains("Plan a weekend in Lisbon") && md.contains("Alfama"));
        let mut v = vec![json!({"updated": 2.0}), json!({"updated": 1.0, "pinned": true}), json!({"updated": 3.0})];
        sort_pinned(&mut v);
        assert_eq!(v.iter().map(|x| x["updated"].as_f64().unwrap()).collect::<Vec<_>>(), vec![1.0, 3.0, 2.0]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
