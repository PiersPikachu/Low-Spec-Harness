//! The window's built-in web reader: fetch a page and turn its HTML into readable text with numbered links, or search
//! (your SearXNG at 127.0.0.1:8888 when it runs, else DuckDuckGo's HTML page). No JavaScript runs: pages that only
//! render with scripts come out thin, and "Open in browser" is the way to those.

use anyhow::{bail, Result};
use regex::Regex;
use std::sync::OnceLock;
use std::time::Duration;

pub struct Page {
    pub url: String,
    pub title: String,
    pub text: String,
    /// (label, absolute url)
    pub links: Vec<(String, String)>,
}

const UA: &str = concat!("cube-harness/", env!("CARGO_PKG_VERSION"), " (reader view)");

fn re(p: &'static str) -> &'static Regex {
    static CACHE: OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, &'static Regex>>> = OnceLock::new();
    let m = CACHE.get_or_init(Default::default);
    let mut g = m.lock().unwrap();
    g.entry(p).or_insert_with(|| Box::leak(Box::new(Regex::new(p).unwrap())))
}

pub fn decode_entities(s: &str) -> String {
    let named = [("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&apos;", "'"), ("&mdash;", "—"), ("&ndash;", "–"), ("&hellip;", "…"), ("&rsquo;", "’"), ("&lsquo;", "‘"), ("&rdquo;", "”"), ("&ldquo;", "“"), ("&copy;", "©")];
    let mut out = s.to_string();
    for (k, v) in named {
        if out.contains(k) {
            out = out.replace(k, v);
        }
    }
    re(r"&#(x?)([0-9a-fA-F]+);")
        .replace_all(&out, |c: &regex::Captures| {
            let n = if &c[1] == "x" { u32::from_str_radix(&c[2], 16).ok() } else { c[2].parse().ok() };
            n.and_then(char::from_u32).map(|ch| ch.to_string()).unwrap_or_default()
        })
        .into_owned()
}

/// Resolve `href` against the page `base`.
pub fn join(base: &str, href: &str) -> Option<String> {
    let h = href.trim();
    if h.is_empty() || h.starts_with('#') || h.starts_with("javascript:") || h.starts_with("mailto:") || h.starts_with("data:") {
        return None;
    }
    if h.starts_with("http://") || h.starts_with("https://") {
        return Some(h.to_string());
    }
    let scheme_end = base.find("://")? + 3;
    let host_end = base[scheme_end..].find('/').map(|i| scheme_end + i).unwrap_or(base.len());
    if let Some(r) = h.strip_prefix("//") {
        return Some(format!("{}{r}", &base[..scheme_end]));
    }
    if h.starts_with('/') {
        return Some(format!("{}{h}", &base[..host_end]));
    }
    let path = &base[host_end..];
    let path = path.split(['?', '#']).next().unwrap_or("");
    let dir = match path.rfind('/') {
        Some(i) => &path[..=i],
        None => "/",
    };
    Some(format!("{}{dir}{h}", &base[..host_end]))
}

/// HTML -> (title, readable text with [n] after each link, links).
pub fn readable(html: &str, base: &str) -> (String, String, Vec<(String, String)>) {
    let title = re(r"(?is)<title[^>]*>(.*?)</title>").captures(html).map(|c| decode_entities(c[1].trim())).unwrap_or_default();
    // prefer <main> or <article> when the page has one
    let body = re(r"(?is)<(main|article)\b[^>]*>(.*)</(main|article)>").captures(html).map(|c| c[2].to_string()).unwrap_or_else(|| html.to_string());
    let mut s = re(r"(?is)<!--.*?-->").replace_all(&body, "").into_owned();
    for tag in ["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe", "template", "aside"] {
        let r = Regex::new(&format!(r"(?is)<{tag}\b.*?</{tag}>")).unwrap();
        s = r.replace_all(&s, " ").into_owned();
    }
    let mut links: Vec<(String, String)> = Vec::new();
    s = re(r#"(?is)<a\b[^>]*?href\s*=\s*["']([^"']*)["'][^>]*>(.*?)</a>"#)
        .replace_all(&s, |c: &regex::Captures| {
            let label = decode_entities(re(r"(?s)<[^>]+>").replace_all(&c[2], "").split_whitespace().collect::<Vec<_>>().join(" ").as_str());
            match join(base, &decode_entities(&c[1])) {
                Some(u) if !label.is_empty() => {
                    links.push((label.clone(), u));
                    format!("{label} [{}]", links.len())
                }
                _ => label,
            }
        })
        .into_owned();
    s = re(r"(?i)<h[1-6][^>]*>").replace_all(&s, "\n\n## ").into_owned();
    s = re(r"(?i)<li[^>]*>").replace_all(&s, "\n• ").into_owned();
    s = re(r"(?i)<(br|/p|/div|/h[1-6]|/li|/tr|/table|/section|/blockquote|/pre|p|div|tr)\b[^>]*>").replace_all(&s, "\n").into_owned();
    s = re(r"(?i)</t[dh]>").replace_all(&s, "  ").into_owned();
    s = re(r"(?s)<[^>]+>").replace_all(&s, "").into_owned();
    let s = decode_entities(&s);
    let mut out = Vec::new();
    let mut blank = 0;
    for line in s.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() || l == "##" {
            blank += 1;
            if blank == 1 && !out.is_empty() {
                out.push(String::new());
            }
        } else {
            blank = 0;
            out.push(l);
        }
    }
    (title, out.join("\n").trim().to_string(), links)
}

pub fn looks_like_url(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("http://") || t.starts_with("https://") || (!t.contains(' ') && t.contains('.') && !t.ends_with('.'))
}

pub fn fetch(url: &str) -> Result<Page> {
    let url = if url.starts_with("http://") || url.starts_with("https://") { url.to_string() } else { format!("https://{url}") };
    let r = ureq::get(&url).set("User-Agent", UA).set("Accept", "text/html,text/plain;q=0.9,*/*;q=0.5").timeout(Duration::from_secs(20)).call()?;
    let final_url = r.get_url().to_string();
    let ct = r.header("Content-Type").unwrap_or("").to_ascii_lowercase();
    let mut body = String::new();
    std::io::Read::read_to_string(&mut std::io::Read::take(r.into_reader(), 8 << 20), &mut body).ok();
    if ct.contains("html") || body.trim_start().starts_with('<') {
        let (title, text, links) = readable(&body, &final_url);
        Ok(Page { url: final_url, title, text, links })
    } else if ct.starts_with("text/") || ct.contains("json") || ct.contains("xml") || ct.is_empty() {
        Ok(Page { url: final_url.clone(), title: final_url, text: body, links: Vec::new() })
    } else {
        bail!("{ct}: not a page the reader can show - open it in your browser")
    }
}

fn enc(q: &str) -> String {
    q.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else if b == b' ' { "+".into() } else { format!("%{b:02X}") }).collect()
}

/// Search: results as a Page (each result a line with its link number).
pub fn search(q: &str) -> Result<Page> {
    let mut links = Vec::new();
    let mut lines = Vec::new();
    let mut via = "SearXNG";
    if let Ok(r) = ureq::get(&format!("http://127.0.0.1:8888/search?format=json&q={}", enc(q))).timeout(Duration::from_secs(8)).call() {
        if let Ok(j) = r.into_json::<serde_json::Value>() {
            for x in j["results"].as_array().cloned().unwrap_or_default().into_iter().take(20) {
                let (t, u) = (x["title"].as_str().unwrap_or("").to_string(), x["url"].as_str().unwrap_or("").to_string());
                if u.is_empty() {
                    continue;
                }
                links.push((t.clone(), u.clone()));
                lines.push(format!("{t} [{}]\n{u}\n{}\n", links.len(), x["content"].as_str().unwrap_or("").trim()));
            }
        }
    }
    if links.is_empty() {
        via = "DuckDuckGo";
        let r = ureq::get(&format!("https://html.duckduckgo.com/html/?q={}", enc(q))).set("User-Agent", UA).timeout(Duration::from_secs(15)).call()?;
        let html = r.into_string()?;
        let snip: Vec<String> = re(r#"(?is)class="result__snippet"[^>]*>(.*?)</a>"#).captures_iter(&html).map(|c| decode_entities(&re(r"(?s)<[^>]+>").replace_all(&c[1], ""))).collect();
        for (i, c) in re(r#"(?is)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).captures_iter(&html).enumerate().take(20) {
            let mut u = decode_entities(&c[1]);
            // DDG wraps results: //duckduckgo.com/l/?uddg=<encoded url>
            if let Some(i) = u.find("uddg=") {
                let enc = u[i + 5..].split('&').next().unwrap_or("").to_string();
                u = pct_decode(&enc);
            }
            let t = decode_entities(&re(r"(?s)<[^>]+>").replace_all(&c[2], ""));
            links.push((t.clone(), u.clone()));
            lines.push(format!("{t} [{}]\n{u}\n{}\n", links.len(), snip.get(i).map(|s| s.trim()).unwrap_or("")));
        }
    }
    if links.is_empty() {
        bail!("no results for '{q}'");
    }
    Ok(Page { url: format!("search: {q}"), title: format!("{q} — {via}"), text: lines.join("\n"), links })
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_and_readable() {
        assert_eq!(join("https://a.com/x/y.html?q=1", "z.html").unwrap(), "https://a.com/x/z.html");
        assert_eq!(join("https://a.com/x/y.html", "/r").unwrap(), "https://a.com/r");
        assert_eq!(join("https://a.com", "//cdn.b/c").unwrap(), "https://cdn.b/c");
        assert!(join("https://a.com", "#top").is_none());
        let html = r#"<html><head><title>T &amp; U</title><script>var x=1</script></head><body><nav><a href="/n">Nav</a></nav>
            <h1>Head</h1><p>Hello&nbsp;<b>world</b> see <a href="/doc">the docs</a>.</p><ul><li>one</li><li>two</li></ul></body></html>"#;
        let (t, text, links) = readable(html, "https://a.com/p");
        assert_eq!(t, "T & U");
        assert!(text.contains("## Head") && text.contains("Hello world see the docs [1].") && text.contains("• one") && !text.contains("var x") && !text.contains("Nav"), "{text}");
        assert_eq!(links, vec![("the docs".to_string(), "https://a.com/doc".to_string())]);
        assert_eq!(pct_decode("https%3A%2F%2Fx.org%2Fa%20b"), "https://x.org/a b");
        assert!(looks_like_url("example.com/a") && !looks_like_url("rust egui panels"));
    }
}
