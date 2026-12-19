//! Webhooks: outside services (GitHub, CI, a cron job, curl) start a chat by POSTing to the harness.
//!
//! data/webhooks.json:
//! ```json
//! {"port": 8644, "routes": {
//!   "github": {"secret": "s3cret", "prompt": "Summarise this GitHub event for me:\n{payload}", "enabled": true},
//!   "notes":  {"prompt": "{payload}"}
//! }}
//! ```
//! POST http://127.0.0.1:<port>/webhooks/<route>, body = any text or JSON. With a secret the request must carry
//! X-Hub-Signature-256: sha256=<hex HMAC-SHA256 of the body> (GitHub's header) or X-Webhook-Signature: <same hex>.
//! The listener binds 127.0.0.1 only; expose it with a tunnel of your choice if a service outside this PC must reach it.
//! Each accepted delivery becomes a new chat titled "Webhook: <route>" whose first message is the prompt with
//! {payload} (the body, pretty-printed when it is JSON) and {route} filled in; replies run one at a time.

use crate::paths::Paths;
use anyhow::{Context, Result};
use serde_json::{json, Value as J};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;

pub const DEFAULT_PORT: u16 = 8644;

pub fn path(p: &Paths) -> std::path::PathBuf {
    p.data.join("webhooks.json")
}

pub fn load(p: &Paths) -> J {
    std::fs::read(path(p)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"port": DEFAULT_PORT, "routes": {}}))
}

pub fn save(p: &Paths, j: &J) -> Result<()> {
    std::fs::write(path(p), serde_json::to_string_pretty(j)?)?;
    Ok(())
}

pub fn port(j: &J) -> u16 {
    j["port"].as_u64().map(|x| x as u16).filter(|x| *x > 0).unwrap_or(DEFAULT_PORT)
}

/// A delivery accepted by the listener.
#[derive(Debug, Clone)]
pub struct Delivery {
    pub route: String,
    pub prompt: String,
}

pub fn hmac_hex(secret: &str, body: &[u8]) -> String {
    let k = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret.as_bytes());
    ring::hmac::sign(&k, body).as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn verify(secret: &str, body: &[u8], sig: &str) -> bool {
    let sig = sig.trim().trim_start_matches("sha256=");
    let Ok(raw) = (0..sig.len()).step_by(2).map(|i| sig.get(i..i + 2).and_then(|h| u8::from_str_radix(h, 16).ok()).ok_or(())).collect::<Result<Vec<u8>, ()>>() else { return false };
    let k = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret.as_bytes());
    ring::hmac::verify(&k, body, &raw).is_ok()
}

/// The prompt for a delivery: the route's template with {payload} and {route} filled in.
pub fn render(route: &str, spec: &J, body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let payload = serde_json::from_str::<J>(&text).ok().and_then(|j| serde_json::to_string_pretty(&j).ok()).unwrap_or_else(|| text.into_owned());
    let payload: String = if payload.chars().count() > 40_000 { format!("{}\n[... cut at 40000 characters]", payload.chars().take(40_000).collect::<String>()) } else { payload };
    let tpl = spec["prompt"].as_str().filter(|t| !t.trim().is_empty()).unwrap_or("A webhook delivery arrived on route '{route}':\n\n{payload}");
    tpl.replace("{route}", route).replace("{payload}", &payload)
}

fn reply(s: &mut TcpStream, code: u16, msg: &str) {
    let reason = match code {
        200 | 202 => "OK",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        _ => "Bad Request",
    };
    let body = json!({"ok": code < 300, "message": msg}).to_string();
    let _ = write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
}

/// Handle one connection: parse the request, check route + signature, hand the delivery on.
fn handle(p: &Paths, mut s: TcpStream, tx: &Sender<Delivery>) -> Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let (method, target) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let mut len = 0usize;
    let mut sig = None;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "content-length" => len = v.trim().parse().unwrap_or(0),
                "x-hub-signature-256" | "x-webhook-signature" => sig = Some(v.trim().to_string()),
                _ => {}
            }
        }
    }
    if method == "GET" && (target == "/" || target == "/health") {
        reply(&mut s, 200, "cube-harness webhooks");
        return Ok(());
    }
    if method != "POST" {
        reply(&mut s, 405, "POST to /webhooks/<route>");
        return Ok(());
    }
    if len > 4 << 20 {
        reply(&mut s, 413, "body over 4 MB");
        return Ok(());
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    let route = target.trim_start_matches("/webhooks/").split(['?', '/']).next().unwrap_or("").to_string();
    let cfg = load(p);
    let Some(spec) = cfg["routes"].get(&route).filter(|_| target.starts_with("/webhooks/")) else {
        reply(&mut s, 404, &format!("no route '{route}'"));
        return Ok(());
    };
    if !spec["enabled"].as_bool().unwrap_or(true) {
        reply(&mut s, 404, &format!("route '{route}' is turned off"));
        return Ok(());
    }
    if let Some(secret) = spec["secret"].as_str().filter(|x| !x.is_empty()) {
        if !sig.as_deref().map_or(false, |g| verify(secret, &body, g)) {
            reply(&mut s, 401, "bad or missing signature (X-Hub-Signature-256: sha256=<hmac>)");
            return Ok(());
        }
    }
    let _ = tx.send(Delivery { route: route.clone(), prompt: render(&route, spec, &body) });
    reply(&mut s, 202, &format!("queued on route '{route}'"));
    Ok(())
}

/// The running listener; dropping it (or `stop`) ends it.
pub struct Listener {
    pub port: u16,
    stop: Arc<AtomicBool>,
}

impl Listener {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn start(p: &Paths, tx: Sender<Delivery>) -> Result<Listener> {
    let port = port(&load(p));
    let l = TcpListener::bind(("127.0.0.1", port)).with_context(|| format!("port {port} is in use"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let (p2, st) = (p.clone(), stop.clone());
    std::thread::Builder::new().name("webhooks".into()).spawn(move || {
        for c in l.incoming() {
            if st.load(Ordering::SeqCst) {
                break;
            }
            if let Ok(c) = c {
                let (p3, tx2) = (p2.clone(), tx.clone());
                std::thread::spawn(move || {
                    let _ = handle(&p3, c, &tx2);
                });
            }
        }
    })?;
    Ok(Listener { port, stop })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn post(port: u16, path: &str, body: &str, sig: Option<&str>) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let extra = sig.map(|g| format!("X-Hub-Signature-256: {g}\r\n")).unwrap_or_default();
        write!(s, "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n{extra}\r\n{body}", body.len()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out.lines().next().unwrap_or("").to_string()
    }

    #[test]
    fn routes_signatures_and_prompts() {
        let d = std::env::temp_dir().join(format!("cube_wh_{}", std::process::id()));
        std::fs::create_dir_all(d.join("data")).unwrap();
        let p = Paths { root: d.clone(), data: d.join("data") };
        let port = 18000 + (std::process::id() % 2000) as u16;
        save(&p, &json!({"port": port, "routes": {"gh": {"secret": "k", "prompt": "Event on {route}:\n{payload}"}, "open": {}, "off": {"enabled": false}}})).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let l = start(&p, tx).unwrap();
        let body = r#"{"action":"opened"}"#;
        assert!(post(port, "/webhooks/gh", body, None).contains("401"));
        assert!(post(port, "/webhooks/gh", body, Some("sha256=00")).contains("401"));
        assert!(post(port, "/webhooks/gh", body, Some(&format!("sha256={}", hmac_hex("k", body.as_bytes())))).contains("202"));
        let dl = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(dl.route, "gh");
        assert_eq!(dl.prompt, "Event on gh:\n{\n  \"action\": \"opened\"\n}");
        assert!(post(port, "/webhooks/open", "hello", None).contains("202"));
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().prompt.ends_with("hello"));
        assert!(post(port, "/webhooks/off", "x", None).contains("404"));
        assert!(post(port, "/webhooks/none", "x", None).contains("404"));
        l.stop();
        let _ = std::fs::remove_dir_all(&d);
    }
}
