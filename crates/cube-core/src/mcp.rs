//! MCP (Model Context Protocol) client: the servers in data/mcp.json become tools named mcp__<server>__<tool>.
//!
//! data/mcp.json uses the format Claude Desktop, Cursor and Hermes share, so a block copied from a server's README works:
//!
//! ```json
//! {"mcpServers": {
//!   "fs":   {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/work"], "env": {}},
//!   "docs": {"type": "http", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}},
//!   "old":  {"command": "uvx", "args": ["some-server"], "disabled": true}
//! }}
//! ```
//!
//! stdio servers: one JSON-RPC message per line on stdin/stdout (stderr goes to data/logs/mcp_<name>.log).
//! http servers ("type": "http" / "streamable_http" / "sse" with a "url"): JSON-RPC POSTs; a reply may come as JSON or
//! as an SSE stream; the Mcp-Session-Id header is kept. Servers stay running for the life of the harness and are
//! reused when the tools reload; a changed entry restarts its server.
//!
//! Turning a server on: its name 'mcp__<server>' in the enabled tools turns on every tool it lists.

use crate::paths::Paths;
use crate::tools::Tool;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const PROTOCOL: &str = "2025-06-18";

/// Tests that load tools share the one server registry: they take turns.
#[cfg(test)]
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

pub fn config_path(p: &Paths) -> std::path::PathBuf {
    p.data.join("mcp.json")
}

/// One entry of mcpServers.
#[derive(Clone, Debug, PartialEq)]
pub struct Server {
    pub name: String,
    pub spec: J,
}

impl Server {
    pub fn disabled(&self) -> bool {
        self.spec["disabled"].as_bool().unwrap_or(false)
    }
    pub fn url(&self) -> Option<String> {
        self.spec["url"].as_str().or(self.spec["serverUrl"].as_str()).map(str::to_string)
    }
    pub fn kind(&self) -> &'static str {
        if self.url().is_some() {
            "http"
        } else {
            "stdio"
        }
    }
    /// One line for lists: the command or the URL.
    pub fn line(&self) -> String {
        match self.url() {
            Some(u) => u,
            None => {
                let args: Vec<String> = self.spec["args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                format!("{} {}", self.spec["command"].as_str().unwrap_or("?"), args.join(" ")).trim().to_string()
            }
        }
    }
}

/// Names allowed in tool names: letters, digits, '_' and '-'.
pub fn clean(n: &str) -> String {
    n.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

pub fn load_config(p: &Paths) -> Vec<Server> {
    let Ok(b) = std::fs::read(config_path(p)) else { return Vec::new() };
    let Ok(j) = serde_json::from_slice::<J>(&b) else { return Vec::new() };
    parse_servers(&j)
}

/// The servers of a config block: {"mcpServers": {...}}, {"servers": {...}} (VS Code) or a bare {name: spec} map.
pub fn parse_servers(j: &J) -> Vec<Server> {
    let m = j.get("mcpServers").or(j.get("servers")).unwrap_or(j);
    let Some(o) = m.as_object() else { return Vec::new() };
    let mut v: Vec<Server> = o
        .iter()
        .filter(|(_, s)| s.is_object() && (s.get("command").is_some() || s.get("url").is_some() || s.get("serverUrl").is_some()))
        .map(|(n, s)| Server { name: clean(n), spec: s.clone() })
        .collect();
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// Merge pasted servers into data/mcp.json (same name: replaced). Returns the names added.
pub fn import(p: &Paths, text: &str) -> Result<Vec<String>> {
    let j: J = serde_json::from_str(text.trim()).context("not JSON - paste an {\"mcpServers\": {...}} block")?;
    let new = parse_servers(&j);
    if new.is_empty() {
        bail!("no servers found: each needs a \"command\" or a \"url\"");
    }
    let mut cur: J = std::fs::read(config_path(p)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!({}));
    if !cur["mcpServers"].is_object() {
        cur["mcpServers"] = json!({});
    }
    for s in &new {
        cur["mcpServers"][&s.name] = s.spec.clone();
    }
    std::fs::write(config_path(p), serde_json::to_string_pretty(&cur)?)?;
    Ok(new.into_iter().map(|s| s.name).collect())
}

pub fn set_disabled(p: &Paths, name: &str, off: bool) -> Result<()> {
    let mut cur: J = serde_json::from_slice(&std::fs::read(config_path(p))?)?;
    let s = cur["mcpServers"].get_mut(name).ok_or_else(|| anyhow!("no server '{name}'"))?;
    if off {
        s["disabled"] = json!(true);
    } else if let Some(o) = s.as_object_mut() {
        o.remove("disabled");
    }
    std::fs::write(config_path(p), serde_json::to_string_pretty(&cur)?)?;
    Ok(())
}

pub fn remove(p: &Paths, name: &str) -> Result<()> {
    let mut cur: J = serde_json::from_slice(&std::fs::read(config_path(p))?)?;
    if let Some(o) = cur["mcpServers"].as_object_mut() {
        o.remove(name);
    }
    std::fs::write(config_path(p), serde_json::to_string_pretty(&cur)?)?;
    stop(name);
    Ok(())
}

// ------------------------------------------------------------------ transports

enum Wire {
    Stdio { child: Child, stdin: ChildStdin, rx: Receiver<J>, pending: HashMap<i64, J> },
    Http { url: String, headers: Vec<(String, String)>, session: Option<String> },
}

pub struct Client {
    pub name: String,
    pub spec: J,
    wire: Mutex<Wire>,
    next: AtomicI64,
    pub info: J,
    pub tools: Vec<J>,
}

impl Drop for Client {
    fn drop(&mut self) {
        if let Ok(mut w) = self.wire.lock() {
            if let Wire::Stdio { child, .. } = &mut *w {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn sse_messages(body: &str) -> Vec<J> {
    let mut out = Vec::new();
    let mut data = String::new();
    for line in body.lines() {
        if let Some(d) = line.strip_prefix("data:") {
            data.push_str(d.trim_start());
        } else if line.trim().is_empty() && !data.is_empty() {
            if let Ok(j) = serde_json::from_str(&data) {
                out.push(j);
            }
            data.clear();
        }
    }
    if !data.is_empty() {
        if let Ok(j) = serde_json::from_str(&data) {
            out.push(j);
        }
    }
    out
}

impl Client {
    pub fn connect(p: &Paths, s: &Server, timeout: Duration) -> Result<Client> {
        let wire = match s.url() {
            Some(url) => {
                let headers = s.spec["headers"].as_object().map(|o| o.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string()))).collect()).unwrap_or_default();
                Wire::Http { url, headers, session: None }
            }
            None => {
                let cmd = s.spec["command"].as_str().ok_or_else(|| anyhow!("no command"))?;
                let args: Vec<String> = s.spec["args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                let mut c = command(cmd);
                c.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped());
                if let Some(cwd) = s.spec["cwd"].as_str() {
                    c.current_dir(cwd);
                }
                if let Some(env) = s.spec["env"].as_object() {
                    for (k, v) in env {
                        c.env(k, v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
                    }
                }
                let log = std::fs::File::create(p.logs().join(format!("mcp_{}.log", s.name))).ok();
                c.stderr(log.map(Stdio::from).unwrap_or_else(Stdio::null));
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
                }
                let mut child = c.spawn().with_context(|| format!("cannot start '{cmd}'"))?;
                let stdin = child.stdin.take().unwrap();
                let out = child.stdout.take().unwrap();
                let (tx, rx): (Sender<J>, Receiver<J>) = channel();
                std::thread::Builder::new()
                    .name(format!("mcp-{}", s.name))
                    .spawn(move || {
                        for line in BufReader::new(out).lines() {
                            let Ok(line) = line else { break };
                            if let Ok(j) = serde_json::from_str::<J>(line.trim()) {
                                if tx.send(j).is_err() {
                                    break;
                                }
                            }
                        }
                    })
                    .ok();
                Wire::Stdio { child, stdin, rx, pending: HashMap::new() }
            }
        };
        let mut c = Client { name: s.name.clone(), spec: s.spec.clone(), wire: Mutex::new(wire), next: AtomicI64::new(1), info: J::Null, tools: Vec::new() };
        let r = c.request(
            "initialize",
            json!({"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "cube-harness", "version": env!("CARGO_PKG_VERSION")}}),
            timeout,
        )?;
        c.info = r;
        c.notify("notifications/initialized", json!({}))?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..20 {
            let r = c.request("tools/list", cursor.as_ref().map_or(json!({}), |cu| json!({"cursor": cu})), timeout)?;
            tools.extend(r["tools"].as_array().cloned().unwrap_or_default());
            cursor = r["nextCursor"].as_str().map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        c.tools = tools;
        Ok(c)
    }

    fn notify(&self, method: &str, params: J) -> Result<()> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        let mut w = self.wire.lock().unwrap();
        match &mut *w {
            Wire::Stdio { stdin, .. } => {
                writeln!(stdin, "{msg}")?;
                stdin.flush()?;
            }
            Wire::Http { url, headers, session } => {
                let mut rq = ureq::post(url).set("Accept", "application/json, text/event-stream").set("Content-Type", "application/json");
                for (k, v) in headers.iter() {
                    rq = rq.set(k, v);
                }
                if let Some(sid) = session.as_ref() {
                    rq = rq.set("Mcp-Session-Id", sid);
                }
                let _ = rq.timeout(Duration::from_secs(15)).send_string(&msg.to_string());
            }
        }
        Ok(())
    }

    pub fn request(&self, method: &str, params: J, timeout: Duration) -> Result<J> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let mut w = self.wire.lock().unwrap();
        let reply = match &mut *w {
            Wire::Stdio { child, stdin, rx, pending } => {
                writeln!(stdin, "{msg}").context("server closed its input")?;
                stdin.flush()?;
                let end = Instant::now() + timeout;
                loop {
                    if let Some(j) = pending.remove(&id) {
                        break j;
                    }
                    let left = end.saturating_duration_since(Instant::now());
                    match rx.recv_timeout(left) {
                        Ok(j) => {
                            if let Some(rid) = j["id"].as_i64() {
                                if j.get("method").is_some() {
                                    // a request from the server (sampling, roots, ping): answer "not supported"
                                    let e = json!({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not supported by cube-harness"}});
                                    let _ = writeln!(stdin, "{e}");
                                    let _ = stdin.flush();
                                } else if rid == id {
                                    break j;
                                } else {
                                    pending.insert(rid, j);
                                }
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => bail!("no answer to {method} within {:.0}s", timeout.as_secs_f64()),
                        Err(RecvTimeoutError::Disconnected) => {
                            let code = child.try_wait().ok().flatten().map(|s| s.to_string()).unwrap_or_else(|| "running".into());
                            bail!("server stopped ({code}) - see data\\logs\\mcp_{}.log", self.name)
                        }
                    }
                }
            }
            Wire::Http { url, headers, session } => {
                let mut rq = ureq::post(url).set("Accept", "application/json, text/event-stream").set("Content-Type", "application/json");
                for (k, v) in headers.iter() {
                    rq = rq.set(k, v);
                }
                if let Some(sid) = session.as_ref() {
                    rq = rq.set("Mcp-Session-Id", sid);
                }
                let r = rq.timeout(timeout).send_string(&msg.to_string()).map_err(|e| anyhow!("{url}: {e}"))?;
                if let Some(sid) = r.header("Mcp-Session-Id") {
                    *session = Some(sid.to_string());
                }
                let ct = r.header("Content-Type").unwrap_or("").to_string();
                let body = r.into_string()?;
                let msgs = if ct.contains("text/event-stream") { sse_messages(&body) } else { serde_json::from_str::<J>(&body).map(|j| if j.is_array() { j.as_array().unwrap().clone() } else { vec![j] }).unwrap_or_default() };
                msgs.into_iter().find(|m| m["id"].as_i64() == Some(id)).ok_or_else(|| anyhow!("no reply to {method} in the server's answer"))?
            }
        };
        if let Some(e) = reply.get("error") {
            bail!("{}", e["message"].as_str().unwrap_or(&e.to_string()));
        }
        Ok(reply["result"].clone())
    }

    pub fn call(&self, tool: &str, args: &J) -> String {
        let args = if args.is_object() { args.clone() } else { json!({}) };
        match self.request("tools/call", json!({"name": tool, "arguments": args}), Duration::from_secs(300)) {
            Ok(r) => format_result(&r),
            Err(e) => format!("error: MCP server '{}': {e:#}", self.name),
        }
    }
}

/// Windows: npx / uvx and friends are .cmd files, which CreateProcess cannot start by name - go through cmd /c.
fn command(cmd: &str) -> Command {
    #[cfg(windows)]
    {
        let lower = cmd.to_ascii_lowercase();
        if !lower.ends_with(".exe") && !cmd.contains(['\\', '/']) {
            let mut c = Command::new("cmd");
            c.arg("/c").arg(cmd);
            return c;
        }
    }
    Command::new(cmd)
}

/// A tools/call result as text for the model: text parts joined, other parts named; isError -> "error: ...".
pub fn format_result(r: &J) -> String {
    let mut parts = Vec::new();
    for c in r["content"].as_array().cloned().unwrap_or_default() {
        match c["type"].as_str().unwrap_or("") {
            "text" => parts.push(c["text"].as_str().unwrap_or("").to_string()),
            "resource" => parts.push(c["resource"]["text"].as_str().map(str::to_string).unwrap_or_else(|| format!("[resource {}]", c["resource"]["uri"].as_str().unwrap_or("")))),
            "resource_link" => parts.push(format!("[link {} {}]", c["name"].as_str().unwrap_or(""), c["uri"].as_str().unwrap_or(""))),
            t => parts.push(format!("[{t} content, {} bytes]", c["data"].as_str().map_or(0, |d| d.len() * 3 / 4))),
        }
    }
    if parts.is_empty() {
        if let Some(s) = r.get("structuredContent") {
            parts.push(s.to_string());
        }
    }
    let text = parts.join("\n");
    if r["isError"].as_bool().unwrap_or(false) {
        format!("error: {text}")
    } else {
        text
    }
}

// ------------------------------------------------------------------ registry (servers outlive tool reloads)

pub enum Conn {
    Up(Arc<Client>),
    Failed(String),
    Starting,
}

fn registry() -> &'static Mutex<HashMap<String, (J, Arc<Mutex<Conn>>)>> {
    static R: OnceLock<Mutex<HashMap<String, (J, Arc<Mutex<Conn>>)>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn stop(name: &str) {
    registry().lock().unwrap().remove(name);
}

/// Start (or keep) every enabled server of data/mcp.json; waits up to `wait` for them to come up. Servers no longer
/// configured, disabled or changed are stopped (changed ones restart).
pub fn ensure(p: &Paths, wait: Duration) -> Vec<(Server, Arc<Mutex<Conn>>)> {
    let servers = load_config(p);
    let mut out = Vec::new();
    {
        let mut reg = registry().lock().unwrap();
        // artifact servers (art-*) are started on demand and kept; config servers follow data/mcp.json
        reg.retain(|n, (spec, _)| n.starts_with("art-") || servers.iter().any(|s| &s.name == n && &s.spec == spec && !s.disabled()));
        for s in servers.iter().filter(|s| !s.disabled()) {
            let slot = match reg.get(&s.name) {
                Some((_, c)) => c.clone(),
                None => {
                    let c = Arc::new(Mutex::new(Conn::Starting));
                    reg.insert(s.name.clone(), (s.spec.clone(), c.clone()));
                    let (p2, s2, c2) = (p.clone(), s.clone(), c.clone());
                    std::thread::spawn(move || {
                        let r = Client::connect(&p2, &s2, Duration::from_secs(60));
                        *c2.lock().unwrap() = match r {
                            Ok(cl) => Conn::Up(Arc::new(cl)),
                            Err(e) => Conn::Failed(format!("{e:#}")),
                        };
                    });
                    c
                }
            };
            out.push((s.clone(), slot));
        }
    }
    let end = Instant::now() + wait;
    while Instant::now() < end && out.iter().any(|(_, c)| matches!(*c.lock().unwrap(), Conn::Starting)) {
        std::thread::sleep(Duration::from_millis(50));
    }
    out
}

// ------------------------------------------------------------------ MCP-enabled artifacts

/// The MCP server an artifact declares in its .artifact.json: "mcp": {"command": ..., "args": [...], "env": {...}}, or
/// "mcp": true for its main file (python for .py, node for .js/.mjs). Runs in the artifact's folder, with data/lib (the
/// cube_mcp.py helper) on PYTHONPATH.
pub fn artifact_server(p: &Paths, dir: &std::path::Path, name: &str, meta: &J, python: &str) -> Option<Server> {
    let m = &meta["mcp"];
    if m.is_null() || m == &J::Bool(false) {
        return None;
    }
    let mut spec = if m.is_object() && (m.get("command").is_some() || m.get("url").is_some()) {
        m.clone()
    } else {
        let main = meta["main"].as_str().unwrap_or("server.py");
        let mut cmd: Vec<String> = if main.ends_with(".js") || main.ends_with(".mjs") { vec!["node".into()] } else { python.split_whitespace().map(str::to_string).collect() };
        if cmd.is_empty() {
            cmd.push("python".into());
        }
        let c0 = cmd.remove(0);
        cmd.push(main.to_string());
        json!({"command": c0, "args": cmd})
    };
    if spec.get("url").is_none() {
        spec["cwd"] = json!(dir.to_string_lossy());
        if !spec["env"].is_object() {
            spec["env"] = json!({});
        }
        let lib = p.data.join("lib");
        let pp = match std::env::var_os("PYTHONPATH") {
            Some(x) => format!("{}{}{}", lib.display(), if cfg!(windows) { ";" } else { ":" }, x.to_string_lossy()),
            None => lib.display().to_string(),
        };
        spec["env"]["PYTHONPATH"] = json!(pp);
        spec["env"]["PYTHONIOENCODING"] = json!("utf-8");
    }
    Some(Server { name: format!("art-{}", clean(name)), spec })
}

/// Start (or reuse) an artifact's MCP server and return its tools (waits up to `wait` for it to come up).
pub fn activate(p: &Paths, s: &Server, wait: Duration) -> Result<Vec<Arc<dyn Tool>>, String> {
    let slot = {
        let mut reg = registry().lock().unwrap();
        match reg.get(&s.name) {
            Some((spec, c)) if spec == &s.spec && !matches!(*c.lock().unwrap(), Conn::Failed(_)) => c.clone(),
            _ => {
                let c = Arc::new(Mutex::new(Conn::Starting));
                reg.insert(s.name.clone(), (s.spec.clone(), c.clone()));
                let (p2, s2, c2) = (p.clone(), s.clone(), c.clone());
                std::thread::spawn(move || {
                    let r = Client::connect(&p2, &s2, Duration::from_secs(60));
                    *c2.lock().unwrap() = match r {
                        Ok(cl) => Conn::Up(Arc::new(cl)),
                        Err(e) => Conn::Failed(format!("{e:#}")),
                    };
                });
                c
            }
        }
    };
    let end = Instant::now() + wait;
    loop {
        match &*slot.lock().unwrap() {
            Conn::Up(cl) => {
                return Ok(cl
                    .tools
                    .iter()
                    .map(|t| {
                        Arc::new(McpTool { server: s.name.clone(), tool: t["name"].as_str().unwrap_or("").to_string(), desc: t["description"].as_str().unwrap_or("").to_string(), schema: t["inputSchema"].clone(), client: cl.clone() }) as Arc<dyn Tool>
                    })
                    .collect())
            }
            Conn::Failed(e) => return Err(e.clone()),
            Conn::Starting if Instant::now() > end => return Err(format!("not up after {:.0} s", wait.as_secs_f64())),
            Conn::Starting => {}
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The stdlib-only helper model-written artifact servers import (`from cube_mcp import tool, serve`).
pub const CUBE_MCP_PY: &str = r#"# cube_mcp - a minimal MCP server over stdio (Python standard library only), written by cube-harness.
#
#   from cube_mcp import tool, serve
#
#   @tool("add", "Add two numbers", {"a": {"type": "number"}, "b": {"type": "number"}})
#   def add(a, b):
#       return a + b
#
#   serve("calculator")
#
# A tool returns a str (or anything json-serialisable); raising an exception reports an error to the model.
import json, sys, traceback

_TOOLS = {}

def tool(name, description, properties=None, required=None):
    def deco(fn):
        schema = {"type": "object", "properties": properties or {}}
        if required:
            schema["required"] = list(required)
        _TOOLS[name] = (fn, {"name": name, "description": description, "inputSchema": schema})
        return fn
    return deco

def _send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

def serve(name="cube-artifact", version="1.0"):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if "id" not in m:
            continue
        mid, method, params = m["id"], m.get("method", ""), m.get("params") or {}
        try:
            if method == "initialize":
                r = {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": name, "version": version}}
            elif method == "tools/list":
                r = {"tools": [spec for _, spec in _TOOLS.values()]}
            elif method == "tools/call":
                fn, _ = _TOOLS[params["name"]]
                try:
                    out = fn(**(params.get("arguments") or {}))
                    text = out if isinstance(out, str) else json.dumps(out)
                    r = {"content": [{"type": "text", "text": text}]}
                except Exception as e:
                    r = {"content": [{"type": "text", "text": "%s: %s" % (type(e).__name__, e)}], "isError": True}
            elif method == "ping":
                r = {}
            else:
                _send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown method " + method}})
                continue
            _send({"jsonrpc": "2.0", "id": mid, "result": r})
        except Exception:
            _send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": traceback.format_exc()[-800:]}})
"#;

/// Write data/lib/cube_mcp.py when it is missing or older than this build's.
pub fn install_helper(p: &Paths) {
    let f = p.data.join("lib").join("cube_mcp.py");
    if std::fs::read_to_string(&f).ok().as_deref() != Some(CUBE_MCP_PY) {
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let _ = std::fs::write(&f, CUBE_MCP_PY);
    }
}

/// State of each configured server for the Capabilities page: (server, "connected · N tools" / "starting" / error, tools).
pub fn status(p: &Paths) -> Vec<(Server, String, Vec<J>)> {
    let reg = registry().lock().unwrap();
    let mut servers = load_config(p);
    for (n, (spec, _)) in reg.iter().filter(|(n, _)| n.starts_with("art-")) {
        servers.push(Server { name: n.clone(), spec: spec.clone() });
    }
    servers
        .into_iter()
        .map(|s| {
            let (st, tools) = if s.disabled() {
                ("off".to_string(), Vec::new())
            } else {
                match reg.get(&s.name).map(|x| x.1.clone()) {
                    None => ("not started".to_string(), Vec::new()),
                    Some(c) => match &*c.lock().unwrap() {
                        Conn::Up(cl) => (format!("connected · {} tools", cl.tools.len()), cl.tools.clone()),
                        Conn::Failed(e) => (format!("failed: {e}"), Vec::new()),
                        Conn::Starting => ("starting ...".to_string(), Vec::new()),
                    },
                }
            };
            (s, st, tools)
        })
        .collect()
}

/// One MCP tool as a harness tool.
pub struct McpTool {
    pub server: String,
    pub tool: String,
    pub desc: String,
    pub schema: J,
    pub client: Arc<Client>,
}

impl Tool for McpTool {
    fn name(&self) -> String {
        format!("mcp__{}__{}", self.server, clean(&self.tool))
    }
    fn description(&self) -> String {
        format!("[MCP {}] {}", self.server, self.desc)
    }
    fn parameters(&self) -> J {
        if self.schema.is_object() {
            self.schema.clone()
        } else {
            json!({"type": "object", "properties": {}})
        }
    }
    fn run(&self, args: &J) -> String {
        self.client.call(&self.tool, args)
    }
    fn builtin(&self) -> bool {
        false
    }
}

/// The tools of every connected server (waits up to `wait` for servers still starting).
pub fn tools(p: &Paths, wait: Duration) -> Vec<Arc<dyn Tool>> {
    let mut v: Vec<Arc<dyn Tool>> = Vec::new();
    for (s, c) in ensure(p, wait) {
        if let Conn::Up(cl) = &*c.lock().unwrap() {
            for t in &cl.tools {
                v.push(Arc::new(McpTool {
                    server: s.name.clone(),
                    tool: t["name"].as_str().unwrap_or("").to_string(),
                    desc: t["description"].as_str().unwrap_or("").to_string(),
                    schema: t["inputSchema"].clone(),
                    client: cl.clone(),
                }));
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format() {
        let j = json!({"mcpServers": {"fs x": {"command": "npx", "args": ["-y", "srv"]}, "web": {"type": "http", "url": "https://h/mcp"}, "bad": {"x": 1}}});
        let s = parse_servers(&j);
        assert_eq!(s.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), vec!["fs_x", "web"]);
        assert_eq!(s[0].kind(), "stdio");
        assert_eq!(s[0].line(), "npx -y srv");
        assert_eq!(s[1].kind(), "http");
        assert_eq!(format_result(&json!({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})), "a\nb");
        assert_eq!(format_result(&json!({"isError": true, "content": [{"type": "text", "text": "nope"}]})), "error: nope");
        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{}}\n\n";
        assert_eq!(sse_messages(sse)[0]["id"], 3);
    }

    /// A real stdio round trip against a tiny Python MCP server (skipped when Python is missing).
    #[test]
    fn stdio_round_trip() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(py) = crate::tools::external::python_cmd("") else { return };
        let d = std::env::temp_dir().join(format!("cube_mcp_{}", std::process::id()));
        std::fs::create_dir_all(d.join("data/logs")).unwrap();
        let srv = d.join("srv.py");
        std::fs::write(
            &srv,
            r#"import sys, json
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize": r = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "t", "version": "1"}}
    elif m["method"] == "tools/list": r = {"tools": [{"name": "add", "description": "add two numbers", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}]}
    elif m["method"] == "tools/call": r = {"content": [{"type": "text", "text": str(m["params"]["arguments"]["a"] + m["params"]["arguments"]["b"])}]}
    else: r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#,
        )
        .unwrap();
        let p = Paths { root: d.clone(), data: d.join("data") };
        let mut args: Vec<String> = py[1..].to_vec();
        args.push(srv.to_string_lossy().into_owned());
        std::fs::write(config_path(&p), json!({"mcpServers": {"calc": {"command": py[0], "args": args}}}).to_string()).unwrap();
        let ts = tools(&p, Duration::from_secs(10));
        assert_eq!(ts.len(), 1);
        assert_eq!(ts[0].name(), "mcp__calc__add");
        assert_eq!(ts[0].run(&json!({"a": 2, "b": 40})), "42");
        assert!(status(&p)[0].1.starts_with("connected · 1 tools"));
        stop("calc");
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod artifact_tests {
    use super::*;

    /// An artifact whose main file is a cube_mcp server: mcp_enable starts it, its tools join the session at once, a skill
    /// made for it starts it when read, and consecutive calls reach the same running server (it keeps state).
    #[test]
    fn mcp_enabled_artifact_through_a_skill() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(py) = crate::tools::external::python_cmd("") else { return };
        let py = py.join(" ");
        let d = std::env::temp_dir().join(format!("cube_mcpart_{}", std::process::id()));
        let p = Paths { root: d.clone(), data: d.join("data") };
        p.ensure_dirs();
        let t = crate::tools::Tools::load(&p, &py);
        let srv = "from cube_mcp import tool, serve\nN = [0]\n@tool('bump', 'add to a counter', {'by': {'type': 'integer'}})\ndef bump(by=1):\n    N[0] += by\n    return 'counter=%d' % N[0]\nserve('counter')\n";
        assert!(t.run("artifact", &json!({"action": "create", "name": "counter", "type": "python", "content": srv})).contains("counter"));
        let r = t.run("artifact", &json!({"action": "mcp_enable", "name": "counter"}));
        assert!(r.contains("mcp__art-counter__bump"), "{r}");
        assert!(t.is_extra("mcp__art-counter__bump"));
        assert_eq!(t.run("mcp__art-counter__bump", &json!({"by": 2})), "counter=2");
        assert_eq!(t.run("mcp__art-counter__bump", &json!({"by": 3})), "counter=5");
        // a skill made for the artifact: reading it (re)starts the server if needed and lists the tools
        let w = t.run("harness_dev", &json!({"action": "write_skill", "name": "use-counter", "description": "count things", "body": "Call bump.", "artifact": "counter"}));
        assert!(w.contains("saved"), "{w}");
        let r = t.run("skill", &json!({"action": "read", "name": "use-counter"}));
        assert!(r.contains("artifact 'counter' is running") && r.contains("mcp__art-counter__bump"), "{r}");
        assert_eq!(t.run("mcp__art-counter__bump", &json!({})), "counter=6");
        stop("art-counter");
        let _ = std::fs::remove_dir_all(&d);
    }
}
