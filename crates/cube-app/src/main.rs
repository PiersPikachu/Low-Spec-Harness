//! Cube Harness — the window (egui). A navigation rail (Chat, Library, Models, Capabilities, Settings), a chat list,
//! the chat with folded tool-call logs, a right side panel (artifact, web reader, terminal) and a status bar.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod caps;
mod chat;
mod compressor_tab;
mod optimizer_tab;
mod shell;
mod vault_move;
mod tabs;
mod worker;

use cube_core::paths::{Config, Paths};
use cube_core::session::Event;
use cube_core::tools::Tools;
use eframe::egui::{self, Color32};
use serde_json::{json, Value as J};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use worker::{Cmd, Msg, Worker};

pub const ACCENT: Color32 = Color32::from_rgb(0x7a, 0xa2, 0xff);
pub const DIM: Color32 = Color32::from_rgb(0x94, 0x9b, 0xa4);
pub const TOOL: Color32 = Color32::from_rgb(0xc9, 0xa2, 0x6b);
pub const ASST: Color32 = Color32::from_rgb(0x8f, 0xd1, 0x9e);
pub const THINK: Color32 = Color32::from_rgb(0x8a, 0x8f, 0x99);
pub const BAD: Color32 = Color32::from_rgb(0xe0, 0x6c, 0x75);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Messages,
    Artifacts,
    Models,
    Folders,
    Config,
    Plugins,
    Skills,
    Compressor,
    Optimizer,
    Mcp,
    Webhooks,
}

/// Messages from background jobs (hub search, install, tune, folder measure/move) to the window.
pub enum Job {
    /// Optimizer tab: log lines, status, done
    Opt(optimizer_tab::OptJob),
    Log(Tab, String),
    Found(Vec<cube_core::hub::Found>, cube_core::hub::Hw),
    Assessed(cube_core::hub::Assessment),
    Done(Tab),
    Status(String),
    /// SearXNG state for the Config tab
    Searx(cube_core::searxng::Status),
    /// web reader: a page or search results
    Web(Result<cube_core::reader::Page, String>),
    /// terminal output / exit code
    Term(String),
    TermDone(i32),
    /// a webhook delivery to run
    Hook(cube_core::webhooks::Delivery),
}

/// One item of the activity tree shown while a reply runs.
#[derive(Clone, Default)]
pub struct ActItem {
    pub label: String,
    pub status: String,
    pub detail: String,
}
#[derive(Clone, Default)]
pub struct Round {
    pub n: i64,
    pub status: String,
    pub items: Vec<ActItem>,
    pub think: Option<usize>,
    pub call: Option<usize>,
}

/// The reply being streamed.
#[derive(Default)]
pub struct Live {
    pub model: String,
    pub rounds: Vec<Round>,
    /// (kind, text) pieces in arrival order: "think", "answer", "tool", "head"
    pub parts: Vec<(String, String)>,
    pub answer: String,
    pub think: String,
    pub started: Option<std::time::Instant>,
}

pub struct App {
    pub p: Paths,
    pub cfg: Config,
    pub tab: Tab,
    pub status: String,
    pub worker: Worker,
    pub tools: Arc<Mutex<Arc<Tools>>>,
    pub skills: Vec<cube_core::skills::Skill>,
    pub busy: bool,
    pub forced: bool,
    pub model_label: String,
    pub banner: String,
    pub how: String,
    // messages
    pub convs: Vec<J>,
    pub conv: Option<J>,
    pub input: String,
    pub live: Option<Live>,
    pub detail: Option<(String, String)>,
    pub rename: Option<String>,
    pub confirm: Option<(String, String, tabs::Confirm)>,
    // jobs
    pub jtx: Sender<Job>,
    pub jrx: Receiver<Job>,
    pub t: tabs::State,
    /// a run the model asked for, waiting for the user's answer ("ask" setting)
    pub approval: Arc<Mutex<Option<(String, Sender<bool>)>>>,
    /// the shell: panels, palette, side panel, web reader, terminal, webhooks
    pub ui: shell::UiState,
    pub ctx: egui::Context,
}

impl App {
    fn new(cc: &eframe::CreationContext) -> App {
        let p = Paths::discover();
        p.ensure_dirs();
        seed_data(&p);
        // a fresh clone, or a harness folder moved / copied since it last ran: make the settings fit this folder
        let setup_note = if cube_core::setup::needed(&p) {
            match cube_core::setup::first_time(&p) {
                Ok(lines) => {
                    let n = lines.iter().filter(|l| l.starts_with("moved") || l.starts_with("reset") || l.contains("removed")).count();
                    Some(format!("set up for this folder ({}): {n} setting(s) changed - first_time_setup.bat lists them", p.root.display()))
                }
                Err(e) => Some(format!("setup for this folder failed: {e}")),
            }
        } else {
            None
        };
        let cfg = Config::load(&p);
        let lock_ok = instance_lock();
        style(&cc.egui_ctx);
        let tools = Arc::new(Mutex::new(Arc::new(Tools::load(&p, &cfg.str("python")))));
        let worker = Worker::start(p.clone(), tools.clone(), cc.egui_ctx.clone());
        let (jtx, jrx) = channel();
        let mut a = App {
            skills: cube_core::skills::load(&p.skills()),
            p,
            cfg,
            tab: Tab::Messages,
            status: if !lock_ok { "WARNING: another Cube Harness window is open - each loads its own model into the same RAM and VRAM; close one".into() } else if let Some(n) = setup_note.clone() { n } else if lock_ok { "ready - no model loaded".into() } else { "WARNING: another Cube Harness window is open - each loads its own model into the same RAM and VRAM; close one".into() },
            worker,
            tools,
            busy: false,
            forced: false,
            model_label: "no model loaded".into(),
            banner: String::new(),
            how: String::new(),
            convs: Vec::new(),
            conv: None,
            input: String::new(),
            live: None,
            detail: None,
            rename: None,
            confirm: None,
            jtx,
            jrx,
            t: tabs::State::default(),
            approval: Arc::new(Mutex::new(None)),
            ui: shell::UiState { show_sessions: true, ..Default::default() },
            ctx: cc.egui_ctx.clone(),
        };
        shell::webhooks_sync(&mut a);
        a.configure_tools();
        a.refresh_convs(true);
        tabs::init(&mut a);
        // smoke tests: open an artifact (and run one of its commands) at startup
        if let Ok(n) = std::env::var("CUBE_HARNESS_SHOW_ARTIFACT") {
            a.tab = Tab::Artifacts;
            tabs::artifacts_refresh(&mut a);
            tabs::art_show(&mut a, &n, false);
            if let Ok(c) = std::env::var("CUBE_HARNESS_RUN") {
                let arts = a.tools().artifacts.clone();
                let pref = a.cfg.bool("artifact_sandbox");
                a.t.art_job = Some((n.clone(), c.clone(), std::thread::spawn(move || arts.run_command(&n, &c, pref))));
            }
        }
        // smoke tests and screenshots: open pages / panels at startup, e.g. CUBE_HARNESS_PAGE=settings:3 or chat,dock-web
        if let Ok(pg) = std::env::var("CUBE_HARNESS_PAGE") {
            for part in pg.split(',').map(str::trim) {
                let (k, arg) = part.split_once(':').unwrap_or((part, ""));
                match k {
                    "chat" => a.tab = Tab::Messages,
                    "library" => a.tab = Tab::Artifacts,
                    "models" => a.tab = Tab::Models,
                    "folders" => a.tab = Tab::Folders,
                    "optimizer" => a.tab = Tab::Optimizer,
                    "plugins" => a.tab = Tab::Plugins,
                    "mcp" => a.tab = Tab::Mcp,
                    "skills" => a.tab = Tab::Skills,
                    "compressor" => a.tab = Tab::Compressor,
                    "webhooks" => a.tab = Tab::Webhooks,
                    "settings" => {
                        a.tab = Tab::Config;
                        a.ui.set_sec = arg.parse().unwrap_or(0);
                    }
                    "palette" => {
                        a.ui.palette = true;
                        a.ui.pal_q = arg.to_string();
                    }
                    "search" => a.ui.conv_q = arg.to_string(),
                    "dock-art" | "dock-web" | "dock-term" => {
                        a.ui.show_dock = true;
                        a.ui.dock_tab = match k {
                            "dock-web" => shell::Dock::Web,
                            "dock-term" => shell::Dock::Terminal,
                            _ => shell::Dock::Artifact,
                        };
                        if k == "dock-web" && !arg.is_empty() {
                            shell::web_go(&mut a, arg.to_string());
                        }
                        if k == "dock-term" && !arg.is_empty() {
                            a.ui.term.cmd = arg.to_string();
                            shell::term_run(&mut a);
                        }
                    }
                    "conv" => {
                        if let Some(c) = a.convs.iter().find(|c| c["title"].as_str().map_or(false, |t| t.contains(arg))).cloned() {
                            a.conv = Some(c);
                        }
                    }
                    "nosessions" => a.ui.show_sessions = false,
                    _ => {}
                }
            }
        }
        // smoke tests: send one message at startup
        if let Ok(m) = std::env::var("CUBE_HARNESS_AUTOSEND") {
            a.input = m;
            a.send();
        }
        a
    }

    pub fn tools(&self) -> Arc<Tools> {
        self.tools.lock().unwrap().clone()
    }

    pub fn reload_tools(&mut self) {
        *self.tools.lock().unwrap() = Arc::new(Tools::load(&self.p, &self.cfg.str("python")));
        self.configure_tools();
    }

    /// The settings for running artifact code, and how the model's runs get approved.
    pub fn configure_tools(&self) {
        let t = self.tools();
        let model = match self.cfg.str("artifact_run_by_model").as_str() {
            m @ ("ask" | "auto") => m.to_string(),
            _ => "off".to_string(),
        };
        *t.artifacts.policy.lock().unwrap() = cube_core::tools::artifact::RunPolicy { model, sandbox: self.cfg.bool("artifact_sandbox") };
        let pend = self.approval.clone();
        *t.artifacts.approver.lock().unwrap() = Some(Arc::new(move |q: &str| {
            let (tx, rx) = channel();
            *pend.lock().unwrap() = Some((q.to_string(), tx));
            // unanswered for 10 minutes counts as no
            let ok = rx.recv_timeout(std::time::Duration::from_secs(600)).unwrap_or(false);
            *pend.lock().unwrap() = None;
            ok
        }));
    }

    /// Stop / Force stop: also stops artifact code that is running and declines a pending approval.
    pub fn stop_runs(&self) {
        self.tools().artifacts.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some((_, tx)) = self.approval.lock().unwrap().take() {
            let _ = tx.send(false);
        }
    }

    pub fn save_cfg(&mut self) {
        if let Err(e) = self.cfg.save(&self.p) {
            self.status = format!("cannot save settings: {e}");
        }
    }

    pub fn refresh_convs(&mut self, select_first: bool) {
        self.convs = cube_core::convs::list(&self.p.conversations());
        if select_first {
            // the most recent chat, pinned or not (the list puts pinned chats first)
            if let Some(c) = self.convs.iter().max_by(|a, b| a["updated"].as_f64().unwrap_or(0.0).partial_cmp(&b["updated"].as_f64().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal)) {
                self.conv = Some(c.clone());
            } else {
                self.new_chat();
            }
        }
    }

    pub fn new_chat(&mut self) {
        if self.busy {
            return;
        }
        let mut c = cube_core::convs::new_conversation(&self.cfg.str("vault"));
        let _ = cube_core::convs::save(&self.p.conversations(), &mut c);
        self.conv = Some(c);
        self.convs = cube_core::convs::list(&self.p.conversations());
    }

    pub fn save_conv(&mut self) {
        if let Some(c) = self.conv.as_mut() {
            let _ = cube_core::convs::save(&self.p.conversations(), c);
        }
        let id = self.conv.as_ref().map(|c| c["id"].clone());
        self.convs = cube_core::convs::list(&self.p.conversations());
        if let Some(id) = id {
            if let Some(c) = self.convs.iter().find(|c| c["id"] == id) {
                self.conv = Some(c.clone());
            }
        }
    }

    pub fn system(&self) -> String {
        let mut parts = vec![self.cfg.str("system").trim().to_string()];
        parts.extend(self.skills.iter().filter(|s| s.always_on).map(|s| s.body.clone()));
        parts.into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join("\n\n")
    }

    fn ensure_vault(&mut self) -> bool {
        if self.cfg.str("vault").is_empty() {
            match cube_core::paths::find_vaults(&self.p, &self.cfg).first() {
                Some((n, _)) => {
                    self.cfg.set("vault", json!(n));
                    self.save_cfg();
                }
                None => {
                    self.status = "no vault found - install one in the Models tab or add a model folder".into();
                    return false;
                }
            }
        }
        true
    }

    pub fn load_model(&mut self) {
        if self.busy || !self.ensure_vault() {
            return;
        }
        self.begin();
        let _ = self.worker.tx.send(Cmd::Load(self.cfg.clone()));
    }

    pub fn unload_model(&mut self) {
        if self.busy {
            return;
        }
        let _ = self.worker.tx.send(Cmd::Unload(None));
    }

    pub fn send(&mut self) {
        if self.busy {
            return;
        }
        let typed = self.input.trim().to_string();
        if typed.is_empty() || !self.ensure_vault() {
            return;
        }
        if self.conv.is_none() {
            self.new_chat();
        }
        self.input.clear();
        let (content, used) = cube_core::skills::expand(&typed, &self.skills);
        let vault = self.cfg.str("vault");
        {
            let c = self.conv.as_mut().unwrap();
            c["messages"].as_array_mut().unwrap().push(json!({"role": "user", "content": content, "meta": {"typed": typed, "skills": used}}));
            if c["title"] == "New chat" {
                c["title"] = json!(typed.lines().next().unwrap_or("").chars().take(40).collect::<String>());
            }
            c["vault"] = json!(vault);
        }
        self.save_conv();
        self.run_reply();
    }

    /// Reply to the conversation as it stands (after send, retry or a webhook).
    pub fn run_reply(&mut self) {
        if self.busy || self.conv.is_none() || !self.ensure_vault() {
            return;
        }
        // messages already folded into the conversation memory stay out of the prompt; the memory goes with the reply
        let upto = mem_upto(self.conv.as_ref().unwrap());
        // skills made for MCP-enabled artifacts, used in the last message: their servers start before the reply
        let activate: Vec<String> = {
            let msgs = self.conv.as_ref().unwrap()["messages"].as_array().cloned().unwrap_or_default();
            let used: Vec<String> = msgs.iter().rev().find(|m| m["role"] == "user").and_then(|m| m["meta"]["skills"].as_array().cloned()).unwrap_or_default().iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
            self.skills.iter().filter(|s| used.contains(&s.name)).filter_map(|s| s.artifact.clone()).collect()
        };
        let memory = self.conv.as_ref().unwrap()["memory"]["text"].as_str().map(str::to_string).filter(|_| upto > 0);
        let history: Vec<J> = self.conv.as_ref().unwrap()["messages"]
            .as_array()
            .unwrap()
            .iter()
            .skip(upto)
            .map(|m| {
                let mut m = m.clone();
                if let Some(o) = m.as_object_mut() {
                    o.remove("meta");
                }
                m
            })
            .collect();
        self.begin();
        self.live = Some(Live { started: Some(std::time::Instant::now()), ..Default::default() });
        self.ui.focus_input = true;
        let _ = self.worker.tx.send(Cmd::Reply {
            cfg: self.cfg.clone(),
            history,
            system: self.system(),
            enabled: self.cfg.enabled_plugins(),
            // web research needs several calls (search, open, maybe a link): at least 12 when the web tool is on
            max_rounds: {
                let n = self.cfg.i64("max_tool_rounds").max(0) as usize;
                if self.cfg.enabled_plugins().iter().any(|x| x == "web") { n.max(12) } else { n }
            },
            conv: self.conv.as_ref().and_then(|c| c["id"].as_str()).unwrap_or("").to_string(),
            memory,
            activate,
        });
    }

    fn begin(&mut self) {
        self.busy = true;
        self.forced = false;
        self.worker.stop.store(false, std::sync::atomic::Ordering::SeqCst);
        self.status = "working ...".into();
    }

    fn idle(&mut self) {
        self.busy = false;
    }

    fn on_msg(&mut self, m: Msg) {
        match m {
            Msg::Info(t) => self.status = t.trim().to_string(),
            Msg::Loaded { name, how, banner, secs } => {
                self.model_label = format!("{name} - {how}");
                self.status = format!("{name} - {how}  (ready in {secs:.0}s)");
                self.banner = banner;
                self.how = how;
            }
            Msg::Unloaded => {
                self.model_label = "no model loaded".into();
                self.status = "model unloaded".into();
            }
            Msg::Start(name) => {
                if let Some(l) = self.live.as_mut() {
                    l.model = name;
                }
            }
            Msg::Ev(e) => self.on_event(e),
            Msg::Done(new, stats) => {
                // plugins the model wrote and the user allowed during the reply: keep them on and list them
                let ex: Vec<String> = self.tools().extras().iter().map(|t| t.name()).collect();
                if !ex.is_empty() {
                    let mut en = self.cfg.enabled_plugins();
                    for n in ex {
                        if !en.contains(&n) {
                            en.push(n);
                        }
                    }
                    self.cfg.set("enabled_plugins", json!(en));
                    self.save_cfg();
                    self.reload_tools();
                }
                if let Some(c) = self.conv.as_mut() {
                    c["messages"].as_array_mut().unwrap().extend(new);
                }
                self.save_conv();
                self.live = None;
                self.status = format!("{}  |  last reply: {stats}", self.how);
                if let Some(x) = shell::parse_stats(&stats) {
                    self.ui.last = Some(x);
                }
                self.refresh_after_reply();
                self.idle();
            }
            Msg::Error(e) => {
                if self.live.is_some() {
                    let l = self.live.take().unwrap();
                    if self.forced && (!l.answer.is_empty() || !l.think.is_empty()) {
                        let mut m = json!({"role": "assistant", "content": format!("{}\n[force-stopped]", l.answer.trim()), "meta": {"stats": "force-stopped"}});
                        if !l.think.is_empty() {
                            m["thinking"] = json!(l.think);
                        }
                        if let Some(c) = self.conv.as_mut() {
                            c["messages"].as_array_mut().unwrap().push(m);
                        }
                        self.save_conv();
                    }
                }
                self.tools().artifacts.live_keep();
                self.status = if self.forced { "force-stopped".into() } else { format!("error: {}", e.lines().last().unwrap_or("")) };
                let _ = std::fs::write(self.p.logs().join("harness_error.txt"), &e);
                self.refresh_after_reply();
                self.idle();
            }
            Msg::Idle => self.idle(),
        }
    }

    fn refresh_after_reply(&mut self) {
        self.skills = cube_core::skills::load(&self.p.skills());
        tabs::artifacts_refresh(self);
        tabs::plugins_refresh_pending(self);
    }

    fn on_event(&mut self, e: Event) {
        let mut live_ev: Option<J> = None;
        let mut refresh_art = false;
        if let Event::Act(ev) = &e {
            if ev["ev"] == "memory" {
                // the oldest messages were summarised: they stay in the chat but leave the prompt from now on
                if let Some(c) = self.conv.as_mut() {
                    let upto = mem_upto(c) + ev["dropped"].as_u64().unwrap_or(0) as usize;
                    let batches = c["memory"]["batches"].as_u64().unwrap_or(0) + 1;
                    c["memory"] = json!({"text": ev["text"], "upto": upto, "batches": batches});
                }
                self.save_conv();
            }
            if ev["ev"] == "call" && ev["name"] == "artifact" {
                let n = cube_core::tools::artifact::slug(ev["args"]["name"].as_str().unwrap_or(""));
                if !n.is_empty() {
                    let p = ev["args"]["path"].as_str().map(|p| p.replace('\\', "/").trim_matches('/').to_string()).filter(|p| !p.is_empty());
                    self.t.art_live_target = Some((n, p));
                    if self.cfg.get("dock_auto").as_bool().unwrap_or(true) && self.tab == Tab::Messages {
                        self.ui.show_dock = true;
                        self.ui.dock_tab = shell::Dock::Artifact;
                    }
                }
            }
        }
        self.on_event_inner(e, &mut live_ev, &mut refresh_art);
        if let Some(ev) = live_ev {
            tabs::artifacts_live(self, &ev);
        }
        if refresh_art {
            tabs::artifacts_refresh(self);
        }
    }

    fn on_event_inner(&mut self, e: Event, live_ev: &mut Option<J>, refresh_art: &mut bool) {
        let Some(l) = self.live.as_mut() else { return };
        let push = |l: &mut Live, kind: &str, t: &str| {
            if let Some(last) = l.parts.last_mut() {
                if last.0 == kind {
                    last.1.push_str(t);
                    return;
                }
            }
            l.parts.push((kind.to_string(), t.to_string()));
        };
        match e {
            Event::Thinking(t) => {
                l.think.push_str(&t);
                push(l, "think", &t);
                let all: String = l.parts.iter().rev().take_while(|p| p.0 == "think").map(|p| p.1.clone()).collect();
                let r = cur_round(l);
                let label = format!("○ thinking ({} words)", all.split_whitespace().count());
                let tail: String = all.split_whitespace().collect::<Vec<_>>().join(" ");
                let tail: String = tail.chars().rev().take(70).collect::<Vec<_>>().into_iter().rev().collect();
                match r.think {
                    Some(i) => {
                        r.items[i].label = label;
                        r.items[i].status = tail;
                        r.items[i].detail = all;
                    }
                    None => {
                        r.items.push(ActItem { label, status: tail, detail: all });
                        r.think = Some(r.items.len() - 1);
                    }
                }
            }
            Event::Assistant(t) => {
                l.answer.push_str(&t);
                push(l, "answer", &t);
                cur_round(l).think = None;
            }
            Event::AssistantNext => push(l, "head", ""),
            Event::Tool(t) => push(l, "tool", &t),
            Event::Act(ev) => {
                let k = ev["ev"].as_str().unwrap_or("");
                if k == "round" {
                    if let Some(r) = l.rounds.last_mut() {
                        r.status = "done".into();
                    }
                    l.rounds.push(Round { n: ev["n"].as_i64().unwrap_or(1), status: "working ...".into(), ..Default::default() });
                    return;
                }
                let r = cur_round(l);
                match k {
                    "call_stream" => {
                        let wh = format!("{}{}", ev["target"].as_str().unwrap_or(""), ev["path"].as_str().map(|p| format!("/{p}")).unwrap_or_default());
                        let label = format!("⚙ {} · {} · {wh}", ev["name"].as_str().unwrap_or(""), ev["action"].as_str().unwrap_or("..."));
                        let st = match ev["text"].as_str() {
                            Some(t) => format!("writing ... {} chars", t.chars().count()),
                            None => format!("composing call ... {} chars", ev["chars"]),
                        };
                        let det = ev["text"].as_str().unwrap_or("").to_string();
                        match r.call {
                            Some(i) => {
                                r.items[i].label = label;
                                r.items[i].status = st;
                                if !det.is_empty() {
                                    r.items[i].detail = det.clone();
                                }
                            }
                            None => {
                                r.items.push(ActItem { label, status: st, detail: det.clone() });
                                r.call = Some(r.items.len() - 1);
                            }
                        }
                        if ev["name"] == "artifact" {
                            *live_ev = Some(ev.clone());
                        }
                    }
                    "call" => {
                        let a = &ev["args"];
                        let wh = format!("{}{}", a["name"].as_str().unwrap_or(""), a["path"].as_str().map(|p| format!("/{p}")).unwrap_or_default());
                        let label = format!("⚙ {} · {} · {wh}", ev["name"].as_str().unwrap_or(""), a["action"].as_str().unwrap_or(""));
                        let det = serde_json::to_string_pretty(a).unwrap_or_default();
                        match r.call {
                            Some(i) => {
                                r.items[i].label = label;
                                r.items[i].status = "running ...".into();
                                r.items[i].detail = det;
                            }
                            None => {
                                r.items.push(ActItem { label, status: "running ...".into(), detail: det });
                                r.call = Some(r.items.len() - 1);
                            }
                        }
                    }
                    "result" => {
                        let res = ev["text"].as_str().unwrap_or("").to_string();
                        let ok = !res.starts_with("error");
                        let i = match r.call {
                            Some(i) => i,
                            None => {
                                r.items.push(ActItem { label: format!("⚙ {}", ev["name"].as_str().unwrap_or("")), ..Default::default() });
                                r.items.len() - 1
                            }
                        };
                        let short: String = res.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(70).collect();
                        r.items[i].status = format!("{} {short}", if ok { "✓" } else { "✗" });
                        r.items[i].detail.push_str(&format!("\n\n--- result ---\n{res}"));
                        r.call = None;
                        r.think = None;
                        if ev["name"] == "artifact" {
                            *refresh_art = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn ask(&mut self, title: &str, text: &str, what: tabs::Confirm) {
        self.confirm = Some((title.into(), text.into(), what));
    }
}

fn cur_round(l: &mut Live) -> &mut Round {
    if l.rounds.is_empty() {
        l.rounds.push(Round { n: 1, status: "working ...".into(), ..Default::default() });
    }
    l.rounds.last_mut().unwrap()
}

/// First run: the default skill that teaches the tool-call format.
fn seed_data(p: &Paths) {
    if let Some(d) = p.artifacts().parent() {
        cube_core::runners::seed(&d.join("artifact_types"));
    }
    let f = p.skills().join("tool-calls.md");
    if !f.exists() && std::fs::read_dir(p.skills()).map(|mut r| r.next().is_none()).unwrap_or(true) {
        let _ = std::fs::write(f, include_str!("../assets/tool-calls.md"));
    }
    // files the harness manages: written when missing, replaced when a newer harness ships a different version - unless
    // the user edited them (the marker is gone then: an edited skill loses 'managed:', a copied plugin gets a new name)
    for (dir, name, body, marker) in [
        (p.plugins(), "web.py", include_str!("../assets/web.py"), "managed by cube-harness"),
        (p.skills(), "web-research.md", include_str!("../assets/web-research.md"), "managed: cube-harness"),
    ] {
        let f = dir.join(name);
        let old = std::fs::read_to_string(&f).ok();
        let replace = match &old {
            None => true,
            Some(o) => o != body && o.lines().take(8).any(|l| l.contains(marker)),
        };
        if replace {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&f, body);
        }
    }
}

/// Messages of `c` already folded into its conversation memory.
pub fn mem_upto(c: &J) -> usize {
    let n = c["messages"].as_array().map_or(0, |m| m.len());
    (c["memory"]["upto"].as_u64().unwrap_or(0) as usize).min(n)
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::from_rgb(0x1e, 0x1f, 0x22);
    v.window_fill = Color32::from_rgb(0x2b, 0x2d, 0x31);
    v.extreme_bg_color = Color32::from_rgb(0x31, 0x33, 0x38);
    v.selection.bg_fill = Color32::from_rgb(0x40, 0x45, 0x52);
    v.hyperlink_color = ACCENT;
    ctx.set_visuals(v);
    let mut s = (*ctx.style()).clone();
    s.spacing.item_spacing = egui::vec2(8.0, 6.0);
    s.spacing.button_padding = egui::vec2(10.0, 4.0);
    s.visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    s.visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    s.visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    s.visuals.window_corner_radius = egui::CornerRadius::same(10);
    s.text_styles.insert(egui::TextStyle::Body, egui::FontId::proportional(14.0));
    s.text_styles.insert(egui::TextStyle::Button, egui::FontId::proportional(14.0));
    ctx.set_style(s);
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(m) = self.worker.rx.try_recv() {
            self.on_msg(m);
        }
        while let Ok(j) = self.jrx.try_recv() {
            tabs::on_job(self, j);
        }
        shell::shortcuts(self, ctx);
        shell::webhooks_pump(self);
        shell::rail(self, ctx);
        shell::status_bar(self, ctx);
        shell::subnav(self, ctx);
        if self.tab == Tab::Messages {
            chat::sessions(self, ctx);
            shell::dock(self, ctx);
        }
        match self.tab {
            Tab::Messages => chat::page(self, ctx),
            Tab::Artifacts => tabs::artifacts(self, ctx),
            Tab::Models => tabs::models(self, ctx),
            Tab::Folders => tabs::folders(self, ctx),
            Tab::Config => tabs::config(self, ctx),
            Tab::Plugins => tabs::plugins(self, ctx),
            Tab::Skills => tabs::skills(self, ctx),
            Tab::Compressor => compressor_tab::compressor(self, ctx),
            Tab::Optimizer => optimizer_tab::optimizer(self, ctx),
            Tab::Mcp => caps::mcp(self, ctx),
            Tab::Webhooks => caps::webhooks(self, ctx),
        }
        shell::palette(self, ctx);
        tabs::dialogs(self, ctx);
        if self.tab != Tab::Messages {
            tabs::approval_dialog(self, ctx);
        }
        if self.busy || self.t.hub_busy || self.t.st_busy || self.t.opt.busy || self.t.opt.status_busy || self.t.vm.busy() || self.t.art_job.is_some() || self.approval.lock().unwrap().is_some() || self.ui.web.busy || self.ui.term.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }
}

/// true when this is the only window: holds a localhost port for the life of the process
fn instance_lock() -> bool {
    static L: std::sync::OnceLock<Option<std::net::TcpListener>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::net::TcpListener::bind(("127.0.0.1", 47613)).ok()).is_some()
}

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("Cube Harness").with_inner_size([1360.0, 860.0]).with_min_inner_size([980.0, 620.0]).with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("Cube Harness", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
