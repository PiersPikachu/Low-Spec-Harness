//! The window's frame: navigation rail, page sub-tabs, the right side panel (artifact / web reader / terminal), the
//! status bar with the engine's numbers, the command palette (Ctrl+K) and keyboard shortcuts.

use crate::chat::{CARD, LINE};
use crate::{App, Job, Tab, ACCENT, ASST, BAD, DIM, TOOL};
use eframe::egui::{self, Color32, RichText, ScrollArea, TextEdit};
use serde_json::json;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Dock {
    #[default]
    Artifact,
    Web,
    Terminal,
}

#[derive(Default)]
pub struct WebState {
    pub input: String,
    pub page: Option<cube_core::reader::Page>,
    pub back: Vec<String>,
    pub busy: bool,
    pub err: String,
}

#[derive(Default)]
pub struct TermState {
    pub cmd: String,
    pub log: String,
    pub busy: bool,
    pub history: Vec<String>,
    pub hpos: usize,
}

#[derive(Default)]
pub struct UiState {
    pub show_sessions: bool,
    pub show_dock: bool,
    pub dock_tab: Dock,
    pub palette: bool,
    pub pal_q: String,
    pub pal_sel: usize,
    pub conv_q: String,
    pub focus_search: bool,
    pub focus_input: bool,
    pub md: egui_commonmark::CommonMarkCache,
    pub web: WebState,
    pub term: TermState,
    /// last reply's numbers: (prompt tokens, reply tokens, decode tok/s)
    pub last: Option<(u64, u64, f64)>,
    pub vram: Option<(usize, usize)>,
    pub vram_at: Option<Instant>,
    pub set_q: String,
    pub set_sec: usize,
    pub mcp_paste: String,
    pub mcp_sel: Option<String>,
    pub mcp_msg: String,
    pub wh: Option<cube_core::webhooks::Listener>,
    pub wh_err: String,
    pub wh_queue: std::collections::VecDeque<cube_core::webhooks::Delivery>,
    pub wh_log: Vec<String>,
    pub wh_new: (String, String, String),
    pub lib_q: String,
}

/// The rail's sections and the pages in each.
pub const SECTIONS: [(&str, &str, &[(Tab, &str)]); 4] = [
    ("💬", "Chat", &[(Tab::Messages, "Chat")]),
    ("📚", "Library", &[(Tab::Artifacts, "Artifacts")]),
    ("📦", "Models", &[(Tab::Models, "Models"), (Tab::Folders, "Model folders"), (Tab::Optimizer, "Optimizer")]),
    ("🔌", "Capabilities", &[(Tab::Plugins, "Tools & plugins"), (Tab::Mcp, "MCP servers"), (Tab::Skills, "Skills"), (Tab::Compressor, "Skill compressor"), (Tab::Webhooks, "Webhooks")]),
];

fn section_of(t: Tab) -> Option<usize> {
    SECTIONS.iter().position(|s| s.2.iter().any(|p| p.0 == t))
}

/// The loaded model's name, short.
pub fn short_model(a: &App) -> String {
    if a.model_label == "no model loaded" {
        let v = a.cfg.str("vault");
        let n = std::path::Path::new(&v).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or(v);
        return if n.is_empty() { "no model selected".into() } else { format!("{n} (not loaded)") };
    }
    a.model_label.split(" - ").next().unwrap_or(&a.model_label).to_string()
}

/// "120 tokens in 3.1s, 38.5 tok/s decode, stop: eos; prompt 812 tokens (...)" -> (812, 120, 38.5)
pub fn parse_stats(s: &str) -> Option<(u64, u64, f64)> {
    let num_before = |key: &str| -> Option<f64> {
        let i = s.find(key)?;
        s[..i].trim_end().rsplit(|c: char| c == ' ' || c == ',' || c == ';').next()?.parse().ok()
    };
    let out = s.split_whitespace().next()?.parse::<u64>().ok()?;
    let tok_s = num_before(" tok/s").unwrap_or(0.0);
    let i = s.find("prompt ")? + 7;
    let prompt = s[i..].split_whitespace().next()?.parse::<u64>().ok()?;
    Some((prompt, out, tok_s))
}

pub fn rail(a: &mut App, ctx: &egui::Context) {
    egui::SidePanel::left("rail").exact_width(66.0).resizable(false).frame(egui::Frame::new().fill(Color32::from_rgb(0x17, 0x18, 0x1b)).inner_margin(egui::Margin::symmetric(4, 8))).show(ctx, |ui| {
        ui.vertical_centered(|ui| {
            logo(ui, 30.0).on_hover_text("Cube Harness");
            ui.add_space(10.0);
            let cur = section_of(a.tab);
            for (i, (icon, name, pages)) in SECTIONS.iter().enumerate() {
                if rail_button(ui, icon, name, cur == Some(i)).clicked() {
                    if cur == Some(i) && i == 0 {
                        a.ui.show_sessions = !a.ui.show_sessions;
                    } else if cur != Some(i) {
                        a.tab = pages[0].0;
                    }
                }
            }
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                ui.add_space(4.0);
                if rail_button(ui, "⚙", "Settings", a.tab == Tab::Config).on_hover_text("Ctrl+,").clicked() {
                    a.tab = Tab::Config;
                }
                if rail_button(ui, "⌘", "Commands", a.ui.palette).on_hover_text("Ctrl+K").clicked() {
                    a.ui.palette = true;
                }
            });
        });
    });
}

/// The harness's mark: an isometric cube in the accent colour.
pub fn logo(ui: &mut egui::Ui, size: f32) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let c = rect.center();
    let rad = size * 0.46;
    let pt = |deg: f32| c + egui::vec2(deg.to_radians().cos(), -deg.to_radians().sin()) * rad;
    let (top, ur, lr, bot, ll, ul) = (pt(90.0), pt(30.0), pt(-30.0), pt(-90.0), pt(-150.0), pt(150.0));
    let p = ui.painter();
    let shade = |f: f32| Color32::from_rgb((ACCENT.r() as f32 * f) as u8, (ACCENT.g() as f32 * f) as u8, (ACCENT.b() as f32 * f) as u8);
    p.add(egui::Shape::convex_polygon(vec![top, ur, c, ul], shade(1.0), egui::Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![ul, c, bot, ll], shade(0.72), egui::Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![c, ur, lr, bot], shade(0.5), egui::Stroke::NONE));
    r
}

fn rail_button(ui: &mut egui::Ui, icon: &str, label: &str, on: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(58.0, 50.0), egui::Sense::click());
    let p = ui.painter();
    if on {
        p.rect_filled(rect.shrink(2.0), 8.0, Color32::from_rgb(0x2c, 0x31, 0x3d));
        p.rect_filled(egui::Rect::from_min_size(rect.left_top() + egui::vec2(0.0, 12.0), egui::vec2(3.0, 26.0)), 2.0, ACCENT);
    } else if r.hovered() {
        p.rect_filled(rect.shrink(2.0), 8.0, Color32::from_rgb(0x24, 0x26, 0x2b));
    }
    let col = if on { Color32::WHITE } else { Color32::from_gray(170) };
    p.text(rect.center() - egui::vec2(0.0, 7.0), egui::Align2::CENTER_CENTER, icon, egui::FontId::proportional(19.0), col);
    p.text(rect.center() + egui::vec2(0.0, 14.0), egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(10.0), col);
    ui.add_space(2.0);
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Sub-tabs of the current section (only when it has more than one page).
pub fn subnav(a: &mut App, ctx: &egui::Context) {
    let Some(si) = section_of(a.tab) else { return };
    let pages = SECTIONS[si].2;
    if pages.len() < 2 {
        return;
    }
    egui::TopBottomPanel::top("subnav").frame(egui::Frame::new().fill(ctx.style().visuals.panel_fill).inner_margin(egui::Margin { left: 12, right: 12, top: 8, bottom: 4 })).show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(SECTIONS[si].1).size(16.0).strong());
            ui.add_space(14.0);
            for (t, n) in pages {
                if ui.selectable_label(a.tab == *t, RichText::new(*n)).clicked() {
                    a.tab = *t;
                }
            }
        });
    });
}

pub fn status_bar(a: &mut App, ctx: &egui::Context) {
    // VRAM only once a model uses CUDA (the first query would start CUDA otherwise); refreshed every 3 s
    if a.ui.vram_at.map_or(true, |t| t.elapsed().as_secs_f64() > 3.0) {
        a.ui.vram_at = Some(Instant::now());
        let gpu_in_use = a.how.contains("GPU") || a.how.contains("VRAM");
        a.ui.vram = if gpu_in_use { cube_gpu::vram() } else { None };
    }
    egui::TopBottomPanel::bottom("status").frame(egui::Frame::new().fill(Color32::from_rgb(0x17, 0x18, 0x1b)).inner_margin(egui::Margin::symmetric(10, 4))).show(ctx, |ui| {
        ui.horizontal(|ui| {
            let chip = |ui: &mut egui::Ui, t: String, col: Color32, hover: &str| {
                egui::Frame::new().fill(CARD).corner_radius(4.0).inner_margin(egui::Margin::symmetric(6, 1)).show(ui, |ui| {
                    ui.label(RichText::new(t).color(col).small());
                })
                .response
                .on_hover_text(hover);
            };
            let loaded = a.model_label != "no model loaded";
            chip(ui, format!("⏺ {}", short_model(a)), if loaded { ASST } else { DIM }, &a.model_label.clone());
            let ctx_n = a.cfg.i64("ctx").max(1) as u64;
            if let Some((p, o, ts)) = a.ui.last {
                let used = p + o;
                let pct = used as f64 / ctx_n as f64;
                chip(ui, format!("ctx {} / {} ({:.0}%)", used, ctx_n, pct * 100.0), if pct > 0.9 { BAD } else if pct > 0.7 { TOOL } else { DIM }, "tokens in the last prompt + reply, against the context length");
                if ts > 0.0 {
                    chip(ui, format!("{ts:.2} tok/s"), DIM, "decode speed of the last reply");
                }
            } else {
                chip(ui, format!("ctx {ctx_n}"), DIM, "context length (tokens)");
            }
            if let Some((free, total)) = a.ui.vram {
                let used = total.saturating_sub(free) as f64 / 1e9;
                chip(ui, format!("VRAM {:.1}/{:.1} GB", used, total as f64 / 1e9), DIM, "used / total, as the driver reports it");
            }
            let keel = a.cfg.str("keel");
            let plain = if a.cfg.bool("kv16") { "KV fp16" } else { "KV fp32" };
            let kv = if keel.eq_ignore_ascii_case("auto") {
                // what the loaded model's auto decided, from its "how" line
                match a.how.split("KEEL KV codec ").nth(1).and_then(|r| r.split_whitespace().next()) {
                    Some(sp) => format!("KV KEEL {sp} (auto)"),
                    None if a.how.contains("KEEL auto: off") => format!("{plain} (KEEL auto: off)"),
                    None => "KV KEEL auto".into(),
                }
            } else if !keel.is_empty() && keel != "off" {
                format!("KV KEEL {keel}")
            } else {
                plain.into()
            };
            chip(ui, kv, DIM, "KV cache format (Settings > Memory)");
            let pol = a.cfg.str("artifact_run_by_model");
            chip(ui, format!("run: {}", if pol.is_empty() { "off" } else { &pol }), if pol == "auto" { TOOL } else { DIM }, "may the model run artifact code: off / ask / auto");
            if a.ui.wh.is_some() {
                chip(ui, format!("webhooks :{}", a.ui.wh.as_ref().unwrap().port), DIM, "webhook listener on 127.0.0.1");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(&a.status).color(DIM).small()).truncate()).on_hover_text(&a.status);
                if a.busy {
                    ui.spinner();
                }
            });
        });
    });
}

// ------------------------------------------------------------------ right side panel

pub fn dock(a: &mut App, ctx: &egui::Context) {
    if !a.ui.show_dock {
        return;
    }
    egui::SidePanel::right("dock").resizable(true).default_width(440.0).width_range(280.0..=900.0).show(ctx, |ui| {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            for (d, n) in [(Dock::Artifact, "📄 Artifact"), (Dock::Web, "🌐 Web"), (Dock::Terminal, "▶ Terminal")] {
                if ui.selectable_label(a.ui.dock_tab == d, n).clicked() {
                    a.ui.dock_tab = d;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("🗙").on_hover_text("Close (Ctrl+J)").clicked() {
                    a.ui.show_dock = false;
                }
            });
        });
        ui.separator();
        match a.ui.dock_tab {
            Dock::Artifact => dock_artifact(a, ui),
            Dock::Web => dock_web(a, ui),
            Dock::Terminal => dock_term(a, ui),
        }
    });
}

fn dock_artifact(a: &mut App, ui: &mut egui::Ui) {
    let Some(n) = a.t.art_name.clone() else {
        ui.label(RichText::new("No artifact open. The model's artifacts open here while it writes them; pick one in the Library.").color(DIM));
        let names = a.t.art_names.clone();
        ScrollArea::vertical().show(ui, |ui| {
            for (n, t, ty) in names {
                if ui.link(format!("{}  [{ty}]", if t.is_empty() { &n } else { &t })).clicked() {
                    crate::tabs::art_show(a, &n, false);
                }
            }
        });
        return;
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new(&a.t.art_head).strong());
        if a.t.art_live {
            ui.spinner();
            ui.label(RichText::new("model writing").color(TOOL).small());
        }
    });
    ui.horizontal_wrapped(|ui| {
        let files = a.t.art_files.clone();
        for f in files {
            if ui.selectable_label(a.t.art_path.as_deref() == Some(&f), RichText::new(&f).small()).clicked() {
                crate::tabs::art_show_file(a, &f);
            }
        }
    });
    ui.horizontal(|ui| {
        if ui.small_button("Open in Library").clicked() {
            a.tab = Tab::Artifacts;
        }
        let arts = a.tools().artifacts.clone();
        if ui.small_button("Open in browser").clicked() {
            let d = arts.root.join(&n);
            let m = arts.meta(&d);
            let rel = a.t.art_path.clone().filter(|p| p.to_lowercase().ends_with(".html")).or_else(|| m["main"].as_str().map(str::to_string)).unwrap_or_default();
            if d.join(&rel).is_file() {
                let _ = open::that_detached(d.join(rel));
            } else {
                a.status = "this artifact has no HTML file".into();
            }
        }
        if ui.small_button("Copy").clicked() {
            a.ctx.copy_text(a.t.art_text.clone());
        }
        ui.checkbox(&mut a.t.art_follow, RichText::new("follow the model").small());
    });
    ui.separator();
    ScrollArea::both().id_salt("dockart").auto_shrink([false; 2]).stick_to_bottom(a.t.art_live).show(ui, |ui| {
        let md = a.t.art_path.as_deref().map_or(false, |p| p.ends_with(".md"));
        if md && !a.t.art_live {
            let t = a.t.art_text.clone();
            egui_commonmark::CommonMarkViewer::new().show(ui, &mut a.ui.md, &t);
        } else {
            ui.add(egui::Label::new(RichText::new(&a.t.art_text).monospace().size(12.0)).extend());
        }
    });
}

pub fn web_go(a: &mut App, target: String) {
    let t = target.trim().to_string();
    if t.is_empty() {
        return;
    }
    if let Some(p) = &a.ui.web.page {
        if !p.url.starts_with("search:") || a.ui.web.back.last() != Some(&p.url) {
            a.ui.web.back.push(p.url.clone());
        }
    }
    a.ui.web.input = t.clone();
    a.ui.web.busy = true;
    a.ui.web.err.clear();
    let (tx, ctx) = (a.jtx.clone(), a.ctx.clone());
    std::thread::spawn(move || {
        let r = if let Some(q) = t.strip_prefix("search: ") {
            cube_core::reader::search(q)
        } else if cube_core::reader::looks_like_url(&t) {
            cube_core::reader::fetch(&t)
        } else {
            cube_core::reader::search(&t)
        };
        let _ = tx.send(Job::Web(r.map_err(|e| format!("{e:#}"))));
        ctx.request_repaint();
    });
}

fn dock_web(a: &mut App, ui: &mut egui::Ui) {
    let mut go = None;
    ui.horizontal(|ui| {
        if ui.add_enabled(!a.ui.web.back.is_empty() && !a.ui.web.busy, egui::Button::new("◀")).on_hover_text("Back").clicked() {
            if let Some(u) = a.ui.web.back.pop() {
                a.ui.web.page = None;
                go = Some(u);
            }
        }
        let r = ui.add(TextEdit::singleline(&mut a.ui.web.input).hint_text("URL or search words").desired_width(ui.available_width() - 70.0));
        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || ui.button("Go").clicked() {
            go = Some(a.ui.web.input.clone());
        }
        if a.ui.web.busy {
            ui.spinner();
        }
    });
    if let Some(g) = go {
        web_go(a, g);
    }
    if !a.ui.web.err.is_empty() {
        ui.label(RichText::new(&a.ui.web.err).color(BAD));
    }
    let Some(page) = &a.ui.web.page else {
        ui.add_space(8.0);
        ui.label(RichText::new("Reader view: pages are shown as text with numbered links; scripts don't run. Searches use your SearXNG when it runs, otherwise DuckDuckGo.").color(DIM));
        return;
    };
    let (url, title) = (page.url.clone(), page.title.clone());
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(RichText::new(&title).strong()).truncate());
    });
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(RichText::new(&url).color(DIM).small()).truncate());
        if url.starts_with("http") {
            if ui.small_button("Open in browser").clicked() {
                let _ = open::that_detached(&url);
            }
            if ui.small_button("Send to chat").on_hover_text("Puts the page text into the message box").clicked() {
                let t: String = a.ui.web.page.as_ref().map(|p| p.text.chars().take(12_000).collect()).unwrap_or_default();
                a.input = format!("{}\n\nPage: {url}\n\n{t}", a.input.trim());
                a.ui.focus_input = true;
                a.tab = Tab::Messages;
            }
        }
    });
    ui.separator();
    let mut click = None;
    ScrollArea::vertical().id_salt("webpage").auto_shrink([false; 2]).show(ui, |ui| {
        let p = a.ui.web.page.as_ref().unwrap();
        ui.add(egui::Label::new(RichText::new(&p.text).size(13.0)).wrap());
        if !p.links.is_empty() {
            ui.add_space(8.0);
            egui::CollapsingHeader::new(format!("Links ({})", p.links.len())).default_open(p.url.starts_with("search:")).show(ui, |ui| {
                for (i, (l, u)) in p.links.iter().enumerate() {
                    if ui.link(format!("[{}] {l}", i + 1)).on_hover_text(u).clicked() {
                        click = Some(u.clone());
                    }
                }
            });
        }
    });
    if let Some(u) = click {
        web_go(a, u);
    }
}

pub fn term_run(a: &mut App) {
    let cmd = a.ui.term.cmd.trim().to_string();
    if cmd.is_empty() || a.ui.term.busy {
        return;
    }
    a.ui.term.history.push(cmd.clone());
    a.ui.term.hpos = a.ui.term.history.len();
    a.ui.term.cmd.clear();
    a.ui.term.busy = true;
    a.ui.term.log += &format!("\n> {cmd}\n");
    let (tx, ctx, dir) = (a.jtx.clone(), a.ctx.clone(), a.p.workspace());
    std::thread::spawn(move || {
        use std::io::{BufRead, BufReader};
        #[cfg(windows)]
        let mut c = {
            use std::os::windows::process::CommandExt;
            let mut c = std::process::Command::new("cmd");
            c.arg("/C").raw_arg(&cmd).creation_flags(0x0800_0000);
            c
        };
        #[cfg(not(windows))]
        let mut c = {
            let mut c = std::process::Command::new("sh");
            c.arg("-c").arg(&cmd);
            c
        };
        let _ = std::fs::create_dir_all(&dir);
        c.current_dir(&dir).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).stdin(std::process::Stdio::null());
        match c.spawn() {
            Ok(mut ch) => {
                let err = ch.stderr.take().unwrap();
                let (tx2, ctx2) = (tx.clone(), ctx.clone());
                let t = std::thread::spawn(move || {
                    for l in BufReader::new(err).lines().map_while(Result::ok) {
                        let _ = tx2.send(Job::Term(format!("{l}\n")));
                        ctx2.request_repaint();
                    }
                });
                for l in BufReader::new(ch.stdout.take().unwrap()).lines().map_while(Result::ok) {
                    let _ = tx.send(Job::Term(format!("{l}\n")));
                    ctx.request_repaint();
                }
                let _ = t.join();
                let code = ch.wait().map(|s| s.code().unwrap_or(-1)).unwrap_or(-1);
                let _ = tx.send(Job::TermDone(code));
            }
            Err(e) => {
                let _ = tx.send(Job::Term(format!("cannot start: {e}\n")));
                let _ = tx.send(Job::TermDone(-1));
            }
        }
        ctx.request_repaint();
    });
}

fn dock_term(a: &mut App, ui: &mut egui::Ui) {
    // the model's artifact runs first, when there is one
    let arts = a.tools().artifacts.clone();
    let running = arts.running.lock().unwrap().clone();
    let last = a.t.art_name.as_ref().and_then(|n| arts.last_run.lock().unwrap().get(n).cloned());
    if running.is_some() || last.is_some() {
        egui::CollapsingHeader::new(RichText::new(match (&running, &last) {
            (Some(r), _) => format!("artifact run: {r} …"),
            (None, Some(l)) => format!("artifact run: {}", l.status()),
            _ => String::new(),
        }).color(if running.is_some() { TOOL } else { DIM }))
        .default_open(true)
        .show(ui, |ui| {
            let text = match (&running, &last) {
                (Some(_), _) => arts.live_out.lock().unwrap().clone(),
                (None, Some(l)) => format!("{}{}", if l.error.is_empty() { String::new() } else { format!("{}\n", l.error) }, l.output),
                _ => String::new(),
            };
            ScrollArea::vertical().id_salt("termart").max_height(200.0).stick_to_bottom(true).show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(text).monospace().small()).wrap());
            });
        });
        ui.separator();
    }
    ui.label(RichText::new(format!("Shell in {}", a.p.workspace().display())).color(DIM).small());
    let h = ui.available_height() - 48.0;
    egui::Frame::new().fill(Color32::from_rgb(0x12, 0x13, 0x15)).corner_radius(6.0).inner_margin(6.0).show(ui, |ui| {
        ScrollArea::vertical().id_salt("termlog").max_height(h.max(60.0)).auto_shrink([false; 2]).stick_to_bottom(true).show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(if a.ui.term.log.is_empty() { "(output appears here)" } else { &a.ui.term.log }).monospace().size(12.0).color(Color32::from_gray(210))).wrap());
        });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("❯").monospace().color(ACCENT));
        let r = ui.add(TextEdit::singleline(&mut a.ui.term.cmd).font(egui::TextStyle::Monospace).desired_width((ui.available_width() - 130.0).max(80.0)).hint_text("command"));
        if r.has_focus() {
            let (up, down) = ui.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown)));
            let h = &a.ui.term.history;
            if up && a.ui.term.hpos > 0 {
                a.ui.term.hpos -= 1;
                a.ui.term.cmd = h[a.ui.term.hpos].clone();
            } else if down && a.ui.term.hpos + 1 < h.len() {
                a.ui.term.hpos += 1;
                a.ui.term.cmd = h[a.ui.term.hpos].clone();
            }
        }
        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || ui.add_enabled(!a.ui.term.busy, egui::Button::new("Run")).clicked() {
            term_run(a);
            r.request_focus();
        }
        if a.ui.term.busy {
            ui.spinner();
        } else if ui.small_button("Clear").clicked() {
            a.ui.term.log.clear();
        }
    });
}

// ------------------------------------------------------------------ command palette and shortcuts

struct Cmd {
    label: String,
    hint: String,
    run: Box<dyn Fn(&mut App)>,
}

fn commands(a: &App) -> Vec<Cmd> {
    let mut v: Vec<Cmd> = Vec::new();
    let c = |label: &str, hint: &str, f: Box<dyn Fn(&mut App)>| Cmd { label: label.into(), hint: hint.into(), run: f };
    v.push(c("New chat", "Ctrl+N", Box::new(|a| {
        a.tab = Tab::Messages;
        a.new_chat();
    })));
    v.push(c("Search chats", "Ctrl+Shift+F", Box::new(|a| {
        a.tab = Tab::Messages;
        a.ui.show_sessions = true;
        a.ui.focus_search = true;
    })));
    v.push(c("Toggle chat list", "Ctrl+B", Box::new(|a| a.ui.show_sessions = !a.ui.show_sessions)));
    v.push(c("Toggle side panel", "Ctrl+J", Box::new(|a| a.ui.show_dock = !a.ui.show_dock)));
    v.push(c("Open web reader", "side panel", Box::new(|a| {
        a.ui.show_dock = true;
        a.ui.dock_tab = Dock::Web;
    })));
    v.push(c("Open terminal", "side panel", Box::new(|a| {
        a.ui.show_dock = true;
        a.ui.dock_tab = Dock::Terminal;
    })));
    v.push(c("Load model", "", Box::new(|a| a.load_model())));
    v.push(c("Unload model", "", Box::new(|a| a.unload_model())));
    v.push(c("Export this chat as Markdown", "", Box::new(|a| {
        if let Some(cv) = a.conv.clone() {
            crate::chat::session_action(a, "export", cv);
        }
    })));
    v.push(c("Pin / unpin this chat", "", Box::new(|a| {
        if let Some(cv) = a.conv.clone() {
            crate::chat::session_action(a, "pin", cv);
        }
    })));
    for (_, sec, pages) in SECTIONS.iter() {
        for (t, n) in pages.iter() {
            let t = *t;
            v.push(c(&format!("Go to {sec}: {n}"), "", Box::new(move |a| a.tab = t)));
        }
    }
    v.push(c("Go to Settings", "Ctrl+,", Box::new(|a| a.tab = Tab::Config)));
    v.push(c("Toggle thinking (think setting)", "", Box::new(|a| {
        let on = !a.cfg.bool("think");
        a.cfg.set("think", json!(on));
        a.save_cfg();
        crate::tabs::config_fill(a);
        a.status = format!("thinking {}", if on { "on" } else { "off" });
    })));
    for (n, _) in cube_core::paths::find_vaults(&a.p, &a.cfg).into_iter().take(40) {
        let n2 = n.clone();
        v.push(c(&format!("Use model: {n}"), "sets the vault; loads on the next message", Box::new(move |a| {
            a.cfg.set("vault", json!(n2.clone()));
            a.save_cfg();
            crate::tabs::config_fill(a);
            a.status = format!("model set to {n2} - it loads with the next message");
        })));
    }
    for cv in a.convs.iter().take(60) {
        let id = cv["id"].clone();
        v.push(c(&format!("Open chat: {}", cv["title"].as_str().unwrap_or("")), "", Box::new(move |a| {
            if let Some(x) = a.convs.iter().find(|x| x["id"] == id).cloned() {
                if !a.busy {
                    a.conv = Some(x);
                    a.tab = Tab::Messages;
                }
            }
        })));
    }
    for s in &a.skills {
        let n = s.name.clone();
        v.push(c(&format!("Insert skill /{n}"), "into the message box", Box::new(move |a| {
            a.input = format!("/{n} {}", a.input);
            a.tab = Tab::Messages;
            a.ui.focus_input = true;
        })));
    }
    v
}

/// Words of the query all appear in the label (any order, case-insensitive).
fn fuzzy(label: &str, q: &str) -> bool {
    let l = label.to_lowercase();
    q.to_lowercase().split_whitespace().all(|w| l.contains(w))
}

pub fn palette(a: &mut App, ctx: &egui::Context) {
    if !a.ui.palette {
        return;
    }
    let cmds = commands(a);
    let q = a.ui.pal_q.clone();
    let hits: Vec<&Cmd> = cmds.iter().filter(|c| fuzzy(&c.label, &q)).take(12).collect();
    let (up, down, enter, esc) = ctx.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown), i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
    if down {
        a.ui.pal_sel = (a.ui.pal_sel + 1).min(hits.len().saturating_sub(1));
    }
    if up {
        a.ui.pal_sel = a.ui.pal_sel.saturating_sub(1);
    }
    a.ui.pal_sel = a.ui.pal_sel.min(hits.len().saturating_sub(1));
    let mut run: Option<usize> = if enter && !hits.is_empty() { Some(a.ui.pal_sel) } else { None };
    let mut close = esc;
    egui::Area::new(egui::Id::new("palette_bg")).order(egui::Order::Foreground).fixed_pos(egui::pos2(0.0, 0.0)).show(ctx, |ui| {
        let r = ui.allocate_rect(ctx.screen_rect(), egui::Sense::click());
        ui.painter().rect_filled(ctx.screen_rect(), 0.0, Color32::from_black_alpha(110));
        if r.clicked() {
            close = true;
        }
    });
    egui::Window::new("palette").title_bar(false).resizable(false).order(egui::Order::Foreground).anchor(egui::Align2::CENTER_TOP, [0.0, 90.0]).fixed_size([560.0, 0.0]).frame(egui::Frame::window(&ctx.style()).fill(Color32::from_rgb(0x26, 0x28, 0x2d)).stroke(egui::Stroke::new(1.0_f32, LINE)).corner_radius(10.0)).show(ctx, |ui| {
        let r = ui.add(TextEdit::singleline(&mut a.ui.pal_q).hint_text("Type a command, a chat or a model …").desired_width(f32::INFINITY).font(egui::TextStyle::Heading));
        r.request_focus();
        if r.changed() {
            a.ui.pal_sel = 0;
        }
        ui.separator();
        for (i, c) in hits.iter().enumerate() {
            let sel = i == a.ui.pal_sel;
            let resp = ui.horizontal(|ui| {
                let l = ui.selectable_label(sel, RichText::new(&c.label).size(14.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(&c.hint).color(DIM).small());
                });
                l
            });
            if resp.inner.clicked() {
                run = Some(i);
            }
        }
        if hits.is_empty() {
            ui.label(RichText::new("nothing matches").color(DIM));
        }
    });
    if let Some(i) = run {
        let label = hits[i].label.clone();
        if let Some(c) = cmds.iter().find(|c| c.label == label) {
            (c.run)(a);
        }
        close = true;
    }
    if close {
        a.ui.palette = false;
        a.ui.pal_q.clear();
        a.ui.pal_sel = 0;
    }
}

pub fn shortcuts(a: &mut App, ctx: &egui::Context) {
    use egui::{Key, KeyboardShortcut as KS, Modifiers as M};
    let hit = |k: KS| ctx.input_mut(|i| i.consume_shortcut(&k));
    if hit(KS::new(M::COMMAND, Key::K)) {
        a.ui.palette = !a.ui.palette;
    }
    if hit(KS::new(M::COMMAND | M::SHIFT, Key::F)) {
        a.tab = Tab::Messages;
        a.ui.show_sessions = true;
        a.ui.focus_search = true;
    }
    if hit(KS::new(M::COMMAND, Key::N)) {
        a.tab = Tab::Messages;
        a.new_chat();
        a.ui.focus_input = true;
    }
    if hit(KS::new(M::COMMAND, Key::Comma)) {
        a.tab = Tab::Config;
    }
    if hit(KS::new(M::COMMAND, Key::B)) {
        a.ui.show_sessions = !a.ui.show_sessions;
    }
    if hit(KS::new(M::COMMAND, Key::J)) {
        a.ui.show_dock = !a.ui.show_dock;
    }
    if a.busy && hit(KS::new(M::NONE, Key::Escape)) && !a.ui.palette {
        a.stop_runs();
        a.worker.request_stop();
        a.status = "stopping after the current step ... (Esc)".into();
    }
}

// ------------------------------------------------------------------ webhooks

/// Start or stop the webhook listener to match the 'webhooks_on' setting.
pub fn webhooks_sync(a: &mut App) {
    let want = a.cfg.bool("webhooks_on");
    if want && a.ui.wh.is_none() {
        let (tx, rx) = std::sync::mpsc::channel::<cube_core::webhooks::Delivery>();
        match cube_core::webhooks::start(&a.p, tx) {
            Ok(l) => {
                a.ui.wh_err.clear();
                a.ui.wh = Some(l);
                let (jtx, ctx) = (a.jtx.clone(), a.ctx.clone());
                std::thread::spawn(move || {
                    for d in rx {
                        if jtx.send(Job::Hook(d)).is_err() {
                            break;
                        }
                        ctx.request_repaint();
                    }
                });
            }
            Err(e) => a.ui.wh_err = format!("{e:#}"),
        }
    } else if !want {
        if let Some(l) = a.ui.wh.take() {
            l.stop();
        }
    }
}

/// Run the next queued webhook delivery when the model is free: a new chat with the delivery's prompt.
pub fn webhooks_pump(a: &mut App) {
    if a.busy || a.ui.wh_queue.is_empty() {
        return;
    }
    let d = a.ui.wh_queue.pop_front().unwrap();
    let keep = a.conv.clone();
    let mut c = cube_core::convs::new_conversation(&a.cfg.str("vault"));
    c["title"] = json!(format!("Webhook: {}", d.route));
    c["webhook"] = json!(d.route);
    let _ = cube_core::convs::save(&a.p.conversations(), &mut c);
    a.conv = Some(c);
    a.input = d.prompt;
    a.send();
    a.ui.wh_log.push(format!("{} · {} · started", chrono_now(), d.route));
    if a.tab != Tab::Messages {
        // keep what the user was looking at; the chat list shows the new chat
        let _ = keep;
    }
}

fn chrono_now() -> String {
    let t = cube_core::convs::now_f() as i64;
    format!("{:02}:{:02}:{:02} UTC", (t / 3600) % 24, (t / 60) % 60, t % 60)
}

#[cfg(test)]
mod tests {
    #[test]
    fn stats_line_parses() {
        let s = "120 tokens in 3.1s, 38.512 tok/s decode, stop: eos; prompt 812 tokens (40 new, read in 0.4s)";
        assert_eq!(super::parse_stats(s), Some((812, 120, 38.512)));
        assert_eq!(super::parse_stats("force-stopped"), None);
        assert!(super::fuzzy("Go to Models: Model folders", "mod fold"));
        assert!(!super::fuzzy("New chat", "model"));
    }
}
