//! The tabs of the window, their state, dialogs and background jobs.

use crate::{App, Job, Tab, ACCENT, ASST, BAD, DIM, TOOL};
use cube_core::paths::{self, is_vault};
use eframe::egui::{self, RichText, ScrollArea, TextEdit};
use egui_extras::{Column, TableBuilder};
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub enum Confirm {
    DeleteChat(String),
    DeleteArtifact(String),
    Revert(String, i64),
    Install(String),
    Compress(PathBuf, PathBuf),
    Move(PathBuf, PathBuf),
    RemoveFolder(PathBuf),
    /// SearXNG: stop + uninstall (settings kept)
    UninstallSearxng,
    RemoveCheckpoint(PathBuf),
    /// (vault path, vault name)
    RemoveVault(PathBuf, String),
    Approve(String),
    Discard(String),
    DeleteSkill(String),
    /// Optimizer tab: a step that writes cube files
    Optimizer(cube_core::optimizer::Action),
    /// Models tab: the covered red button (vault move, elevated)
    VaultMove,
}

#[derive(Clone, Debug)]
pub enum PromptKind {
    NewArtifact,
    NewFile,
    RenameChat,
    TestPlugin(String),
}

#[derive(Clone, Debug)]
pub struct Prompt {
    pub title: String,
    pub fields: Vec<(String, String)>,
    pub kind: PromptKind,
}

pub struct FolderRow {
    pub path: PathBuf,
    pub drive: String,
    pub kind: String,
    pub speed: String,
    pub free: String,
    pub models: String,
    pub role: String,
    pub builtin: bool,
}

#[derive(Clone)]
pub struct Installed {
    pub name: String,
    pub path: PathBuf,
    pub size: String,
    pub kind: String,
    pub tuned: String,
}

#[derive(Default)]
pub struct State {
    pub opt: crate::optimizer_tab::OptState,
    pub comp: crate::compressor_tab::CompState,
    pub vm: crate::vault_move::VmState,
    pub prompt: Option<Prompt>,
    pub view: Option<(String, String)>,
    // artifacts
    pub art_names: Vec<(String, String, String)>,
    pub art_name: Option<String>,
    pub art_path: Option<String>,
    pub art_files: Vec<String>,
    pub art_hist: Vec<J>,
    pub art_text: String,
    pub art_head: String,
    pub art_file_label: String,
    pub art_auto: bool,
    pub art_follow: bool,
    pub art_typed: Option<Instant>,
    pub art_session: Option<(String, String, String)>,
    pub art_hist_sel: Option<i64>,
    pub art_live: bool,
    /// (artifact, file) the model was last seen writing; selected when its call completes
    pub art_live_target: Option<(String, Option<String>)>,
    /// a run started from the Artifacts tab: (artifact, command, thread)
    pub art_job: Option<(String, String, std::thread::JoinHandle<cube_core::runners::RunResult>)>,
    /// toolchain checks done in the background: (type, sandbox) -> Ok(version) / Err(what to do)
    pub art_avail: Arc<std::sync::Mutex<HashMap<(String, bool), Result<String, String>>>>,
    // models
    pub hub_q: String,
    pub hub_fit: bool,
    pub hub_hw: String,
    pub hub_res: Vec<cube_core::hub::Found>,
    pub hub_assessed: HashMap<String, cube_core::hub::Assessment>,
    pub hub_sel: Option<String>,
    pub hub_log: String,
    pub hub_busy: bool,
    pub hub_stop: Arc<AtomicBool>,
    pub inst: Vec<Installed>,
    pub inst_sel: Option<PathBuf>,
    pub loc: Vec<cube_core::hub::Local>,
    pub loc_sel: Option<PathBuf>,
    pub loc_dst: Option<PathBuf>,
    pub loc_tune: bool,
    // folders
    pub st_rows: Vec<FolderRow>,
    pub st_sel: Option<PathBuf>,
    pub st_vault: String,
    pub st_dl: String,
    pub st_log: String,
    pub st_busy: bool,
    // config
    pub cf: HashMap<String, String>,
    pub cf_bool: HashMap<String, bool>,
    pub cf_sys: String,
    pub cf_plan: String,
    // SearXNG (Config tab)
    pub sx_status: Option<cube_core::searxng::Status>,
    pub sx_log: String,
    pub sx_busy: bool,
    pub sx_asked: bool,
    // plugins
    pub pl_sel: Option<String>,
    pub pend: Vec<(String, u64, String, String)>,
    pub pend_sel: Option<String>,
    // skills
    pub sk_sel: Option<String>,
    pub sk_old: Option<String>,
    pub sk_name: String,
    pub sk_desc: String,
    pub sk_on: bool,
    pub sk_body: String,
}

pub fn init(a: &mut App) {
    a.t.art_auto = true;
    a.t.art_follow = true;
    a.t.hub_q = "qwen3".into();
    a.t.st_dl = a.cfg.str("hub_download_dir");
    if a.t.st_dl == "null" {
        a.t.st_dl.clear();
    }
    a.t.cf_plan = "The plan for the loaded model appears here after it loads, or press 'Model defaults'.".into();
    artifacts_refresh(a);
    hub_installed(a);
    folders_refresh(a);
    config_fill(a);
    plugins_refresh_pending(a);
}

fn head(ui: &mut egui::Ui, t: &str) {
    ui.label(RichText::new(t).size(15.0).strong());
}

fn open_path(p: &std::path::Path) {
    let _ = open::that_detached(p);
}

// ====================================================================== Artifacts
pub fn artifacts_refresh(a: &mut App) {
    let arts = a.tools().artifacts.clone();
    let _ = std::fs::create_dir_all(&arts.root);
    let mut v: Vec<(String, std::time::SystemTime)> = arts.names().into_iter().map(|n| {
        let t = std::fs::metadata(arts.root.join(&n).join(".artifact.json")).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        (n, t)
    }).collect();
    v.sort_by(|x, y| y.1.cmp(&x.1));
    a.t.art_names = v.into_iter().map(|(n, _)| {
        let m = arts.meta(&arts.root.join(&n));
        (n, m["title"].as_str().unwrap_or("").to_string(), m["type"].as_str().unwrap_or("").to_string())
    }).collect();
    // a refresh happens when a call has completed (or by hand): leave the live view and show what was saved,
    // selecting the artifact and file the model was writing
    let was_live = std::mem::take(&mut a.t.art_live);
    if let Some((n, p)) = a.t.art_live_target.take() {
        if a.t.art_names.iter().any(|x| x.0 == n) {
            a.t.art_name = Some(n);
            if p.is_some() {
                a.t.art_path = p;
            } else if was_live {
                a.t.art_path = None;
            }
        }
    }
    if let Some(n) = a.t.art_name.clone() {
        if a.t.art_names.iter().any(|x| x.0 == n) {
            let keep = a.t.art_path.is_some();
            art_show(a, &n, keep);
        }
    }
}

fn art_autosave(a: &mut App) {
    a.t.art_typed = None;
    let (Some(n), Some(p)) = (a.t.art_name.clone(), a.t.art_path.clone()) else { return };
    let need_new = a.t.art_session.as_ref().map_or(true, |s| s.0 != n || s.1 != p);
    if need_new {
        a.t.art_session = Some((n.clone(), p.clone(), format!("{}", cube_core::convs::now_f() as u64)));
    }
    let sid = a.t.art_session.as_ref().unwrap().2.clone();
    a.status = match a.tools().artifacts.autosave(&n, Some(&p), &a.t.art_text, &sid) {
        Ok(s) => s,
        Err(e) => format!("autosave failed: {e}"),
    };
}

pub fn art_show(a: &mut App, name: &str, keep_file: bool) {
    let arts = a.tools().artifacts.clone();
    let d = arts.root.join(name);
    let m = arts.meta(&d);
    a.t.art_name = Some(name.into());
    a.t.art_head = format!("{}   [{}]   artifacts/{name}   updated {}", m["title"].as_str().unwrap_or(name), m["type"].as_str().unwrap_or(""), m["updated"].as_str().unwrap_or(""));
    a.t.art_files = arts.files(&d);
    a.t.art_hist = m["changes"].as_array().cloned().unwrap_or_default().into_iter().rev().take(200).collect();
    let main = m["main"].as_str().unwrap_or("").to_string();
    let target = if keep_file && a.t.art_path.as_ref().map_or(false, |p| a.t.art_files.contains(p)) {
        a.t.art_path.clone()
    } else if a.t.art_files.contains(&main) {
        Some(main)
    } else {
        a.t.art_files.first().cloned()
    };
    match target {
        Some(t) => art_load(a, &t),
        None => {
            a.t.art_path = None;
            a.t.art_text.clear();
            a.t.art_file_label = "(no files)".into();
        }
    }
}

/// Show one file of the open artifact (the side panel's file chips).
pub fn art_show_file(a: &mut App, rel: &str) {
    art_load(a, rel);
}

fn art_load(a: &mut App, rel: &str) {
    if a.t.art_typed.is_some() {
        art_autosave(a);
    }
    a.t.art_session = None;
    let Some(n) = a.t.art_name.clone() else { return };
    let p = a.tools().artifacts.root.join(&n).join(rel);
    a.t.art_path = Some(rel.into());
    a.t.art_text = match std::fs::read(&p) {
        Ok(b) => String::from_utf8(b).unwrap_or_else(|e| format!("(cannot show this file as text: {e})")),
        Err(e) => format!("(cannot show this file as text: {e})"),
    };
    a.t.art_live = false;
    a.t.art_file_label = format!("{rel}   {} bytes   - edit here and press Save file (versioned, revertible)", std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
}

/// show an artifact file while the model is still writing it (the call's content as decoded so far)
pub fn artifacts_live(a: &mut App, ev: &J) {
    if !a.t.art_follow {
        return;
    }
    let Some(text) = ev["text"].as_str() else { return };
    if a.t.art_typed.is_some() {
        art_autosave(a);
    }
    let arts = a.tools().artifacts.clone();
    let name = cube_core::tools::artifact::slug(ev["target"].as_str().unwrap_or(""));
    let mut rel = ev["path"].as_str().unwrap_or("").replace('\\', "/").trim_matches('/').to_string();
    if !name.is_empty() && arts.root.join(&name).join(".artifact.json").exists() {
        if rel.is_empty() {
            rel = arts.meta(&arts.root.join(&name))["main"].as_str().unwrap_or("").to_string();
        }
        a.t.art_name = Some(name.clone());
        if !rel.is_empty() {
            a.t.art_path = Some(rel.clone());
        }
    }
    if !name.is_empty() {
        a.t.art_live_target = Some((name.clone(), if rel.is_empty() { None } else { Some(rel.clone()) }));
    }
    let verb = match ev["action"].as_str().unwrap_or("") {
        "create" => "creating",
        "write" => "writing",
        "append" => "appending to",
        "edit" => "editing (new text)",
        x => x,
    };
    a.t.art_head = format!("● LIVE  {}{}  -  model is {verb}  ({} chars)", if name.is_empty() { "(new artifact)" } else { &name }, if rel.is_empty() { String::new() } else { format!("/{rel}") }, text.chars().count());
    a.t.art_file_label = "live view of the model's tool call - the file is saved when the call completes".into();
    a.t.art_text = text.to_string();
    a.t.art_live = true;
}

/// Library search: name, title, type, then file names and (small text files) contents.
fn lib_match(root: &std::path::Path, n: &str, t: &str, ty: &str, q: &str) -> bool {
    if n.to_lowercase().contains(q) || t.to_lowercase().contains(q) || ty.to_lowercase().contains(q) {
        return true;
    }
    let d = root.join(n);
    let mut stack = vec![d.clone()];
    let mut seen = 0;
    while let Some(x) = stack.pop() {
        for e in std::fs::read_dir(&x).into_iter().flatten().flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with('.') || name == "history" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            seen += 1;
            if seen > 200 {
                return false;
            }
            if name.contains(q) {
                return true;
            }
            if e.metadata().map_or(false, |m| m.len() < 256 * 1024) {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    if txt.to_lowercase().contains(q) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub fn artifacts(a: &mut App, ctx: &egui::Context) {
    if let Some(t) = a.t.art_typed {
        if a.t.art_auto && t.elapsed().as_secs_f64() > 1.5 {
            art_autosave(a);
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(300));
        }
    }
    egui::SidePanel::left("arts").resizable(true).default_width(270.0).show(ctx, |ui| {
        ui.add_space(6.0);
        if ui.add_sized([ui.available_width(), 28.0], egui::Button::new(RichText::new("+  New artifact").color(ACCENT))).clicked() {
            let kinds: Vec<String> = a.tools().artifacts.kinds().into_iter().map(|k| k.name).collect();
            a.t.prompt = Some(Prompt { title: "New artifact".into(), fields: vec![("Name (e.g. trip-notes)".into(), String::new()), (format!("Type: {}", kinds.join(", ")), "note".into())], kind: PromptKind::NewArtifact });
        }
        ui.horizontal(|ui| {
            if ui.button("Refresh").clicked() {
                artifacts_refresh(a);
            }
            if ui.button("Delete").clicked() {
                if let Some(n) = a.t.art_name.clone() {
                    a.ask("Delete artifact", &format!("Delete artifact '{n}' and all its files and history permanently?"), Confirm::DeleteArtifact(n));
                }
            }
        });
        ui.add(TextEdit::singleline(&mut a.ui.lib_q).hint_text("🔍 Search artifacts (name, title, files)").desired_width(f32::INFINITY));
        ui.separator();
        ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            let mut pick = None;
            let q = a.ui.lib_q.trim().to_lowercase();
            let root = a.tools().artifacts.root.clone();
            for (n, t, ty) in &a.t.art_names {
                if !q.is_empty() && !lib_match(&root, n, t, ty, &q) {
                    continue;
                }
                if ui.selectable_label(a.t.art_name.as_deref() == Some(n), format!("{}  [{ty}]", if t.is_empty() { n } else { t })).clicked() {
                    pick = Some(n.clone());
                }
            }
            if let Some(n) = pick {
                art_show(a, &n, false);
            }
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        head(ui, if a.t.art_head.is_empty() { "no artifact selected - the model creates them with the 'artifact' tool, or press New" } else { &a.t.art_head });
        ui.horizontal(|ui| {
            let arts = a.tools().artifacts.clone();
            if ui.button("Open in browser").clicked() {
                if let Some(n) = &a.t.art_name {
                    let d = arts.root.join(n);
                    let m = arts.meta(&d);
                    let rel = a.t.art_path.clone().filter(|p| p.to_lowercase().ends_with(".html") || p.to_lowercase().ends_with(".htm")).or_else(|| m["main"].as_str().map(str::to_string)).unwrap_or_default();
                    let p = d.join(rel);
                    if p.is_file() {
                        open_path(&p);
                        a.status = format!("opened {} in the browser", p.file_name().unwrap().to_string_lossy());
                    } else {
                        a.status = "This artifact has no HTML file to open.".into();
                    }
                }
            }
            if ui.button("Open folder").clicked() {
                if let Some(n) = &a.t.art_name {
                    open_path(&arts.root.join(n));
                }
            }
            if ui.button("Export .zip").clicked() {
                if let Some(n) = a.t.art_name.clone() {
                    if let Some(dst) = rfd::FileDialog::new().set_file_name(format!("{n}.zip")).add_filter("zip", &["zip"]).save_file() {
                        a.status = match zip_artifact(&arts, &n, &dst) {
                            Ok(()) => format!("exported {n} to {} (current files, no history)", dst.display()),
                            Err(e) => format!("export failed: {e}"),
                        };
                    }
                }
            }
            if ui.button("New file...").clicked() && a.t.art_name.is_some() {
                a.t.prompt = Some(Prompt { title: "New file".into(), fields: vec![("Path inside the artifact (e.g. css/style.css)".into(), String::new())], kind: PromptKind::NewFile });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(RichText::new("Save file").color(ACCENT)).clicked() {
                    if let (Some(n), Some(p)) = (a.t.art_name.clone(), a.t.art_path.clone()) {
                        a.status = arts.act(&json!({"action": "write", "name": n, "path": p, "content": a.t.art_text}));
                        a.t.art_typed = None;
                        artifacts_refresh(a);
                    }
                }
                ui.checkbox(&mut a.t.art_auto, "Autosave");
                ui.checkbox(&mut a.t.art_follow, "Follow the model live");
            });
        });
        art_run_row(a, ui);
        art_output(a, ui);
        egui::SidePanel::left("artfl").resizable(true).default_width(240.0).show_inside(ui, |ui| {
            ui.label(RichText::new("Files").color(DIM));
            let mut pick = None;
            ScrollArea::vertical().id_salt("artfiles").max_height((ui.available_height() - 230.0).max(80.0)).show(ui, |ui| {
                for f in &a.t.art_files {
                    if ui.selectable_label(a.t.art_path.as_deref() == Some(f), RichText::new(f).monospace()).clicked() {
                        pick = Some(f.clone());
                    }
                }
            });
            if let Some(f) = pick {
                art_load(a, &f);
            }
            ui.label(RichText::new("History (newest first)").color(DIM));
            ScrollArea::vertical().id_salt("arthist").max_height(160.0).show(ui, |ui| {
                for c in &a.t.art_hist {
                    let n = c["n"].as_i64().unwrap_or(0);
                    let t = c["time"].as_str().unwrap_or("");
                    let t = if t.len() >= 16 { &t[5..16] } else { t };
                    if ui.selectable_label(a.t.art_hist_sel == Some(n), RichText::new(format!("#{n} {t} {} {}", c["action"].as_str().unwrap_or(""), c["path"].as_str().unwrap_or(""))).monospace().small()).clicked() {
                        a.t.art_hist_sel = Some(n);
                    }
                }
            });
            if ui.button("Revert selected change").clicked() {
                if let (Some(n), Some(v)) = (a.t.art_name.clone(), a.t.art_hist_sel) {
                    a.ask("Revert", &format!("Restore the file as it was before change #{v}? (The current version stays in the history.)"), Confirm::Revert(n, v));
                }
            }
        });
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.label(RichText::new(&a.t.art_file_label).color(DIM).small());
            ScrollArea::both().id_salt("arted").auto_shrink([false; 2]).show(ui, |ui| {
                let rows = ((ui.available_height() / 15.0) as usize).max(10);
                let r = ui.add(TextEdit::multiline(&mut a.t.art_text).code_editor().desired_width(f32::INFINITY).desired_rows(rows));
                if r.changed() && !a.t.art_live {
                    a.t.art_typed = Some(Instant::now());
                }
            });
        });
    });
}

/// The selected artifact's type, and whether its code runs in the sandbox.
fn art_kind(a: &App) -> Option<(cube_core::runners::Kind, bool)> {
    let n = a.t.art_name.as_ref()?;
    let arts = a.tools().artifacts.clone();
    let m = arts.meta(&arts.root.join(n));
    let k = arts.kind(m["type"].as_str().unwrap_or("code"))?;
    let inside = k.in_sandbox(a.cfg.bool("artifact_sandbox"));
    Some((k, inside))
}

/// Run / Build / Test ... for the selected artifact, where it runs, and whether its tools are installed.
fn art_run_row(a: &mut App, ui: &mut egui::Ui) {
    // a run started here has finished: show its result, pick up the files it made
    if a.t.art_job.as_ref().map_or(false, |j| j.2.is_finished()) {
        let (_, _, h) = a.t.art_job.take().unwrap();
        if let Ok(r) = h.join() {
            a.status = r.status();
        }
        artifacts_refresh(a);
    }
    let Some((k, inside)) = art_kind(a) else { return };
    let Some(name) = a.t.art_name.clone() else { return };
    let arts = a.tools().artifacts.clone();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("{}:", k.title)).color(DIM));
        if !k.runnable() {
            ui.label(RichText::new("files only - nothing to run").color(DIM).small());
            return;
        }
        let key = (k.name.clone(), inside);
        let avail = a.t.art_avail.lock().unwrap().get(&key).cloned();
        if avail.is_none() {
            // checking runs a program (up to a few seconds): never on the window's thread
            let (m, k2) = (a.t.art_avail.clone(), k.clone());
            m.lock().unwrap().insert(key.clone(), Err("checking the tools ...".into()));
            std::thread::spawn(move || {
                let r = cube_core::runners::available(&k2, inside);
                m.lock().unwrap().insert((k2.name.clone(), inside), r);
            });
        }
        let ready = matches!(avail, Some(Ok(_)));
        let running = a.t.art_job.is_some() || arts.running.lock().unwrap().is_some();
        for c in k.command_names(inside) {
            let label = format!("{}{}", c[..1].to_uppercase(), &c[1..]);
            if ui.add_enabled(ready && !running, egui::Button::new(RichText::new(label).color(ACCENT))).clicked() {
                if a.t.art_typed.is_some() {
                    art_autosave(a); // run what is on screen
                }
                let (arts2, n2, c2, pref) = (arts.clone(), name.clone(), c.clone(), a.cfg.bool("artifact_sandbox"));
                a.status = format!("{name}: running '{c}' {} ...", if inside { "in the sandbox" } else { "on this PC" });
                a.t.art_job = Some((name.clone(), c.clone(), std::thread::spawn(move || arts2.run_command(&n2, &c2, pref))));
            }
        }
        if running && ui.button("Stop").clicked() {
            arts.stop.store(true, Ordering::Relaxed);
        }
        if !k.open.is_empty() {
            let f = arts.root.join(&name).join(&k.open);
            if ui.add_enabled(f.is_file(), egui::Button::new(format!("Open {}", k.open))).on_disabled_hover_text("build it first").clicked() {
                open_path(&f);
            }
        }
        let mut sb = a.cfg.bool("artifact_sandbox");
        let fixed = k.linux_only || k.windows_only;
        let r = ui.add_enabled(!fixed, egui::Checkbox::new(&mut sb, "in the sandbox"));
        let r = r.on_hover_text(if k.linux_only {
            "this type always runs in the Linux sandbox"
        } else if k.windows_only {
            "this type runs on this PC only"
        } else {
            "run in the WSL sandbox (cube-sandbox): files are copied in and results copied back; the code cannot touch anything else on Windows"
        });
        if r.changed() {
            a.cfg.set("artifact_sandbox", json!(sb));
            a.save_cfg();
            a.configure_tools();
        }
        match &avail {
            Some(Ok(v)) => ui.label(RichText::new(format!("ready: {v}")).color(DIM).small()),
            Some(Err(e)) => ui.label(RichText::new(e).color(if e.starts_with("checking") { DIM } else { BAD }).small()),
            None => ui.label(RichText::new("checking the tools ...").color(DIM).small()),
        };
    });
}

/// Output of the run in progress, or of the selected artifact's last run (by you or the model).
fn art_output(a: &mut App, ui: &mut egui::Ui) {
    let Some(name) = a.t.art_name.clone() else { return };
    let arts = a.tools().artifacts.clone();
    let running = arts.running.lock().unwrap().clone();
    let last = arts.last_run.lock().unwrap().get(&name).cloned();
    if running.is_none() && last.is_none() {
        return;
    }
    egui::TopBottomPanel::bottom("artout").resizable(true).default_height(170.0).show_inside(ui, |ui| {
        let (head, text) = match (&running, &last) {
            (Some(r), _) => (format!("running: {r} ..."), arts.live_out.lock().unwrap().clone()),
            (None, Some(l)) => (l.status(), {
                let mut t = l.output.clone();
                if !l.error.is_empty() {
                    t = format!("{}\n{t}", l.error);
                }
                if !l.changed.is_empty() {
                    t += &format!("\n[files created or changed: {}]", l.changed.join(", "));
                }
                t
            }),
            _ => (String::new(), String::new()),
        };
        ui.label(RichText::new(head).color(if last.as_ref().map_or(true, |l| l.ok()) || running.is_some() { DIM } else { BAD }).small());
        ScrollArea::vertical().id_salt("artoutsc").stick_to_bottom(true).auto_shrink([false; 2]).show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(if text.is_empty() { "(no output yet)" } else { &text }).monospace().small()).wrap());
        });
    });
}

/// The model asked to run code ("ask" setting): Allow or Deny.
pub fn approval_dialog(a: &mut App, ctx: &egui::Context) {
    let q = a.approval.lock().unwrap().as_ref().map(|x| x.0.clone());
    let Some(q) = q else { return };
    let mut answer = None;
    egui::Window::new("Run code?").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
        ui.set_max_width(520.0);
        ui.label(RichText::new(&q).monospace());
        ui.add_space(6.0);
        ui.label(RichText::new("Settings > 'Model may run artifact code' decides whether you are asked.").color(DIM).small());
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Allow").color(ACCENT)).clicked() {
                answer = Some(true);
            }
            if ui.button("Deny").clicked() {
                answer = Some(false);
            }
        });
    });
    if let Some(ok) = answer {
        if let Some((_, tx)) = a.approval.lock().unwrap().take() {
            let _ = tx.send(ok);
        }
        a.status = if ok { "allowed: the model's run is starting".into() } else { "denied the model's run".into() };
    }
}

fn zip_artifact(arts: &cube_core::tools::artifact::Artifacts, n: &str, dst: &std::path::Path) -> anyhow::Result<()> {
    use std::io::Write;
    let d = arts.root.join(n);
    let f = std::fs::File::create(dst)?;
    let mut z = zip::ZipWriter::new(f);
    let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for rel in arts.files(&d) {
        z.start_file(rel.clone(), o)?;
        z.write_all(&std::fs::read(d.join(&rel))?)?;
    }
    z.finish()?;
    Ok(())
}

// ====================================================================== Models (Hugging Face -> compressed vault)
fn slow_folder(a: &App, d: &std::path::Path) -> bool {
    let (media, bus, _) = cube_core::storage::drive_kind(&a.p, d);
    media == "HDD" || bus == "USB" || cube_core::storage::read_speed(&a.p, d, false).map_or(false, |s| s < 500.0)
}

pub fn hub_installed(a: &mut App) {
    a.t.loc = cube_core::hub::local_checkpoints(&a.p, &a.cfg);
    if a.t.loc_dst.as_ref().map_or(true, |d| !d.exists()) {
        // compress onto a fast drive: the engine streams weights from the vault while it runs
        let dirs: Vec<PathBuf> = paths::model_dirs(&a.p, &a.cfg).into_iter().map(|m| m.path).filter(|d| d.exists()).collect();
        a.t.loc_dst = dirs.iter().find(|d| !slow_folder(a, d)).cloned().or_else(|| dirs.first().cloned());
        a.t.loc_tune = true;
    }
    a.t.inst = paths::find_vaults(&a.p, &a.cfg)
        .into_iter()
        .filter_map(|(name, path)| {
            let v = cube_vault::Vault::open(&path).ok()?;
            let m = v.meta();
            let kind = match m.arch {
                cube_vault::meta::Arch::Gptoss => "gpt-oss (MoE)",
                cube_vault::meta::Arch::QwenMoe => "MoE",
                cube_vault::meta::Arch::Dense => "dense",
                cube_vault::meta::Arch::Qwen4Moe => "Qwen4 MoE",
                cube_vault::meta::Arch::Graph => "architecture file",
            };
            let tuned = std::fs::read(cube_vault::side_file(&path, "tuned.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<J>(&b).ok())
                .map(|d| format!("{} tok/s  {}  ({})", d["tok_s"], d["settings"], d["date"].as_str().unwrap_or("")))
                .unwrap_or_else(|| "not tuned yet".into());
            Some(Installed { size: format!("{:.1} GB", cube_core::storage::vault_size(&path) as f64 / 1e9), kind: format!("{kind}{}", if v.legacy_version.is_some() { " (v3-v7)" } else { "" }), tuned, name, path })
        })
        .collect();
}

fn hub_search(a: &mut App) {
    if a.t.hub_busy {
        return;
    }
    let q = a.t.hub_q.trim().to_string();
    a.t.hub_res.clear();
    a.t.hub_assessed.clear();
    a.t.hub_busy = true;
    a.status = format!("searching Hugging Face for '{q}' ...");
    let (p, c, tx) = (a.p.clone(), a.cfg.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let hw = cube_core::hub::hardware(&p, &c);
        match cube_core::hub::search(&q, 30) {
            Ok(res) => {
                let _ = tx.send(Job::Found(res.clone(), hw.clone()));
                for m in res {
                    let _ = tx.send(Job::Assessed(cube_core::hub::assess(&m.repo, &hw)));
                }
                let _ = tx.send(Job::Status("search done - select a model to see its decision tree".into()));
            }
            Err(e) => {
                let _ = tx.send(Job::Status(format!("search failed: {e}")));
            }
        }
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

fn hub_log(a: &mut App, s: &str) {
    a.t.hub_log.push_str(s.trim_end());
    a.t.hub_log.push('\n');
}

fn release_chat(a: &mut App) -> bool {
    if a.busy {
        a.status = "Wait for the current reply to finish (or Force stop it) first.".into();
        return false;
    }
    // wait until the chat model is really gone: tuning / installing measure free RAM and VRAM right after this
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = a.worker.tx.send(crate::worker::Cmd::Unload(Some(tx)));
    let _ = rx.recv_timeout(std::time::Duration::from_secs(20));
    true
}

fn hub_install(a: &mut App, repo: String) {
    if a.t.hub_busy || !release_chat(a) {
        return;
    }
    a.t.hub_busy = true;
    a.t.hub_stop.store(false, Ordering::SeqCst);
    let (p, c, tx, stop) = (a.p.clone(), a.cfg.clone(), a.jtx.clone(), a.t.hub_stop.clone());
    std::thread::spawn(move || {
        let t2 = tx.clone();
        let r = cube_core::hub::install(&p, &c, &repo, true, &mut |s| {
            let _ = t2.send(Job::Log(Tab::Models, s));
        }, &|| stop.load(Ordering::SeqCst));
        let _ = tx.send(Job::Log(Tab::Models, match r {
            Ok(v) => format!("done: {}", v.display()),
            Err(e) => format!("stopped: {e:#}"),
        }));
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

fn hub_compress(a: &mut App, src: PathBuf, dst: PathBuf) {
    if a.t.hub_busy || !release_chat(a) {
        return;
    }
    a.t.hub_busy = true;
    a.t.hub_stop.store(false, Ordering::SeqCst);
    let (p, c, tx, stop, tune) = (a.p.clone(), a.cfg.clone(), a.jtx.clone(), a.t.hub_stop.clone(), a.t.loc_tune);
    std::thread::spawn(move || {
        let t2 = tx.clone();
        let r = cube_core::hub::compress_local(&p, &c, &src, &dst, None, tune, &mut |s| {
            let _ = t2.send(Job::Log(Tab::Models, s));
        }, &|| stop.load(Ordering::SeqCst));
        let _ = tx.send(Job::Log(Tab::Models, match r {
            Ok(v) => format!("done: {} - select it under Installed vaults and press 'Use in chat'", v.display()),
            Err(e) => format!("stopped: {e:#}"),
        }));
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

/// The adapter for a local checkpoint: its report, then (gate) the parity gate with its own config; the list refreshes.
fn hub_adapt(a: &mut App, dir: PathBuf, gate: bool) {
    if a.t.hub_busy {
        return;
    }
    a.t.hub_busy = true;
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let log = |s: String| {
            let _ = tx.send(Job::Log(Tab::Models, s));
        };
        log(format!("adapter: {}", dir.display()));
        match cube_core::adapter::report(&p, &dir) {
            Ok(r) => {
                for l in r.lines() {
                    log(format!("  {l}"));
                }
                if gate {
                    if let Some(af) = cube_core::adapter::for_model_type(&p, &r.model_type) {
                        match cube_core::adapter::run_gate(&p, &af, &r.model_type, Some(&dir.join("config.json")), &mut |s| log(s)) {
                            Ok(true) => log("the architecture file reproduces transformers for this model: 'Compress selected' packs it, the Chat tab runs it".into()),
                            Ok(false) => log("the gate did not pass: the architecture file needs fixing for this model (docs/ADAPTER.md)".into()),
                            Err(e) => log(format!("gate: {e:#}")),
                        }
                    }
                }
            }
            Err(e) => log(format!("  {e:#}")),
        }
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

pub(crate) fn hub_tune(a: &mut App, v: PathBuf) {
    if a.t.hub_busy || !release_chat(a) {
        return;
    }
    a.t.hub_busy = true;
    hub_log(a, &format!("tuning {} (short test replies with each candidate setting) ...", v.file_name().unwrap_or_default().to_string_lossy()));
    let (p, c, tx) = (a.p.clone(), a.cfg.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let t2 = tx.clone();
        if let Err(e) = cube_core::hub::tune(&p, &c, &v, 64, &mut |s| {
            let _ = t2.send(Job::Log(Tab::Models, s));
        }) {
            let _ = tx.send(Job::Log(Tab::Models, format!("tuning failed: {e:#}")));
        }
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

pub(crate) fn use_vault(a: &mut App, name: &str, path: &std::path::Path) {
    a.cfg.set("vault", json!(name));
    if let Ok((rec, notes)) = cube_core::settings::recommended(path) {
        for (k, v) in rec {
            a.cfg.set(&k, v);
        }
        a.t.cf_plan = notes.join("\n");
    }
    a.save_cfg();
    config_fill(a);
    a.tab = Tab::Messages;
    a.status = format!("{name} selected with its recommended / tuned settings - it loads with your next message");
}

pub fn models(a: &mut App, ctx: &egui::Context) {
    egui::TopBottomPanel::top("hubtop").show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label("Search Hugging Face:");
            let r = ui.add(TextEdit::singleline(&mut a.t.hub_q).desired_width(280.0));
            if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || ui.add_enabled(!a.t.hub_busy, egui::Button::new(RichText::new("Search").color(ACCENT))).clicked() {
                hub_search(a);
            }
            ui.checkbox(&mut a.t.hub_fit, "Only models that run well here");
            ui.label(RichText::new(&a.t.hub_hw).color(DIM).small());
        });
    });
    egui::SidePanel::right("hubright").resizable(true).default_width(520.0).show(ctx, |ui| {
        head(ui, "Decision tree for the selected model");
        let sel = a.t.hub_sel.clone();
        match sel.as_ref().and_then(|s| a.t.hub_assessed.get(s)) {
            Some(x) => {
                ui.label(RichText::new(format!("{}  →  {}", x.repo.rsplit('/').next().unwrap_or(""), x.verdict)).strong());
                for (q, ans, st) in &x.tree {
                    let (icon, col) = match st.as_str() {
                        "ok" => ("✔", ASST),
                        "warn" => ("!", TOOL),
                        _ => ("✖", BAD),
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("{icon} {q}:")).color(col));
                        ui.label(ans);
                    });
                }
            }
            None => {
                ui.label(RichText::new(if sel.is_some() { "checking ..." } else { "select a model" }).color(DIM));
            }
        }
        ui.horizontal(|ui| {
            let can = sel.as_ref().and_then(|s| a.t.hub_assessed.get(s)).map_or(false, |x| x.kind.is_some());
            if ui.add_enabled(can && !a.t.hub_busy, egui::Button::new(RichText::new("Install: download, compress, tune").color(ACCENT))).clicked() {
                let x = a.t.hub_assessed.get(sel.as_ref().unwrap()).unwrap().clone();
                let hw = cube_core::hub::hardware(&a.p, &a.cfg);
                let msg = format!(
                    "Install {}?\n\n1. Download ~{:.1} GB from huggingface.co to {}\n2. Compress it into a ~{:.1} GB vault in {}\n3. Check every stream of the vault\n4. Tune its engine settings on this machine (a few short test replies)\n\nVerdict: {}{}",
                    x.repo, x.download_gb.unwrap_or(0.0), hw.dl_dir.display(), x.vault_gb.unwrap_or(0.0), hw.vault_dir.display(), x.verdict,
                    if x.verdict.contains("disk") { "\n\nWARNING: the disk check failed - see the decision tree." } else { "" }
                );
                a.ask("Install model", &msg, Confirm::Install(x.repo));
            }
            if ui.button("Open on Hugging Face").clicked() {
                if let Some(s) = &sel {
                    let _ = open::that_detached(format!("https://huggingface.co/{s}"));
                }
            }
            if ui.add_enabled(a.t.hub_busy, egui::Button::new("Stop")).clicked() {
                a.t.hub_stop.store(true, Ordering::SeqCst);
            }
            // empties the log shown here only (a running job keeps writing to it; saved results are untouched)
            if ui.add_enabled(!a.t.hub_log.is_empty(), egui::Button::new("Clear")).on_hover_text("Clear this log").clicked() {
                a.t.hub_log.clear();
            }
        });
        ScrollArea::vertical().id_salt("hublog").stick_to_bottom(true).auto_shrink([false; 2]).show(ui, |ui| {
            ui.label(RichText::new(&a.t.hub_log).monospace().small());
        });
    });
    crate::vault_move::corner(a, ctx); // bottom-left of the central area: the covered red button
    egui::CentralPanel::default().show(ctx, |ui| {
        let h = ui.available_height();
        let rows: Vec<cube_core::hub::Found> = a.t.hub_res.iter().filter(|m| !a.t.hub_fit || a.t.hub_assessed.get(&m.repo).map_or(true, |x| x.verdict.starts_with("runs well"))).cloned().collect();
        let mut pick = None;
        ui.push_id("hubres", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(h * 0.6)
                .column(Column::remainder().at_least(240.0))
                .columns(Column::auto().at_least(70.0), 4)
                .column(Column::auto().at_least(90.0))
                .header(20.0, |mut hd| {
                    for t in ["Model", "Params", "Vault", "Est. tok/s", "Verdict", "Downloads"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for m in &rows {
                        let x = a.t.hub_assessed.get(&m.repo);
                        b.row(20.0, |mut r| {
                            r.col(|ui| {
                                if ui.selectable_label(a.t.hub_sel.as_deref() == Some(&m.repo), &m.repo).clicked() {
                                    pick = Some(m.repo.clone());
                                }
                            });
                            r.col(|ui| {
                                ui.label(m.params.map_or("?".into(), |p| format!("{:.1}B", p / 1e9)));
                            });
                            r.col(|ui| {
                                ui.label(x.and_then(|x| x.vault_gb).map_or(String::new(), |g| format!("{g:.1} GB")));
                            });
                            r.col(|ui| {
                                ui.label(x.and_then(|x| x.est_tok_s).map_or(String::new(), |t| format!("{t:.2}")));
                            });
                            r.col(|ui| {
                                ui.label(x.map_or("checking ...".to_string(), |x| x.verdict.clone()));
                            });
                            r.col(|ui| {
                                ui.label(cube_core::session::fmt_int(m.downloads as i64));
                            });
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.hub_sel = Some(p);
        }
        ui.separator();
        ui.label(RichText::new("Downloaded checkpoints in your model folders (compress one to run it)").color(DIM));
        let mut pick = None;
        ui.push_id("hubloc", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(130.0)
                .column(Column::remainder().at_least(240.0))
                .column(Column::auto().at_least(90.0))
                .column(Column::auto().at_least(70.0))
                .column(Column::remainder().at_least(200.0))
                .header(20.0, |mut hd| {
                    for t in ["Checkpoint", "Type", "Size", "Status"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for l in &a.t.loc {
                        b.row(20.0, |mut r| {
                            r.col(|ui| {
                                if ui.selectable_label(a.t.loc_sel.as_ref() == Some(&l.dir), l.dir.display().to_string()).clicked() {
                                    pick = Some(l.dir.clone());
                                }
                            });
                            r.col(|ui| {
                                ui.label(&l.model_type);
                            });
                            r.col(|ui| {
                                ui.label(format!("{:.1} GB", l.bytes as f64 / 1e9));
                            });
                            r.col(|ui| {
                                let arch = match (&l.arch, &l.gate) {
                                    (Some(n), Some(g)) => format!(" - architecture file {n}, gate {g}"),
                                    (Some(n), None) => format!(" - architecture file {n}, gate not run"),
                                    _ => String::new(),
                                };
                                ui.label(match (&l.kind, &l.vault) {
                                    (None, _) => RichText::new("no engine or architecture file (Adapter report)").color(BAD),
                                    (_, Some(v)) => RichText::new(format!("compressed: {}{arch}", v.display())).color(ASST),
                                    _ => RichText::new(format!("not compressed yet{arch}")).color(if l.gate.as_deref().is_some_and(|g| g != "PASS") { BAD } else { TOOL }),
                                });
                            });
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.loc_sel = Some(p);
        }
        ui.horizontal(|ui| {
            ui.label("Into:");
            let dirs: Vec<PathBuf> = paths::model_dirs(&a.p, &a.cfg).into_iter().map(|m| m.path).filter(|d| d.exists()).collect();
            let cur = a.t.loc_dst.clone().map(|d| d.display().to_string()).unwrap_or_default();
            let mut choice = None;
            egui::ComboBox::from_id_salt("locdst").width(360.0).selected_text(cur).show_ui(ui, |ui| {
                for d in &dirs {
                    let tag = if slow_folder(a, d) { "  (slow drive: fine for storage, slow to run)" } else { "" };
                    if ui.selectable_label(a.t.loc_dst.as_ref() == Some(d), format!("{}{tag}", d.display())).clicked() {
                        choice = Some(d.clone());
                    }
                }
            });
            if let Some(d) = choice {
                a.t.loc_dst = Some(d);
            }
            ui.checkbox(&mut a.t.loc_tune, "Tune after");
            let sel = a.t.loc_sel.clone().and_then(|s| a.t.loc.iter().find(|l| l.dir == s).cloned());
            let can = sel.as_ref().map_or(false, |l| l.kind.is_some()) && a.t.loc_dst.is_some() && !a.t.hub_busy;
            if ui.add_enabled(can, egui::Button::new(RichText::new("Compress selected").color(ACCENT))).clicked() {
                let l = sel.clone().unwrap();
                let dst = a.t.loc_dst.clone().unwrap();
                let est = l.bytes as f64 / 1e9 * if l.kind.as_deref() == Some("gptoss") { 0.97 } else { 0.67 };
                let msg = format!(
                    "Compress {}\ninto {}?\n\nThe vault will be about {est:.1} GB. Every stream is checked after packing{}. The checkpoint itself is not changed.{}",
                    l.dir.display(),
                    dst.display(),
                    if a.t.loc_tune { ", then the settings are tuned" } else { "" },
                    if l.vault.is_some() { "\n\nA vault for it already exists and will be replaced." } else { "" }
                );
                a.ask("Compress checkpoint", &msg, Confirm::Compress(l.dir, dst));
            }
            if ui
                .add_enabled(sel.is_some() && !a.t.hub_busy, egui::Button::new("Adapter report"))
                .on_hover_text("Which engine or architecture file (architectures\\, data\\architectures\\) runs this checkpoint, and the tensors the file does not cover - the blocks it is missing")
                .clicked()
            {
                hub_adapt(a, sel.clone().unwrap().dir, false);
            }
            let venv = cube_core::adapter::venv_python(&a.p).is_some();
            let graph = sel.as_ref().is_some_and(|l| l.kind.as_deref() == Some("graph"));
            if ui
                .add_enabled(graph && venv && !a.t.hub_busy, egui::Button::new("Parity gate"))
                .on_hover_text(if venv {
                    "Check the architecture file against transformers: a tiny random model with this checkpoint's config settings, packed with the file, logits and greedy tokens compared (a few seconds)"
                } else {
                    "Needs the Python venv: run scripts\\adapter\\venv_setup.bat (transformers + torch in .venv, about 1 GB)"
                })
                .clicked()
            {
                hub_adapt(a, sel.clone().unwrap().dir, true);
            }
            if ui.add_enabled(sel.is_some() && !a.t.hub_busy, egui::Button::new("Uninstall checkpoint")).on_hover_text("Delete the selected downloaded checkpoint from disk (its vault, if any, stays)").clicked() {
                let l = sel.clone().unwrap();
                let msg = format!(
                    "Delete the checkpoint\n{}\n({:.1} GB) from disk?\n\nIt is deleted permanently (not moved to the Recycle Bin).{}",
                    l.dir.display(),
                    l.bytes as f64 / 1e9,
                    match &l.vault {
                        Some(v) => format!("\n\nIts vault stays: {}", v.display()),
                        None => "\n\nIt has no vault yet: to run it again you will have to download it again.".into(),
                    }
                );
                a.ask("Uninstall checkpoint", &msg, Confirm::RemoveCheckpoint(l.dir));
            }
        });
        ui.separator();
        ui.label(RichText::new("Installed vaults").color(DIM));
        let mut pick = None;
        ui.push_id("hubinst", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(180.0)
                .column(Column::remainder().at_least(240.0))
                .column(Column::auto().at_least(80.0))
                .column(Column::auto().at_least(110.0))
                .column(Column::remainder().at_least(200.0))
                .header(20.0, |mut hd| {
                    for t in ["Vault", "Size", "Type", "Tuned"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for v in &a.t.inst {
                        b.row(20.0, |mut r| {
                            r.col(|ui| {
                                if ui.selectable_label(a.t.inst_sel.as_ref() == Some(&v.path), &v.name).clicked() {
                                    pick = Some(v.path.clone());
                                }
                            });
                            r.col(|ui| {
                                ui.label(&v.size);
                            });
                            r.col(|ui| {
                                ui.label(&v.kind);
                            });
                            r.col(|ui| {
                                ui.label(RichText::new(&v.tuned).small());
                            });
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.inst_sel = Some(p);
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(!a.t.hub_busy, egui::Button::new("Tune selected")).clicked() {
                if let Some(v) = a.t.inst_sel.clone() {
                    hub_tune(a, v);
                }
            }
            if ui.button(RichText::new("Use in chat").color(ACCENT)).clicked() {
                if let Some(v) = a.t.inst_sel.clone() {
                    let n = a.t.inst.iter().find(|x| x.path == v).map(|x| x.name.clone()).unwrap_or_default();
                    use_vault(a, &n, &v);
                }
            }
            if ui.add_enabled(a.t.inst_sel.is_some() && !a.t.hub_busy, egui::Button::new("Uninstall vault")).on_hover_text("Delete the selected vault from disk (the checkpoint it was made from, if downloaded, stays)").clicked() {
                let v = a.t.inst_sel.clone().unwrap();
                if let Some(x) = a.t.inst.iter().find(|x| x.path == v).cloned() {
                    let ck = a.t.loc.iter().find(|l| l.vault.as_ref() == Some(&v)).map(|l| l.dir.clone());
                    let msg = format!(
                        "Delete the vault {}\n{}\n({}) from disk?\n\nIt is deleted permanently (not moved to the Recycle Bin). Its tuned settings go with it.{}{}",
                        x.name,
                        v.display(),
                        x.size,
                        if a.cfg.str("vault") == x.name { "\n\nIt is the chat model in Config: the chat model is unloaded and the setting cleared." } else { "" },
                        match ck {
                            Some(d) => format!("\n\nIts checkpoint stays ({}): Compress it again to get the vault back.", d.display()),
                            None => "\n\nNo downloaded checkpoint of it was found: getting it back means installing it again.".into(),
                        }
                    );
                    a.ask("Uninstall vault", &msg, Confirm::RemoveVault(v, x.name));
                }
            }
            if ui.button("Refresh").clicked() {
                hub_installed(a);
            }
        });
    });
}

/// Delete a checkpoint (`vault` None) or a vault in the background; the chat model is released first (Windows cannot
/// delete files a running engine holds open).
fn hub_remove(a: &mut App, path: PathBuf, vault: Option<String>) {
    if a.t.hub_busy || !release_chat(a) {
        return;
    }
    if let Some(n) = &vault {
        if a.cfg.str("vault") == *n {
            a.cfg.set("vault", json!(""));
            a.save_cfg();
            config_fill(a);
        }
        if a.t.inst_sel.as_ref() == Some(&path) {
            a.t.inst_sel = None;
        }
    } else if a.t.loc_sel.as_ref() == Some(&path) {
        a.t.loc_sel = None;
    }
    a.t.hub_busy = true;
    let (p, c, tx) = (a.p.clone(), a.cfg.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let what = if vault.is_some() { "vault" } else { "checkpoint" };
        let _ = tx.send(Job::Log(Tab::Models, format!("deleting {what} {} ...", path.display())));
        let r = if vault.is_some() { cube_core::hub::remove_vault(&p, &c, &path) } else { cube_core::hub::remove_checkpoint(&p, &c, &path) };
        let msg = match r {
            Ok(n) => format!("deleted {what} {} ({:.1} GB freed)", path.display(), n as f64 / 1e9),
            Err(e) => format!("could not delete {what}: {e:#}"),
        };
        let _ = tx.send(Job::Log(Tab::Models, msg.clone()));
        let _ = tx.send(Job::Status(msg));
        let _ = tx.send(Job::Done(Tab::Models));
    });
}

// ====================================================================== Model folders
pub fn folders_refresh(a: &mut App) {
    a.cfg = paths::Config::load(&a.p);
    a.t.st_rows = paths::model_dirs(&a.p, &a.cfg)
        .into_iter()
        .map(|o| {
            let sm = cube_core::storage::folder_summary(&o.path);
            let role = format!("{}{}", if o.default { "install target" } else { "" }, if o.builtin { ", built-in" } else { "" }).trim_start_matches(", ").to_string();
            if sm.exists {
                let (media, bus, model) = cube_core::storage::drive_kind(&a.p, &o.path);
                let sp = cube_core::storage::read_speed(&a.p, &o.path, false);
                let slow = sp.map_or(false, |s| s < 500.0) || media == "HDD" || bus == "USB";
                FolderRow {
                    drive: cube_core::storage::drive_of(&o.path),
                    kind: format!("{} {}{}{}", media, if bus == "?" { "" } else { &bus }, if model != "?" && !model.is_empty() { format!(" - {model}") } else { String::new() }, if slow { "  (slow: storage)" } else { "" }),
                    speed: sp.map_or("not measured".into(), |s| format!("{} MB/s", cube_core::session::fmt_int(s as i64))),
                    free: format!("{:.0} GB", sm.free as f64 / 1e9),
                    models: format!("{} ({:.1} GB)", sm.vaults.len(), sm.size as f64 / 1e9),
                    role,
                    builtin: o.builtin,
                    path: o.path,
                }
            } else {
                FolderRow { drive: String::new(), kind: "NOT FOUND (drive disconnected?)".into(), speed: String::new(), free: String::new(), models: String::new(), role, builtin: o.builtin, path: o.path }
            }
        })
        .collect();
    hub_installed(a);
}

fn st_log(a: &mut App, s: &str) {
    a.t.st_log.push_str(s.trim_end());
    a.t.st_log.push('\n');
}

pub fn folders(a: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            head(ui, "Folders that hold compressed models");
            ui.label(RichText::new("SSD folders run models at full speed; HDD / USB folders are fine for keeping models - move one to an SSD folder before chatting with it.").color(DIM).small());
        });
        let mut pick = None;
        ui.push_id("folders", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(240.0)
                .column(Column::remainder().at_least(300.0))
                .column(Column::auto().at_least(50.0))
                .column(Column::auto().at_least(200.0))
                .columns(Column::auto().at_least(90.0), 4)
                .header(20.0, |mut hd| {
                    for t in ["Folder", "Drive", "Disk", "Read speed", "Free", "Models", "Role"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for f in &a.t.st_rows {
                        b.row(20.0, |mut r| {
                            r.col(|ui| {
                                if ui.selectable_label(a.t.st_sel.as_ref() == Some(&f.path), f.path.display().to_string()).clicked() {
                                    pick = Some(f.path.clone());
                                }
                            });
                            for v in [&f.drive, &f.kind, &f.speed, &f.free, &f.models, &f.role] {
                                r.col(|ui| {
                                    ui.label(v.as_str());
                                });
                            }
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.st_sel = Some(p);
        }
        ui.horizontal(|ui| {
            if ui.button("Add folder...").clicked() {
                if let Some(d) = rfd::FileDialog::new().set_title("Folder for compressed models (any drive)").pick_folder() {
                    let mut c = paths::Config::load(&a.p);
                    paths::add_model_dir(&a.p, &mut c, &d, false);
                    let _ = c.save(&a.p);
                    folders_refresh(a);
                    a.status = format!("model folder added: {}", d.display());
                }
            }
            if ui.button("Remove from list").clicked() {
                if let Some(p) = a.t.st_sel.clone() {
                    if a.t.st_rows.iter().any(|r| r.path == p && r.builtin) {
                        a.status = "The built-in folder data/vaults cannot be removed.".into();
                    } else {
                        a.ask("Model folders", &format!("Remove {} from the list?\n\nNothing is deleted: its models just stop showing in the harness.", p.display()), Confirm::RemoveFolder(p));
                    }
                }
            }
            if ui.button("Use for new installs").clicked() {
                if let Some(p) = a.t.st_sel.clone() {
                    let mut c = paths::Config::load(&a.p);
                    paths::add_model_dir(&a.p, &mut c, &p, true);
                    let _ = c.save(&a.p);
                    folders_refresh(a);
                    a.status = format!("new installs go to {}", p.display());
                }
            }
            if ui.button("Open").clicked() {
                if let Some(p) = &a.t.st_sel {
                    open_path(p);
                }
            }
            if ui.add_enabled(!a.t.st_busy, egui::Button::new("Measure read speed")).clicked() {
                if let Some(p) = a.t.st_sel.clone() {
                    a.t.st_busy = true;
                    st_log(a, &format!("measuring {} (reads 1 GB of its largest model) ...", p.display()));
                    let (pp, tx) = (a.p.clone(), a.jtx.clone());
                    std::thread::spawn(move || {
                        let r = cube_core::storage::read_speed(&pp, &p, true);
                        let _ = tx.send(Job::Log(Tab::Folders, match r {
                            Some(s) => format!("{}: {} MB/s", p.display(), cube_core::session::fmt_int(s as i64)),
                            None => format!("{}: no model in it to measure with", p.display()),
                        }));
                        let _ = tx.send(Job::Done(Tab::Folders));
                    });
                }
            }
            if ui.button("Refresh").clicked() {
                folders_refresh(a);
            }
        });
        ui.separator();
        ui.label("Move a model to the selected folder (copy, verify every stream, then delete the original)");
        ui.horizontal(|ui| {
            let names: Vec<(String, PathBuf)> = paths::find_vaults(&a.p, &a.cfg);
            egui::ComboBox::from_id_salt("mvvault").width(420.0).selected_text(if a.t.st_vault.is_empty() { "(pick a model)".to_string() } else { a.t.st_vault.clone() }).show_ui(ui, |ui| {
                for (n, v) in &names {
                    ui.selectable_value(&mut a.t.st_vault, n.clone(), format!("{n}   ({})", v.parent().map(|x| x.display().to_string()).unwrap_or_default()));
                }
            });
            if ui.add_enabled(!a.t.st_busy, egui::Button::new(RichText::new("Move here").color(ACCENT))).clicked() {
                let src = names.iter().find(|x| x.0 == a.t.st_vault).map(|x| x.1.clone());
                match (a.t.st_sel.clone(), src) {
                    (Some(dst), Some(src)) if src.parent() != Some(dst.as_path()) => {
                        a.ask("Move model", &format!("Move {}\nfrom {}\nto {}?\n\nIt is copied, every stream of the copy is verified, then the original is deleted.", a.t.st_vault, src.parent().unwrap().display(), dst.display()), Confirm::Move(src, dst));
                    }
                    _ => a.status = "Select a destination folder in the list and a model in the box.".into(),
                }
            }
        });
        ui.label("Download folder for new models (the original weights; can be deleted after install)");
        ui.horizontal(|ui| {
            ui.add(TextEdit::singleline(&mut a.t.st_dl).desired_width(480.0));
            if ui.button("Browse...").clicked() {
                if let Some(d) = rfd::FileDialog::new().set_title("Download folder for new models").pick_folder() {
                    a.t.st_dl = d.display().to_string();
                }
            }
            if ui.button("Save").clicked() {
                a.cfg = paths::Config::load(&a.p);
                a.cfg.set("hub_download_dir", if a.t.st_dl.trim().is_empty() { J::Null } else { json!(a.t.st_dl.trim()) });
                a.save_cfg();
                a.status = "download folder saved".into();
            }
        });
        ScrollArea::vertical().id_salt("stlog").stick_to_bottom(true).auto_shrink([false; 2]).show(ui, |ui| {
            ui.label(RichText::new(&a.t.st_log).monospace().small());
        });
    });
}

// ====================================================================== Config
const FIELDS: [(&str, &str, &str); 40] = [
    ("vault", "Model vault", "vault"),
    ("mode", "Execution mode (auto, cpu, gpu, split)", "mode"),
    ("gpu_layers", "GPU layers in split mode (0 = as many as fit)", "int"),
    ("ctx", "Context length (tokens)", "int"),
    ("max_new", "Max reply tokens", "int"),
    ("max_file_growth", "Max file growth per reply (chars, 0 = 4 x max reply)", "int"),
    ("temp", "Temperature", "float"),
    ("top_p", "Top-p", "float"),
    ("top_k", "Top-k (0 = off)", "int"),
    ("greedy", "Greedy decoding (auto = sampled while the model reasons, otherwise what the model's generation_config says; on = always deterministic)", "tristate"),
    ("seed", "Seed (blank = random)", "str"),
    ("think", "Let the model think first (Qwen3 / Hermes)", "bool"),
    ("kv16", "KV cache in fp16 (half the memory, ~2e-4 rounding)", "bool"),
    ("keel", "KEEL KV codec (auto = off: fp16 attention on the GPU is as fast and exact; or LK,LV[,S,W][,post], e.g. 8,3,post)", "keel"),
    ("kv_dev", "Decode attention on the GPU (auto = with CUDA when the fp16 KV cache takes at most a third of the VRAM, always with KEEL; on; off)", "str"),
    ("max_tool_rounds", "Max tool calls per reply", "int"),
    ("max_continues", "Auto-continue a reply cut at the token limit (times; 0 = off)", "int"),
    ("kv_ledger", "Keep each chat's KV cache on disk (ledger, 32,000-token batches) so it reloads instead of being read again", "bool"),
    ("ledger_mb", "Disk space for chat ledgers, MB (oldest chats go first; 0 = no limit)", "int"),
    ("memory_batch", "Conversation memory: tokens summarised at a time when a chat outgrows the context (0 = off: oldest messages are only archived)", "int"),
    ("memory_tokens", "Conversation memory: longest summary, tokens", "int"),
    ("fast_reload", "Read long prompts from scratch with the GPU layer-major rebuild (gpt-oss; auto or off)", "str"),
    ("resident_mb", "RAM for pinned weights, MB (0 = automatic)", "int"),
    ("threads", "Compute threads (0 = all but 2)", "int"),
    ("python", "Python for .py plugins (blank = find it)", "str"),
    ("draft", "Speculative draft (auto, none, or a vault name)", "str"),
    ("k", "Draft tokens per round (k)", "int"),
    ("tree_w", "Draft tree: candidates per node (1 = chain)", "int"),
    ("tree_budget", "Draft tree: nodes per pass (0 = chain + side leaves, max 128; at most the prompt batch)", "int"),
    ("tree_verify", "Draft tree when sampling (match = same output as without a draft, or rrs)", "str"),
    ("prefill_batch", "Prompt tokens per weight pass (0 = auto: 64 when the model streams, 512 with GPU products)", "int"),
    ("gpu_offload", "Streamed dense model: matrix products on the GPU (auto, on, off)", "str"),
    ("gpu_hold", "GPU products: layers kept resident in VRAM (auto = fill free VRAM, keep 400 MB spare; off; or a count)", "str"),
    ("kv_cache_mb", "Saved prompt caches (system + tools), MB on disk (0 = off)", "int"),
    ("moe_prefetch", "MoE: next-layer experts to prefetch per token (-1 = auto, 0 = off)", "int"),
    ("patch", "Weight patch file (.wpat rank-1 patches, blank = none)", "str"),
    ("artifact_run_by_model", "Model may run artifact code (off, ask, auto)", "runmode"),
    ("artifact_sandbox", "Run artifact code in the WSL sandbox (cube-sandbox)", "bool"),
    ("enter_sends", "Enter sends the message (Shift+Enter: new line); off = Ctrl+Enter sends", "bool"),
    ("dock_auto", "Open the side panel when the model writes an artifact", "bool"),
];

/// Settings sections: (title, one-line help, keys). "" keys = a special panel.
const CFG_SECTIONS: [(&str, &str, &[&str]); 9] = [
    ("Model", "Which model runs and where", &["vault", "mode", "gpu_layers", "ctx", "patch"]),
    ("Generation", "How replies are sampled", &["max_new", "max_continues", "temp", "top_p", "top_k", "greedy", "seed", "think", "max_file_growth"]),
    ("System prompt", "Instructions sent with every chat", &[]),
    ("Memory & KV cache", "RAM, VRAM, the KV cache format, chat ledgers and the conversation memory", &["kv16", "keel", "kv_dev", "resident_mb", "kv_cache_mb", "kv_ledger", "ledger_mb", "memory_batch", "memory_tokens", "fast_reload"]),
    ("Speed", "Threads, batching, GPU products, prefetch, drafts", &["threads", "prefill_batch", "gpu_offload", "gpu_hold", "moe_prefetch", "draft", "k", "tree_w", "tree_budget", "tree_verify"]),
    ("Tools & artifacts", "What the model may call and run", &["max_tool_rounds", "python", "artifact_run_by_model", "artifact_sandbox"]),
    ("Interface", "The window", &["enter_sends", "dock_auto"]),
    ("Web search", "Your own SearXNG for the web plugin", &[]),
    ("Machine & plan", "Hardware and the loaded model's execution plan", &[]),
];

pub fn config_fill(a: &mut App) {
    for (k, _, kind) in FIELDS {
        if kind == "bool" {
            a.t.cf_bool.insert(k.into(), a.cfg.bool(k));
        } else {
            let v = match a.cfg.get(k) {
                J::Bool(b) if kind == "tristate" => if *b { "on".into() } else { "off".into() },
                J::Null if kind == "tristate" => "off".into(),
                J::Null => String::new(),
                J::String(s) => s.clone(),
                v => v.to_string(),
            };
            a.t.cf.insert(k.into(), v);
        }
    }
    a.t.cf_sys = a.cfg.str("system");
}

fn config_save(a: &mut App) -> bool {
    let mut c = paths::Config::load(&a.p);
    for (k, label, kind) in FIELDS {
        let v = a.t.cf.get(k).cloned().unwrap_or_default();
        let val = match kind {
            "bool" => json!(a.t.cf_bool.get(k).copied().unwrap_or(false)),
            "tristate" => match v.trim() {
                "on" => json!(true),
                "off" => json!(false),
                _ => json!("auto"),
            },
            "keel" => {
                let t = v.trim();
                let ok = t.is_empty() || ["auto", "off", "none"].contains(&t.to_ascii_lowercase().as_str()) || cube_engine::keel::KeelCfg::parse(t).is_ok();
                if !ok {
                    a.status = format!("Bad value for '{label}': {v} (auto, off, or LK,LV[,S,W][,post] with levels 2,3,4,6,8,12,16,32)");
                    return false;
                }
                json!(if t.is_empty() { "off" } else { t })
            }
            "int" => match v.trim().parse::<i64>() {
                Ok(x) => json!(x),
                Err(_) => {
                    a.status = format!("Bad value for '{label}': {v}");
                    return false;
                }
            },
            "float" => match v.trim().parse::<f64>() {
                Ok(x) => json!(x),
                Err(_) => {
                    a.status = format!("Bad value for '{label}': {v}");
                    return false;
                }
            },
            _ if k == "seed" => {
                if v.trim().is_empty() {
                    J::Null
                } else {
                    match v.trim().parse::<u64>() {
                        Ok(x) => json!(x),
                        Err(_) => {
                            a.status = format!("Bad value for '{label}': {v}");
                            return false;
                        }
                    }
                }
            }
            _ => json!(v.trim()),
        };
        c.set(k, val);
    }
    c.set("system", json!(a.t.cf_sys.trim()));
    a.cfg = c;
    a.save_cfg();
    a.reload_tools();
    a.status = "settings saved to harness_config.json".into();
    true
}

/// Config tab: your own SearXNG (WSL distro "searxng") for the web plugin - state and the two script buttons.
fn searxng_panel(a: &mut App, ui: &mut egui::Ui) {
    if !a.t.sx_asked {
        a.t.sx_asked = true;
        searxng_check(a);
    }
    head(ui, "Web search: your own SearXNG");
    ui.label(RichText::new("A private search engine in WSL for the web plugin (no API key). Uninstalling keeps its settings in data\\searxng\\saved; the next install uses them again.").color(DIM).small());
    let st = a.t.sx_status.clone();
    ui.horizontal(|ui| {
        ui.label("State:");
        match &st {
            Some(x) => ui.label(RichText::new(x.line()).color(if x.running { ASST } else if x.installed { TOOL } else { DIM })),
            None => ui.label(RichText::new("checking ...").color(DIM)),
        };
        if a.t.sx_busy {
            ui.spinner();
        }
    });
    let wsl = st.as_ref().map_or(true, |x| x.wsl);
    let installed = st.as_ref().map_or(false, |x| x.installed);
    ui.horizontal(|ui| {
        let l1 = if installed { "Update and start SearXNG" } else { "Install and start SearXNG" };
        if ui
            .add_enabled(!a.t.sx_busy && wsl, egui::Button::new(RichText::new(l1).color(ACCENT)))
            .on_hover_text("Runs scripts\\searxng\\searxng_setup.bat (installs Ubuntu + SearXNG in WSL the first time, ~1.5 GB, several minutes; restores saved settings), then searxng_start.bat")
            .clicked()
        {
            searxng_job(a, true);
        }
        if ui
            .add_enabled(!a.t.sx_busy && installed, egui::Button::new("Stop and uninstall SearXNG"))
            .on_hover_text("Runs searxng_stop.bat, then searxng_uninstall.bat: saves the settings, removes the WSL distro")
            .clicked()
        {
            a.ask(
                "Uninstall SearXNG",
                "Stop SearXNG and remove its WSL distro \"searxng\"?\n\nIts settings (settings.yml, secret key, limiter.toml) are saved to data\\searxng\\saved first; the next install uses them again. The web plugin falls back to its other search providers until then.",
                Confirm::UninstallSearxng,
            );
        }
        if ui.add_enabled(!a.t.sx_busy, egui::Button::new("Check")).clicked() {
            searxng_check(a);
        }
    });
    if !a.t.sx_log.is_empty() {
        ScrollArea::vertical().id_salt("sxlog").max_height(160.0).stick_to_bottom(true).show(ui, |ui| {
            ui.label(RichText::new(&a.t.sx_log).monospace().small());
        });
    }
}

fn searxng_check(a: &mut App) {
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let _ = tx.send(Job::Searx(cube_core::searxng::status(&p)));
    });
}

fn searxng_job(a: &mut App, install: bool) {
    a.t.sx_busy = true;
    a.t.sx_log.clear();
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let t2 = tx.clone();
        let mut log = |s: String| {
            let _ = t2.send(Job::Log(Tab::Config, s));
        };
        let r = if install { cube_core::searxng::install_and_start(&p, &mut log) } else { cube_core::searxng::stop_and_uninstall(&p, &mut log) };
        let _ = tx.send(Job::Status(match (&r, install) {
            (Ok(()), true) => "SearXNG is installed and running".to_string(),
            (Ok(()), false) => "SearXNG removed - its settings are kept for the next install".to_string(),
            (Err(e), _) => format!("SearXNG: {e:#}"),
        }));
        let _ = tx.send(Job::Searx(cube_core::searxng::status(&p)));
        let _ = tx.send(Job::Done(Tab::Config));
    });
}

fn field_ui(a: &mut App, ui: &mut egui::Ui, k: &str, label: &str, kind: &str, vaults: &[String]) {
    // label first, the hint part (after " (" or " - ") smaller underneath
    let (main, hint) = match label.find(" (").or_else(|| label.find(" - ")).or_else(|| label.find(": ")) {
        Some(i) => (&label[..i], label[i..].trim_start_matches([' ', '-', ':']).trim()),
        None => (label, ""),
    };
    ui.vertical(|ui| {
        ui.label(RichText::new(main).strong());
        if !hint.is_empty() {
            ui.label(RichText::new(hint.trim_start_matches('(').trim_end_matches(')')).color(DIM).small());
        }
    });
    match kind {
        "bool" => {
            let b = a.t.cf_bool.entry(k.into()).or_default();
            ui.checkbox(b, "");
        }
        "mode" => {
            let v = a.t.cf.entry(k.into()).or_default();
            if v.is_empty() {
                *v = "auto".into();
            }
            egui::ComboBox::from_id_salt("cfgmode").width(140.0).selected_text(v.clone()).show_ui(ui, |ui| {
                for n in ["auto", "cpu", "gpu", "split"] {
                    ui.selectable_value(v, n.to_string(), n);
                }
            });
        }
        "tristate" => {
            let v = a.t.cf.entry(k.into()).or_default();
            if !["auto", "on", "off"].contains(&v.as_str()) {
                *v = "auto".into();
            }
            egui::ComboBox::from_id_salt(("cfgtri", k)).width(140.0).selected_text(v.clone()).show_ui(ui, |ui| {
                for n in ["auto", "on", "off"] {
                    ui.selectable_value(v, n.to_string(), n);
                }
            });
        }
        "keel" => {
            let v = a.t.cf.entry(k.into()).or_default();
            ui.horizontal(|ui| {
                ui.add(TextEdit::singleline(v).desired_width(140.0));
                egui::ComboBox::from_id_salt("cfgkeel").width(110.0).selected_text("presets").show_ui(ui, |ui| {
                    for (n, h) in [("auto", "off for now: fp16 attention on the GPU is as fast and exact"), ("off", "full-precision KV cache"), ("16,4", "16 key / 4 value levels"), ("8,4", "gpt-oss"), ("8,3,post", "gpt-oss, post-RoPE key coding")] {
                        ui.selectable_value(v, n.to_string(), n).on_hover_text(h);
                    }
                });
            });
        }
        "runmode" => {
            let v = a.t.cf.entry(k.into()).or_default();
            if !["off", "ask", "auto"].contains(&v.as_str()) {
                *v = "off".into();
            }
            egui::ComboBox::from_id_salt("cfgrun").width(140.0).selected_text(v.clone()).show_ui(ui, |ui| {
                for (n, h) in [("off", "only you, from the Library"), ("ask", "the model asks you each time"), ("auto", "the model runs code by itself")] {
                    ui.selectable_value(v, n.to_string(), n).on_hover_text(h);
                }
            });
        }
        "vault" => {
            let v = a.t.cf.entry(k.into()).or_default();
            egui::ComboBox::from_id_salt("cfgvault").width(320.0).selected_text(v.clone()).show_ui(ui, |ui| {
                for n in vaults {
                    ui.selectable_value(v, n.clone(), n);
                }
            });
        }
        _ => {
            let v = a.t.cf.entry(k.into()).or_default();
            ui.add(TextEdit::singleline(v).desired_width(if kind == "str" { 320.0 } else { 140.0 }));
        }
    }
}

fn cfg_fields(a: &mut App, ui: &mut egui::Ui, keys: &[&str], q: &str, vaults: &[String], id: &str) -> usize {
    let mut n = 0;
    egui::Grid::new(id).num_columns(2).spacing([24.0, 12.0]).min_col_width(260.0).show(ui, |ui| {
        for k in keys {
            let Some(&(k, label, kind)) = FIELDS.iter().find(|f| f.0 == *k) else { continue };
            if !q.is_empty() && !label.to_lowercase().contains(q) && !k.contains(q) {
                continue;
            }
            n += 1;
            field_ui(a, ui, k, label, kind, vaults);
            ui.end_row();
        }
    });
    n
}

pub fn config(a: &mut App, ctx: &egui::Context) {
    egui::SidePanel::left("cfgnav").resizable(false).exact_width(220.0).show(ctx, |ui| {
        ui.add_space(8.0);
        head(ui, "Settings");
        ui.add(TextEdit::singleline(&mut a.ui.set_q).hint_text("🔍 Search settings").desired_width(f32::INFINITY));
        ui.add_space(6.0);
        for (i, (t, h, _)) in CFG_SECTIONS.iter().enumerate() {
            if ui.with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| ui.add(egui::SelectableLabel::new(a.ui.set_sec == i && a.ui.set_q.is_empty(), RichText::new(*t).size(14.5)))).inner.on_hover_text(*h).clicked() {
                a.ui.set_sec = i;
                a.ui.set_q.clear();
            }
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(6.0);
            ui.label(RichText::new("Saved to data\\harness_config.json").color(DIM).small());
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::TopBottomPanel::bottom("cfgbar").show_inside(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Save").color(ACCENT)).clicked() {
                    config_save(a);
                    crate::shell::webhooks_sync(a);
                }
                if ui.button("Save and reload model").clicked() && config_save(a) {
                    a.unload_model();
                    a.load_model();
                }
                if ui.button("Revert").clicked() {
                    a.cfg = paths::Config::load(&a.p);
                    config_fill(a);
                }
                if ui.button("Model defaults").on_hover_text("Fill in recommended values for the selected model").clicked() {
                    let name = a.t.cf.get("vault").cloned().unwrap_or_default();
                    match paths::resolve_vault(&a.p, &a.cfg, &name).and_then(|v| cube_core::settings::recommended(&v)) {
                        Ok((rec, notes)) => {
                            for (k, v) in &rec {
                                if FIELDS.iter().any(|f| f.0 == k && f.2 == "bool") {
                                    a.t.cf_bool.insert(k.clone(), v.as_bool().unwrap_or(false));
                                } else if FIELDS.iter().any(|f| f.0 == k) {
                                    a.t.cf.insert(k.clone(), match v {
                                        J::String(s) => s.clone(),
                                        v => v.to_string(),
                                    });
                                } else {
                                    a.cfg.set(k, v.clone());
                                }
                            }
                            a.t.cf_plan = format!(
                                "{}\n\nApplied to the fields: {}\nPress Save (or Save and reload model) to keep them.",
                                notes.join("\n"),
                                rec.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")
                            );
                            a.status = "model defaults filled in - press Save to keep them".into();
                        }
                        Err(e) => a.status = format!("Model defaults: {e}"),
                    }
                }
                ui.label(RichText::new("Changes take effect when saved; model-shape settings reload the model.").color(DIM).small());
            });
        });
        let vaults: Vec<String> = paths::find_vaults(&a.p, &a.cfg).into_iter().map(|x| x.0).collect();
        let q = a.ui.set_q.trim().to_lowercase();
        ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            ui.add_space(6.0);
            if !q.is_empty() {
                let mut total = 0;
                for (i, (t, _, keys)) in CFG_SECTIONS.iter().enumerate() {
                    let any = keys.iter().any(|k| FIELDS.iter().any(|f| f.0 == *k && (f.1.to_lowercase().contains(&q) || f.0.contains(&q))));
                    if any {
                        ui.label(RichText::new(*t).size(16.0).strong().color(ACCENT));
                        total += cfg_fields(a, ui, keys, &q, &vaults, &format!("cfgq{i}"));
                        ui.add_space(10.0);
                    }
                }
                if "system prompt".contains(&q) || q.contains("prompt") {
                    ui.label(RichText::new("System prompt").size(16.0).strong().color(ACCENT));
                    ui.add(TextEdit::multiline(&mut a.t.cf_sys).desired_rows(8).desired_width(f32::INFINITY));
                    total += 1;
                }
                if total == 0 {
                    ui.label(RichText::new("No setting matches.").color(DIM));
                }
                return;
            }
            let (t, h, keys) = CFG_SECTIONS[a.ui.set_sec.min(CFG_SECTIONS.len() - 1)];
            ui.label(RichText::new(t).size(20.0).strong());
            ui.label(RichText::new(h).color(DIM));
            ui.add_space(10.0);
            match t {
                "System prompt" => {
                    ui.label(RichText::new("Always-on skills are added after it.").color(DIM).small());
                    ui.add(TextEdit::multiline(&mut a.t.cf_sys).desired_rows(18).desired_width(f32::INFINITY));
                }
                "Web search" => searxng_panel(a, ui),
                "Machine & plan" => {
                    if ui.button("Show machine").clicked() {
                        a.t.cf_plan = machine_text(a);
                    }
                    if !a.banner.is_empty() {
                        ui.label(RichText::new(format!("{}\n{}", a.banner, a.how)).monospace());
                        ui.separator();
                    }
                    ui.label(RichText::new(&a.t.cf_plan).monospace());
                }
                _ => {
                    cfg_fields(a, ui, keys, "", &vaults, "cfgsec");
                }
            }
        });
    });
}

fn machine_text(a: &App) -> String {
    let (tot, av) = cube_core::hw::ram_mb();
    let g = cube_core::hw::gpu();
    let mut s = format!(
        "CPU threads: {}\nRAM: {:.1} GB total, {:.1} GB available\nGPU: {}\n",
        cube_core::hw::threads(),
        tot / 1024.0,
        av / 1024.0,
        g.map_or("none found (nvidia-smi)".to_string(), |g| format!("{} - {:.1} GB VRAM, {:.1} GB free, driver {}", g.name, g.vram_total_mb / 1024.0, g.vram_free_mb / 1024.0, g.driver))
    );
    s.push_str(&format!("CUDA engine: {}\n", match cube_gpu::gpu() { Some(g) => format!("{} (compute {}.{}), VRAM free {:.1} GB", g.name, g.cc.0, g.cc.1, cube_gpu::vram().map_or(0.0, |v| v.0 as f64 / 1e9)), None => "not available (no NVIDIA driver)".into() }));
    s.push_str(&format!("CPU features: avx2={} fma={} (engine built {})\n", is_x86_feature("avx2"), is_x86_feature("fma"), if cube_engine::simd::ON { "with AVX2/FMA kernels" } else { "with portable kernels" }));
    if let Ok(v) = paths::resolve_vault(&a.p, &a.cfg, &a.cfg.str("vault")) {
        if let Ok(vault) = cube_vault::Vault::open(&v) {
            let m = vault.meta();
            let total: f64 = (0..vault.n_streams()).map(|i| vault.stream(i).padded as f64).sum();
            let kv = cube_core::hw::kv_bytes(m, a.cfg.i64("ctx").max(64) as usize, a.cfg.bool("kv16"));
            s.push_str(&format!(
                "\nSelected vault {}: {:?}, {} layers, {:.2} GB stored\nKV cache at ctx {}: {:.2} GB ({})\nPinned automatically: free RAM - 1.5 GB - KV ({:.1} GB available now); the rest streams from the drive each token.",
                v.display(),
                m.arch,
                m.layers,
                total / 1e9,
                a.cfg.i64("ctx"),
                kv / 1e9,
                if a.cfg.bool("kv16") { "fp16" } else { "fp32" },
                (av - 1500.0 - kv / 1e6).max(0.0) / 1024.0
            ));
        }
    }
    s
}

fn is_x86_feature(f: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match f {
            "avx2" => std::arch::is_x86_feature_detected!("avx2"),
            "fma" => std::arch::is_x86_feature_detected!("fma"),
            _ => false,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = f;
        false
    }
}

// ====================================================================== Plugins
pub fn plugins_refresh_pending(a: &mut App) {
    let d = a.p.plugins().join("pending");
    let _ = std::fs::create_dir_all(&d);
    let re = regex_lite(r#"(?m)^DESCRIPTION\s*=\s*\(?\s*["'](.+?)["']"#);
    let mut v: Vec<(String, u64, String, String)> = std::fs::read_dir(&d)
        .map(|r| {
            r.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map_or(false, |x| x == "py"))
                .map(|p| {
                    let src = String::from_utf8_lossy(&std::fs::read(&p).unwrap_or_default()).into_owned();
                    let md = std::fs::metadata(&p).ok();
                    let when = md.as_ref().and_then(|m| m.modified().ok()).map(|t| chrono_like(t)).unwrap_or_default();
                    (p.file_stem().unwrap().to_string_lossy().into_owned(), md.map_or(0, |m| m.len()), when, re(&src).chars().take(120).collect())
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    a.t.pend = v;
}

fn regex_lite(p: &str) -> impl Fn(&str) -> String {
    let r = cube_core::reply_regex(p);
    move |s: &str| r.captures(s).map(|c| c[1].to_string()).unwrap_or_default()
}

fn chrono_like(t: std::time::SystemTime) -> String {
    cube_core::local_time(t)
}

pub fn plugins(a: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        let tl = a.tools();
        head(ui, "Tools the model can call");
        let enabled = a.cfg.enabled_plugins();
        let mut toggle = None;
        let mut pick = None;
        ui.push_id("tools", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(220.0)
                .column(Column::auto().at_least(70.0))
                .column(Column::auto().at_least(130.0))
                .column(Column::remainder())
                .header(20.0, |mut hd| {
                    for t in ["Enabled", "Plugin", "What it does"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for t in &tl.list {
                        let n = t.name();
                        b.row(22.0, |mut r| {
                            r.col(|ui| {
                                let mut on = enabled.contains(&n);
                                if ui.add_enabled(t.broken().is_none(), egui::Checkbox::new(&mut on, "")).changed() {
                                    toggle = Some(n.clone());
                                }
                            });
                            r.col(|ui| {
                                if ui.selectable_label(a.t.pl_sel.as_deref() == Some(&n), format!("{n}{}", if t.builtin() { "" } else { "  (.py)" })).clicked() {
                                    pick = Some(n.clone());
                                }
                            });
                            r.col(|ui| {
                                let d = t.broken().map(|b| format!("({b})")).unwrap_or_else(|| t.description());
                                ui.label(RichText::new(d.chars().take(220).collect::<String>()).small()).on_hover_text(t.description());
                            });
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.pl_sel = Some(p);
        }
        if let Some(n) = toggle {
            let mut on = a.cfg.enabled_plugins();
            if let Some(i) = on.iter().position(|x| *x == n) {
                on.remove(i);
            } else {
                on.push(n);
            }
            a.cfg.set("enabled_plugins", json!(on));
            a.save_cfg();
        }
        ui.horizontal(|ui| {
            if ui.button("Test...").clicked() {
                if let Some(n) = a.t.pl_sel.clone() {
                    if let Some(t) = tl.get(&n) {
                        let props: Vec<(String, String)> = t.parameters()["properties"].as_object().map(|o| o.iter().map(|(k, v)| (format!("{k}: {}", v["description"].as_str().unwrap_or("")), String::new())).collect()).unwrap_or_default();
                        a.t.prompt = Some(Prompt { title: format!("Test {n}"), fields: props, kind: PromptKind::TestPlugin(n) });
                    }
                }
            }
            if ui.button("Reload plugins").clicked() {
                a.reload_tools();
                a.status = format!("{} tools loaded", a.tools().list.len());
            }
            if ui.button("Open plugins folder").clicked() {
                open_path(&a.p.plugins());
            }
            ui.label(RichText::new("A .py plugin defines NAME, DESCRIPTION, PARAMETERS (JSON schema) and run(**args) -> str; it runs in its own Python process.").color(DIM).small());
        });
        ui.separator();
        head(ui, "Written by the model - not loaded until you approve (plugins/pending)");
        let mut pick = None;
        ui.push_id("pend", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .max_scroll_height(120.0)
                .column(Column::auto().at_least(130.0))
                .column(Column::auto().at_least(70.0))
                .column(Column::auto().at_least(140.0))
                .column(Column::remainder())
                .header(20.0, |mut hd| {
                    for t in ["Plugin", "Size", "Written", "Description (from its source)"] {
                        hd.col(|ui| {
                            ui.strong(t);
                        });
                    }
                })
                .body(|mut b| {
                    for (n, sz, when, d) in &a.t.pend {
                        b.row(20.0, |mut r| {
                            r.col(|ui| {
                                if ui.selectable_label(a.t.pend_sel.as_deref() == Some(n), n).clicked() {
                                    pick = Some(n.clone());
                                }
                            });
                            r.col(|ui| {
                                ui.label(format!("{sz} B"));
                            });
                            r.col(|ui| {
                                ui.label(when);
                            });
                            r.col(|ui| {
                                ui.label(d);
                            });
                        });
                    }
                });
        });
        if let Some(p) = pick {
            a.t.pend_sel = Some(p);
        }
        ui.horizontal(|ui| {
            if ui.button("View code").clicked() {
                if let Some(n) = &a.t.pend_sel {
                    let src = std::fs::read_to_string(a.p.plugins().join("pending").join(format!("{n}.py"))).unwrap_or_default();
                    a.t.view = Some((format!("{n}.py - model-written plugin (not loaded)"), src));
                }
            }
            if ui.button(RichText::new("Approve and enable").color(ACCENT)).clicked() {
                if let Some(n) = a.t.pend_sel.clone() {
                    a.ask("Approve plugin", &format!("Load '{n}' as a tool the model can call?\n\nIt will run as Python with your permissions. Only approve code you have read and trust."), Confirm::Approve(n));
                }
            }
            if ui.button("Discard").clicked() {
                if let Some(n) = a.t.pend_sel.clone() {
                    a.ask("Discard", &format!("Delete the pending plugin '{n}'?"), Confirm::Discard(n));
                }
            }
            ui.label(RichText::new("Plugins run as you, with full access to this computer: read the code before approving.").color(DIM).small());
        });
        ui.separator();
        head(ui, "Connections (all relative to the harness folder)");
        ScrollArea::vertical().id_salt("conns").auto_shrink([false; 2]).show(ui, |ui| {
            egui::Grid::new("conns").num_columns(3).striped(true).spacing([16.0, 4.0]).show(ui, |ui| {
                let row = |ui: &mut egui::Ui, a: &str, b: String, c: String| {
                    ui.label(a);
                    ui.label(RichText::new(b).monospace().small());
                    ui.label(c);
                    ui.end_row();
                };
                row(ui, "Engine", "built in (cube-engine, CPU)".into(), if cube_engine::simd::ON { "AVX2/FMA kernels".into() } else { "portable kernels".into() });
                for (name, p) in paths::find_vaults(&a.p, &a.cfg) {
                    let st = match cube_vault::Vault::open(&p) {
                        Ok(v) => format!(
                            "{:.2} GB {:?}, {} layers{}{}",
                            cube_core::storage::vault_size(&p) as f64 / 1e9,
                            v.meta().codec,
                            v.meta().layers,
                            if v.file("tokenizer.json").is_some() { "" } else { ", NO TOKENIZER" },
                            if v.legacy_version.is_some() { ", v3-v7 (Convert to v8 with: cube convert)" } else { ", v8" }
                        ),
                        Err(e) => format!("unreadable: {e}"),
                    };
                    row(ui, &format!("vault  {name}"), a.p.rel(&p), st);
                }
                for (label, d) in [("conversations", a.p.conversations()), ("skills", a.p.skills()), ("plugins", a.p.plugins()), ("artifacts", a.p.artifacts()), ("logs", a.p.logs()), ("settings", a.p.config())] {
                    let ok = d.exists();
                    row(ui, label, a.p.rel(&d), if ok { "found".into() } else { "missing".into() });
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Open harness folder").clicked() {
                    open_path(&a.p.root);
                }
                if ui.button("Open logs").clicked() {
                    open_path(&a.p.logs());
                }
            });
        });
    });
}

// ====================================================================== Skills
pub fn skills(a: &mut App, ctx: &egui::Context) {
    egui::SidePanel::left("skills").resizable(true).default_width(250.0).show(ctx, |ui| {
        ui.add_space(6.0);
        if ui.add_sized([ui.available_width(), 28.0], egui::Button::new(RichText::new("+  New skill").color(ACCENT))).clicked() {
            a.t.sk_old = None;
            a.t.sk_sel = None;
            a.t.sk_name = "new-skill".into();
            a.t.sk_desc.clear();
            a.t.sk_on = false;
            a.t.sk_body.clear();
        }
        ui.horizontal(|ui| {
            if ui.button("Import skill folder …").on_hover_text("A folder with a SKILL.md (Agent Skills format: Claude, Hermes, DeepSeek Harness skills)").clicked() {
                if let Some(d) = rfd::FileDialog::new().pick_folder() {
                    match cube_core::skills::import_folder(&d, &a.p.skills()) {
                        Ok(n) => {
                            a.skills = cube_core::skills::load(&a.p.skills());
                            a.status = format!("skill /{n} imported");
                        }
                        Err(e) => a.status = format!("import failed: {e}"),
                    }
                }
            }
            if ui.button("Open folder").clicked() {
                open_path(&a.p.skills());
            }
        });
        ui.label(RichText::new("Folder skills (name/SKILL.md) load as-is; the 'skill' tool lets the model read them on demand.").color(DIM).small());
        ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            let mut pick = None;
            for s in &a.skills {
                let lab = format!(
                    "{}{}/{}{}{}",
                    if s.folder.is_some() { "📁 " } else { "" },
                    if s.always_on { "* " } else { "" },
                    s.name,
                    if s.author == "model" { "   [by model]" } else { "" },
                    if s.applies_when == "tools" { "   [auto when tools are on]" } else { "" }
                );
                if ui.selectable_label(a.t.sk_sel.as_deref() == Some(&s.name), lab).clicked() {
                    pick = Some(s.clone());
                }
            }
            if let Some(s) = pick {
                a.t.sk_sel = Some(s.name.clone());
                a.t.sk_old = Some(s.name.clone());
                a.t.sk_name = s.name;
                a.t.sk_desc = s.description;
                a.t.sk_on = s.always_on;
                a.t.sk_body = s.body;
            }
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        if let Some(sk) = a.t.sk_old.as_ref().and_then(|n| a.skills.iter().find(|s| &s.name == n)).cloned() {
            if let Some(d) = &sk.folder {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("📁 {}", d.display())).color(DIM).small());
                    if ui.small_button("Open").clicked() {
                        open_path(d);
                    }
                });
                let files = cube_core::skills::files(&sk);
                if files.len() > 1 {
                    ui.label(RichText::new(format!("files: {}", files.join(", "))).color(DIM).small());
                }
            }
            for w in cube_core::skills::validate(&sk) {
                ui.label(RichText::new(format!("⚠ {w}")).color(TOOL).small());
            }
        }
        egui::Grid::new("sk").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
            ui.label("Name (use as /name)");
            ui.add(TextEdit::singleline(&mut a.t.sk_name).desired_width(260.0));
            ui.end_row();
            ui.label("Description");
            ui.add(TextEdit::singleline(&mut a.t.sk_desc).desired_width(f32::INFINITY));
            ui.end_row();
            ui.label("");
            ui.checkbox(&mut a.t.sk_on, "Always on (added to every system prompt)");
            ui.end_row();
        });
        ui.label("Instructions");
        let h = ui.available_height() - 40.0;
        ScrollArea::vertical().id_salt("skbody").max_height(h).show(ui, |ui| {
            ui.add(TextEdit::multiline(&mut a.t.sk_body).desired_width(f32::INFINITY).desired_rows(24));
        });
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Save").color(ACCENT)).clicked() {
                if a.t.sk_body.trim().is_empty() {
                    a.status = "Write some instructions first.".into();
                } else {
                    match cube_core::skills::save(&a.p.skills(), &a.t.sk_name, &a.t.sk_desc, a.t.sk_on, &a.t.sk_body, a.t.sk_old.as_deref()) {
                        Ok(n) => {
                            a.t.sk_old = Some(n.clone());
                            a.t.sk_sel = Some(n.clone());
                            a.t.sk_name = n.clone();
                            a.skills = cube_core::skills::load(&a.p.skills());
                            a.status = format!("skill /{n} saved");
                        }
                        Err(e) => a.status = format!("cannot save the skill: {e}"),
                    }
                }
            }
            if ui.button("Delete").clicked() {
                if let Some(n) = a.t.sk_old.clone() {
                    a.ask("Skill", &format!("Delete /{n}?"), Confirm::DeleteSkill(n));
                }
            }
            if ui.button("Use in next message").clicked() {
                if let Some(n) = &a.t.sk_old {
                    a.input = format!("/{n} {}", a.input);
                    a.tab = Tab::Messages;
                }
            }
            ui.label(RichText::new("Start a message with /name to insert a skill; several can be chained: /concise /verify ...").color(DIM).small());
        });
    });
}

// ====================================================================== dialogs and jobs
pub fn on_job(a: &mut App, j: Job) {
    match j {
        Job::Opt(x) => crate::optimizer_tab::on_job(a, x),
        Job::Web(r) => {
            a.ui.web.busy = false;
            match r {
                Ok(pg) => {
                    a.ui.web.input = if pg.url.starts_with("search:") { pg.url.trim_start_matches("search: ").to_string() } else { pg.url.clone() };
                    a.ui.web.page = Some(pg);
                    a.ui.web.err.clear();
                }
                Err(e) => a.ui.web.err = e,
            }
        }
        Job::Term(t) => {
            a.ui.term.log.push_str(&t);
            if a.ui.term.log.len() > 400_000 {
                let cut = a.ui.term.log.len() - 300_000;
                let cut = (cut..a.ui.term.log.len()).find(|&i| a.ui.term.log.is_char_boundary(i)).unwrap_or(0);
                a.ui.term.log.drain(..cut);
            }
        }
        Job::TermDone(code) => {
            a.ui.term.busy = false;
            if code != 0 {
                a.ui.term.log.push_str(&format!("[exit code {code}]\n"));
            }
        }
        Job::Hook(d) => {
            a.ui.wh_log.push(format!("delivery on '{}' queued", d.route));
            a.status = format!("webhook '{}' received", d.route);
            a.ui.wh_queue.push_back(d);
        }
        Job::Log(Tab::Models, s) => hub_log(a, &s),
        Job::Log(Tab::Config, s) => {
            a.t.sx_log.push_str(s.trim_end());
            a.t.sx_log.push('\n');
        }
        Job::Searx(st) => a.t.sx_status = Some(st),
        Job::Done(Tab::Config) => a.t.sx_busy = false,
        Job::Log(Tab::Compressor, s) => crate::compressor_tab::on_log(a, &s),
        Job::Done(Tab::Compressor) => crate::compressor_tab::on_done(a),
        Job::Log(_, s) => st_log(a, &s),
        Job::Found(res, hw) => {
            a.t.hub_hw = format!(
                "this machine: {:.0} GB RAM for weights, {:.1} GB VRAM, vaults {:.0} GB free, downloads {:.0} GB free",
                hw.ram_w / 1e9,
                hw.vram / 1e9,
                hw.vault_free / 1e9,
                hw.dl_free / 1e9
            );
            a.status = format!("{} models - checking each against this machine ...", res.len());
            a.t.hub_res = res;
        }
        Job::Assessed(x) => {
            a.t.hub_assessed.insert(x.repo.clone(), x);
        }
        Job::Status(s) => a.status = s,
        Job::Done(Tab::Models) => {
            a.t.hub_busy = false;
            hub_installed(a);
        }
        Job::Done(_) => {
            a.t.st_busy = false;
            folders_refresh(a);
        }
    }
}

fn do_confirm(a: &mut App, c: Confirm) {
    match c {
        Confirm::Optimizer(x) => crate::optimizer_tab::confirmed(a, x),
        Confirm::VaultMove => crate::vault_move::confirmed(a),
        Confirm::DeleteChat(id) => {
            cube_core::convs::delete(&a.p.conversations(), &id);
            if let Some(d) = cube_core::session::ledger_dir(&a.p, &paths::Config(cube_core::paths::defaults()), &id) {
                let _ = std::fs::remove_dir_all(d);
            }
            a.conv = None;
            a.refresh_convs(true);
        }
        Confirm::DeleteArtifact(n) => {
            let _ = a.tools().artifacts.delete_artifact(&n);
            a.t.art_name = None;
            a.t.art_path = None;
            a.t.art_text.clear();
            a.t.art_head = "artifact deleted".into();
            a.t.art_files.clear();
            a.t.art_hist.clear();
            artifacts_refresh(a);
        }
        Confirm::Revert(n, v) => {
            a.status = a.tools().artifacts.act(&json!({"action": "revert", "name": n, "version": v}));
            artifacts_refresh(a);
        }
        Confirm::Install(repo) => hub_install(a, repo),
        Confirm::Compress(src, dst) => hub_compress(a, src, dst),
        Confirm::Move(src, dst) => {
            if !release_chat(a) {
                return;
            }
            a.t.st_busy = true;
            let tx = a.jtx.clone();
            std::thread::spawn(move || {
                let t2 = tx.clone();
                if let Err(e) = cube_core::storage::move_vault(&src, &dst, &mut |s| {
                    let _ = t2.send(Job::Log(Tab::Folders, s));
                }) {
                    let _ = tx.send(Job::Log(Tab::Folders, format!("move stopped: {e:#}")));
                }
                let _ = tx.send(Job::Done(Tab::Folders));
            });
        }
        Confirm::UninstallSearxng => searxng_job(a, false),
        Confirm::RemoveCheckpoint(d) => hub_remove(a, d, None),
        Confirm::RemoveVault(v, name) => hub_remove(a, v, Some(name)),
        Confirm::RemoveFolder(p) => {
            let mut c = paths::Config::load(&a.p);
            paths::remove_model_dir(&a.p, &mut c, &p);
            let _ = c.save(&a.p);
            folders_refresh(a);
        }
        Confirm::Approve(n) => {
            let src = a.p.plugins().join("pending").join(format!("{n}.py"));
            let dst = a.p.plugins().join(format!("{n}.py"));
            if dst.exists() {
                a.status = format!("plugins/{n}.py already exists.");
                return;
            }
            if let Err(e) = std::fs::rename(&src, &dst) {
                a.status = format!("cannot approve: {e}");
                return;
            }
            a.reload_tools();
            let ok = a.tools().get(&n).map_or(false, |t| t.broken().is_none());
            if ok {
                let mut on = a.cfg.enabled_plugins();
                if !on.contains(&n) {
                    on.push(n.clone());
                }
                a.cfg.set("enabled_plugins", json!(on));
                a.save_cfg();
                a.status = format!("plugin '{n}' approved and enabled");
            } else {
                a.status = format!("plugin '{n}' failed to load: {}", a.tools().get(&n).and_then(|t| t.broken()).unwrap_or_else(|| "not loaded".into()));
            }
            plugins_refresh_pending(a);
        }
        Confirm::Discard(n) => {
            let _ = std::fs::remove_file(a.p.plugins().join("pending").join(format!("{n}.py")));
            plugins_refresh_pending(a);
        }
        Confirm::DeleteSkill(n) => {
            cube_core::skills::delete(&a.p.skills(), &n);
            a.t.sk_old = None;
            a.t.sk_sel = None;
            a.t.sk_name.clear();
            a.t.sk_desc.clear();
            a.t.sk_body.clear();
            a.skills = cube_core::skills::load(&a.p.skills());
        }
    }
}

fn do_prompt(a: &mut App, pr: Prompt) {
    let f = |i: usize| pr.fields.get(i).map(|x| x.1.trim().to_string()).unwrap_or_default();
    match pr.kind {
        PromptKind::RenameChat => {
            if !f(0).is_empty() {
                if let Some(c) = a.conv.as_mut() {
                    c["title"] = json!(f(0));
                }
                a.save_conv();
            }
        }
        PromptKind::NewArtifact => {
            if f(0).is_empty() {
                return;
            }
            let t = if f(1).is_empty() { "note".to_string() } else { f(1).to_lowercase() };
            a.status = a.tools().artifacts.act(&json!({"action": "create", "name": f(0), "type": t, "title": f(0)}));
            let n = cube_core::tools::artifact::slug(&f(0));
            a.t.art_name = Some(n.clone());
            artifacts_refresh(a);
            art_show(a, &n, false);
        }
        PromptKind::NewFile => {
            if let (Some(n), false) = (a.t.art_name.clone(), f(0).is_empty()) {
                a.status = a.tools().artifacts.act(&json!({"action": "write", "name": n, "path": f(0), "content": ""}));
                a.t.art_path = Some(f(0).replace('\\', "/").trim_matches('/').to_string());
                artifacts_refresh(a);
            }
        }
        PromptKind::TestPlugin(n) => {
            let tl = a.tools();
            let props: Vec<String> = tl.get(&n).and_then(|t| t.parameters()["properties"].as_object().map(|o| o.keys().cloned().collect())).unwrap_or_default();
            let mut args = serde_json::Map::new();
            for (i, k) in props.iter().enumerate() {
                let v = f(i);
                if !v.is_empty() {
                    args.insert(k.clone(), serde_json::from_str::<J>(&v).ok().filter(|x| !x.is_string() || v.starts_with('"')).unwrap_or(json!(v)));
                }
            }
            let r = tl.run(&n, &J::Object(args));
            a.t.view = Some((format!("{n} result"), r.chars().take(3000).collect()));
        }
    }
}

pub fn dialogs(a: &mut App, ctx: &egui::Context) {
    if let Some((title, text, what)) = a.confirm.clone() {
        let mut done: Option<bool> = None;
        egui::Window::new(title).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            ui.label(&text);
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Yes").color(ACCENT)).clicked() {
                    done = Some(true);
                }
                if ui.button("No").clicked() {
                    done = Some(false);
                }
            });
        });
        if let Some(y) = done {
            a.confirm = None;
            if y {
                do_confirm(a, what);
            }
        }
    }
    if let Some(mut pr) = a.t.prompt.clone() {
        let mut done: Option<bool> = None;
        egui::Window::new(pr.title.clone()).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            for (label, v) in pr.fields.iter_mut() {
                ui.label(label.as_str());
                let r = ui.add(TextEdit::singleline(v).desired_width(380.0));
                if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    done = Some(true);
                }
            }
            ui.horizontal(|ui| {
                if ui.button(RichText::new("OK").color(ACCENT)).clicked() {
                    done = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    done = Some(false);
                }
            });
        });
        match done {
            Some(true) => {
                a.t.prompt = None;
                do_prompt(a, pr);
            }
            Some(false) => a.t.prompt = None,
            None => a.t.prompt = Some(pr),
        }
    }
    if let Some((title, text)) = a.t.view.clone() {
        let mut open = true;
        egui::Window::new(title).open(&mut open).default_size([820.0, 520.0]).vscroll(true).show(ctx, |ui| {
            let mut t = text.clone();
            ui.add(TextEdit::multiline(&mut t).code_editor().desired_width(f32::INFINITY).interactive(true));
        });
        if !open {
            a.t.view = None;
        }
    }
    let _ = is_vault;
}
