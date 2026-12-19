//! The Chat page: sessions list (search, pins, recency groups, right-click actions), the transcript with each turn's
//! tool calls folded into a "Worked · N steps" log, inline approval cards, and the composer.

use crate::tabs::{Confirm, Prompt, PromptKind};
use crate::{App, ACCENT, ASST, BAD, DIM, THINK, TOOL};
use eframe::egui::{self, Color32, RichText, ScrollArea, TextEdit};
use serde_json::{json, Value as J};

pub const BUBBLE: Color32 = Color32::from_rgb(0x2c, 0x30, 0x3a);
pub const CARD: Color32 = Color32::from_rgb(0x27, 0x29, 0x2e);
pub const LINE: Color32 = Color32::from_rgb(0x3a, 0x3d, 0x44);

/// What a click in the transcript asked for, applied after drawing.
enum Act {
    Copy(String),
    Edit(usize),
    Retry(usize),
    Fork(usize),
    View(String, String),
    DockArtifact(String),
    DockText(String, String),
}

// ------------------------------------------------------------------ sessions

fn day_group(updated: f64, now: f64) -> &'static str {
    let day = 86400.0;
    let today0 = now - (now % day); // UTC day start: close enough for grouping
    if updated >= today0 {
        "Today"
    } else if updated >= today0 - day {
        "Yesterday"
    } else if updated >= today0 - 7.0 * day {
        "Previous 7 days"
    } else if updated >= today0 - 30.0 * day {
        "Previous 30 days"
    } else {
        "Older"
    }
}

pub fn sessions(a: &mut App, ctx: &egui::Context) {
    if !a.ui.show_sessions {
        return;
    }
    egui::SidePanel::left("sessions").resizable(true).default_width(250.0).width_range(180.0..=420.0).show(ctx, |ui| {
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let w = ui.available_width();
            if ui.add_sized([w, 30.0], egui::Button::new(RichText::new("✏  New chat").color(ACCENT)).corner_radius(6.0)).on_hover_text("Ctrl+N").clicked() {
                a.new_chat();
            }
        });
        ui.add_space(4.0);
        let r = ui.add(TextEdit::singleline(&mut a.ui.conv_q).hint_text("🔍 Search chats  (Ctrl+Shift+F)").desired_width(f32::INFINITY));
        if a.ui.focus_search {
            r.request_focus();
            a.ui.focus_search = false;
        }
        ui.add_space(4.0);
        ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            let cur = a.conv.as_ref().map(|c| c["id"].clone());
            let q = a.ui.conv_q.trim().to_string();
            let now = cube_core::convs::now_f();
            let mut last_group = "";
            let mut pick = None;
            let mut act: Option<(&'static str, J)> = None;
            let mut shown = 0;
            for c in &a.convs {
                if !cube_core::convs::matches(c, &q) {
                    continue;
                }
                shown += 1;
                let pinned = c["pinned"].as_bool().unwrap_or(false);
                let g = if pinned { "📌 Pinned" } else { day_group(c["updated"].as_f64().unwrap_or(0.0), now) };
                if g != last_group && q.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new(g).color(DIM).small().strong());
                    last_group = g;
                }
                let title = c["title"].as_str().unwrap_or("").to_string();
                let sel = Some(&c["id"]) == cur.as_ref();
                let r = ui.with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| ui.add(egui::SelectableLabel::new(sel, RichText::new(&title)))).inner;
                if r.clicked() && !a.busy {
                    pick = Some(c.clone());
                }
                if !q.is_empty() {
                    if let Some(s) = cube_core::convs::snippet(c, &q) {
                        ui.label(RichText::new(s).color(DIM).small());
                    }
                }
                r.context_menu(|ui| {
                    if ui.button(if pinned { "Unpin" } else { "📌 Pin" }).clicked() {
                        act = Some(("pin", c.clone()));
                        ui.close_menu();
                    }
                    if ui.button("Rename").clicked() {
                        act = Some(("rename", c.clone()));
                        ui.close_menu();
                    }
                    if ui.button("Fork (copy)").clicked() {
                        act = Some(("fork", c.clone()));
                        ui.close_menu();
                    }
                    if ui.button("Export as Markdown").clicked() {
                        act = Some(("export", c.clone()));
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button(RichText::new("Delete").color(BAD)).clicked() {
                        act = Some(("delete", c.clone()));
                        ui.close_menu();
                    }
                });
            }
            if shown == 0 {
                ui.label(RichText::new(if q.is_empty() { "No chats yet." } else { "No chat matches." }).color(DIM));
            }
            if let Some(c) = pick {
                a.conv = Some(c);
            }
            if let Some((k, c)) = act {
                session_action(a, k, c);
            }
        });
    });
}

pub fn session_action(a: &mut App, k: &str, c: J) {
    let dir = a.p.conversations();
    let id = c["id"].as_str().unwrap_or("").to_string();
    match k {
        "pin" => {
            let mut c = c;
            let p = !c["pinned"].as_bool().unwrap_or(false);
            c["pinned"] = json!(p);
            let _ = cube_core::convs::save(&dir, &mut c);
            if a.conv.as_ref().map_or(false, |x| x["id"] == c["id"]) {
                a.conv = Some(c);
            }
            a.convs = cube_core::convs::list(&dir);
        }
        "rename" => {
            if !a.busy {
                a.conv = Some(c.clone());
                a.t.prompt = Some(Prompt { title: "Rename chat".into(), fields: vec![("New title".into(), c["title"].as_str().unwrap_or("").into())], kind: PromptKind::RenameChat });
            }
        }
        "fork" => {
            if !a.busy {
                let n = c["messages"].as_array().map_or(0, |m| m.len());
                let f = cube_core::convs::fork(&dir, &c, n);
                a.conv = Some(f);
                a.convs = cube_core::convs::list(&dir);
                a.status = "forked the chat".into();
            }
        }
        "export" => {
            let name: String = c["title"].as_str().unwrap_or("chat").chars().map(|ch| if ch.is_alphanumeric() || ch == ' ' || ch == '-' { ch } else { '_' }).collect();
            if let Some(f) = rfd::FileDialog::new().set_file_name(format!("{}.md", name.trim())).add_filter("Markdown", &["md"]).save_file() {
                match std::fs::write(&f, cube_core::convs::to_markdown(&c)) {
                    Ok(()) => a.status = format!("exported to {}", f.display()),
                    Err(e) => a.status = format!("export failed: {e}"),
                }
            }
        }
        "delete" => {
            if !a.busy {
                let t = c["title"].as_str().unwrap_or("").to_string();
                a.ask("Delete chat", &format!("Delete '{t}' permanently?"), Confirm::DeleteChat(id));
            }
        }
        _ => {}
    }
}

// ------------------------------------------------------------------ chat page

pub fn page(a: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().frame(egui::Frame::new().fill(ctx.style().visuals.panel_fill).inner_margin(egui::Margin::symmetric(14, 8))).show(ctx, |ui| {
        let panel_w = ui.available_width();
        // header: chat title, model chip, load / unload
        ui.horizontal(|ui| {
            let title = a.conv.as_ref().and_then(|c| c["title"].as_str().map(str::to_string)).unwrap_or_else(|| "New chat".into());
            ui.allocate_ui_with_layout(egui::vec2((panel_w * 0.45).max(120.0), 26.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(title).size(16.0).strong()).truncate());
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(a.ui.show_dock, "Side panel").on_hover_text("Side panel: artifact, web, terminal (Ctrl+J)").clicked() {
                    a.ui.show_dock = !a.ui.show_dock;
                }
                if ui.add_enabled(!a.busy, egui::Button::new("Unload")).clicked() {
                    a.unload_model();
                }
                if ui.add_enabled(!a.busy, egui::Button::new("Load")).clicked() {
                    a.load_model();
                }
                let chip = crate::shell::short_model(a);
                ui.add(egui::Label::new(RichText::new(chip.clone()).color(DIM)).truncate()).on_hover_text(&a.model_label);
            });
        });
        ui.add(egui::Separator::default().spacing(4.0));
        let composer_h = 128.0;
        let avail = (ui.available_height() - composer_h).max(120.0);
        let mut acts = Vec::new();
        ScrollArea::vertical().id_salt("transcript").stick_to_bottom(true).auto_shrink([false; 2]).max_height(avail).show(ui, |ui| {
            let w = ui.available_width().min(900.0);
            ui.vertical_centered(|ui| {
                ui.set_max_width(w);
                ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                    transcript(a, ui, &mut acts);
                    approval_card(a, ui);
                    ui.add_space(12.0);
                });
            });
        });
        for x in acts {
            apply(a, x);
        }
        composer(a, ui, panel_w);
    });
}

/// A memory that summarised messages now removed no longer matches the chat: drop it.
fn drop_memory_past(c: &mut J) {
    let n = c["messages"].as_array().map_or(0, |m| m.len());
    if c["memory"]["upto"].as_u64().map_or(false, |u| u as usize > n) {
        if let Some(o) = c.as_object_mut() {
            o.remove("memory");
        }
    }
}

fn apply(a: &mut App, x: Act) {
    match x {
        Act::Copy(t) => {
            a.ctx.copy_text(t);
            a.status = "copied".into();
        }
        Act::View(t, b) => a.t.view = Some((t, b)),
        Act::Edit(i) if !a.busy => {
            let typed = a.conv.as_ref().and_then(|c| c["messages"].get(i).map(|m| m["meta"]["typed"].as_str().or(m["content"].as_str()).unwrap_or("").to_string())).unwrap_or_default();
            if let Some(c) = a.conv.as_mut() {
                c["messages"].as_array_mut().unwrap().truncate(i);
                drop_memory_past(c);
            }
            a.save_conv();
            a.input = typed;
            a.ui.focus_input = true;
            a.status = "edit the message and send it again (the later messages were removed)".into();
        }
        Act::Retry(u) if !a.busy => {
            if let Some(c) = a.conv.as_mut() {
                c["messages"].as_array_mut().unwrap().truncate(u + 1);
                drop_memory_past(c);
            }
            a.save_conv();
            a.run_reply();
        }
        Act::Fork(n) if !a.busy => {
            if let Some(c) = a.conv.clone() {
                let f = cube_core::convs::fork(&a.p.conversations(), &c, n);
                a.conv = Some(f);
                a.convs = cube_core::convs::list(&a.p.conversations());
                a.status = "forked from this point".into();
            }
        }
        Act::DockArtifact(n) => {
            crate::tabs::artifacts_refresh(a);
            crate::tabs::art_show(a, &n, false);
            a.ui.show_dock = true;
            a.ui.dock_tab = crate::shell::Dock::Artifact;
        }
        Act::DockText(title, text) => {
            a.ui.web.page = Some(cube_core::reader::Page { url: title.clone(), title, text, links: Vec::new() });
            a.ui.show_dock = true;
            a.ui.dock_tab = crate::shell::Dock::Web;
        }
        _ => a.status = "wait for the reply to finish".into(),
    }
}

fn composer(a: &mut App, ui: &mut egui::Ui, panel_w: f32) {
    let enter_sends = a.cfg.get("enter_sends").as_bool().unwrap_or(true);
    egui::Frame::new().fill(CARD).stroke(egui::Stroke::new(1.0_f32, LINE)).corner_radius(10.0).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let te = TextEdit::multiline(&mut a.input)
            .hint_text(if enter_sends { "Message the model …  Enter sends, Shift+Enter new line, /skill-name inserts a skill" } else { "Message the model …  Ctrl+Enter sends, /skill-name inserts a skill" })
            .desired_rows(3)
            .frame(false)
            .desired_width(f32::INFINITY);
        // Enter must not reach the text box when it sends
        let enter_now = ui.input(|i| i.key_pressed(egui::Key::Enter));
        let (shift, cmd) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
        let had_focus = ui.memory(|m| m.focused()) == Some(egui::Id::new("composer"));
        let send_key = had_focus && enter_now && ((enter_sends && !shift) || cmd);
        if send_key {
            ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter) || i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter));
        }
        let r = ui.add_sized([ui.available_width(), 64.0], te.id(egui::Id::new("composer")));
        if a.ui.focus_input {
            r.request_focus();
            a.ui.focus_input = false;
        }
        ui.horizontal(|ui| {
            // tools / skills summary chips
            let tools: Vec<String> = {
                let t = a.tools();
                a.cfg.enabled_plugins().into_iter().filter(|n| t.get(n).is_some() || n.starts_with("mcp__")).collect()
            };
            let nsk = a.skills.len();
            ui.label(RichText::new(format!("🔧 {} tools", tools.len())).color(DIM).small()).on_hover_text(if tools.is_empty() { "no tools on".into() } else { tools.join(", ") });
            ui.label(RichText::new(format!("📘 {nsk} skills")).color(DIM).small()).on_hover_text(a.skills.iter().map(|s| format!("/{}", s.name)).collect::<Vec<_>>().join("  "));
            if a.cfg.bool("think") {
                ui.label(RichText::new("💭 thinking on").color(DIM).small());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if a.busy {
                    if ui.button("Force stop").on_hover_text("The engine aborts at the next token").clicked() {
                        a.forced = true;
                        a.stop_runs();
                        a.worker.force_stop();
                        a.status = "force stop: the engine aborts at the next token".into();
                    }
                    if ui.button(RichText::new("■ Stop").color(BAD)).on_hover_text("End after the current step").clicked() {
                        a.stop_runs();
                        a.worker.request_stop();
                        a.status = "stopping after the current step ...".into();
                    }
                } else if ui.add_enabled(!a.input.trim().is_empty(), egui::Button::new(RichText::new("Send ▶").color(ACCENT)).min_size([84.0, 26.0].into())).clicked() || send_key {
                    while a.input.ends_with('\n') {
                        a.input.pop();
                    }
                    a.send();
                }
            });
        });
    });
    let _ = panel_w;
}

// ------------------------------------------------------------------ transcript

fn md(a: &mut App, ui: &mut egui::Ui, text: &str) {
    egui_commonmark::CommonMarkViewer::new().show(ui, &mut a.ui.md, text);
}

fn think_block(ui: &mut egui::Ui, id: impl std::hash::Hash, text: &str) {
    let words = text.split_whitespace().count();
    egui::CollapsingHeader::new(RichText::new(format!("💭 Thought · {words} words")).color(THINK).small()).id_salt(id).default_open(false).show(ui, |ui| {
        ui.label(RichText::new(text.trim()).italics().color(THINK));
    });
}

/// "web · search · rust egui" for a call.
fn call_label(name: &str, args: &J) -> String {
    let act = args["action"].as_str().unwrap_or("");
    let target = ["name", "query", "url", "path", "expression", "command", "q"].iter().find_map(|k| args[*k].as_str()).unwrap_or("");
    let target: String = target.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(70).collect();
    [name, act, &target].iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" · ")
}

fn user_bubble(a: &mut App, ui: &mut egui::Ui, i: usize, m: &J, acts: &mut Vec<Act>) {
    let typed = m["meta"]["typed"].as_str().or(m["content"].as_str()).unwrap_or("").to_string();
    ui.add_space(10.0);
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
        let maxw = (ui.available_width() * 0.82).max(200.0);
        egui::Frame::new().fill(BUBBLE).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
            ui.set_max_width(maxw);
            ui.add(egui::Label::new(&typed).wrap());
            if let Some(s) = m["meta"]["skills"].as_array().filter(|s| !s.is_empty()) {
                ui.label(RichText::new(format!("skills: {}", s.iter().filter_map(|x| x.as_str()).map(|x| format!("/{x}")).collect::<Vec<_>>().join(", "))).color(DIM).italics().small());
            }
        });
    });
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
        if ui.small_button("Copy").clicked() {
            acts.push(Act::Copy(typed.clone()));
        }
        if ui.add_enabled(!a.busy, egui::Button::new("Edit").small()).on_hover_text("Edit and resend (removes the replies after it)").clicked() {
            acts.push(Act::Edit(i));
        }
    });
}

/// One assistant turn: messages `s..e` (assistant / tool), after the user message at `u` (if any).
fn turn(a: &mut App, ui: &mut egui::Ui, msgs: &[J], s: usize, e: usize, u: Option<usize>, name: &str, acts: &mut Vec<Act>) {
    let cid = a.conv.as_ref().map(|c| c["id"].to_string()).unwrap_or_default();
    let last_asst = (s..e).rev().find(|&k| msgs[k]["role"] == "assistant");
    let final_i = last_asst.filter(|&k| msgs[k]["tool_calls"].as_array().map_or(true, |t| t.is_empty()));
    // steps: (call name, args, result text)
    let mut steps: Vec<(String, J, Option<String>)> = Vec::new();
    let mut narration: Vec<(usize, String)> = Vec::new();
    let mut thoughts: Vec<(usize, String)> = Vec::new();
    for k in s..e {
        let m = &msgs[k];
        if Some(k) == final_i {
            continue;
        }
        match m["role"].as_str().unwrap_or("") {
            "assistant" => {
                if let Some(t) = m["thinking"].as_str().filter(|t| !t.trim().is_empty()) {
                    thoughts.push((steps.len(), t.to_string()));
                }
                if let Some(c) = m["content"].as_str().filter(|c| !c.trim().is_empty()) {
                    narration.push((steps.len(), c.to_string()));
                }
                for tc in m["tool_calls"].as_array().cloned().unwrap_or_default() {
                    let f = if tc["function"].is_object() { tc["function"].clone() } else { tc.clone() };
                    let args = match &f["arguments"] {
                        J::String(s) => serde_json::from_str(s).unwrap_or(json!({"raw": s})),
                        v => v.clone(),
                    };
                    steps.push((f["name"].as_str().unwrap_or("tool").to_string(), args, None));
                }
            }
            "tool" => {
                let res = m["content"].as_str().unwrap_or("").to_string();
                if let Some(st) = steps.iter_mut().find(|x| x.2.is_none()) {
                    st.2 = Some(res);
                } else {
                    steps.push((m["meta"]["tool"].as_str().unwrap_or("tool").to_string(), J::Null, Some(res)));
                }
            }
            _ => {}
        }
    }
    ui.add_space(10.0);
    ui.label(RichText::new(name).color(ASST).strong());
    if !steps.is_empty() || !narration.is_empty() {
        let names: Vec<String> = {
            let mut v: Vec<String> = steps.iter().map(|x| x.0.clone()).collect();
            v.dedup();
            v
        };
        let fails = steps.iter().filter(|x| x.2.as_deref().map_or(false, |r| r.starts_with("error"))).count();
        let head = format!("⚙ Worked · {} step{}{}  ·  {}", steps.len(), if steps.len() == 1 { "" } else { "s" }, if fails > 0 { format!(" · {fails} failed") } else { String::new() }, names.join(", "));
        egui::Frame::new().fill(CARD).corner_radius(8.0).inner_margin(egui::Margin::symmetric(8, 4)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::CollapsingHeader::new(RichText::new(head).color(TOOL)).id_salt(("work", &cid, s)).default_open(false).show(ui, |ui| {
                for (si, (n, args, res)) in steps.iter().enumerate() {
                    for (_, t) in thoughts.iter().filter(|x| x.0 == si) {
                        think_block(ui, ("wt", &cid, s, si), t);
                    }
                    for (_, t) in narration.iter().filter(|x| x.0 == si) {
                        ui.label(RichText::new(t.trim()).color(DIM));
                    }
                    step_row(ui, (&cid, s, si), n, args, res.as_deref(), acts);
                }
                for (_, t) in narration.iter().filter(|x| x.0 >= steps.len()) {
                    ui.label(RichText::new(t.trim()).color(DIM));
                }
            });
        });
    }
    if let Some(k) = final_i {
        let m = &msgs[k];
        if let Some(t) = m["thinking"].as_str().filter(|t| !t.trim().is_empty()) {
            think_block(ui, ("think", &cid, k), t);
        }
        let content = m["content"].as_str().unwrap_or("").to_string();
        if !content.is_empty() {
            md(a, ui, &content);
        }
        ui.horizontal(|ui| {
            if ui.small_button("Copy").on_hover_text("Copy the reply").clicked() {
                acts.push(Act::Copy(content.clone()));
            }
            if let Some(u) = u {
                if ui.add_enabled(!a.busy, egui::Button::new("↻ Retry").small()).on_hover_text("Run this reply again").clicked() {
                    acts.push(Act::Retry(u));
                }
            }
            if ui.add_enabled(!a.busy, egui::Button::new("🔀 Fork").small()).on_hover_text("A new chat with the messages up to here").clicked() {
                acts.push(Act::Fork(e));
            }
            if let Some(st) = m["meta"]["stats"].as_str() {
                ui.add(egui::Label::new(RichText::new(st).color(DIM).small()).truncate()).on_hover_text(st);
            }
        });
    }
}

fn step_row(ui: &mut egui::Ui, id: impl std::hash::Hash, n: &str, args: &J, res: Option<&str>, acts: &mut Vec<Act>) {
    let (mark, col) = match res {
        None => ("…", DIM),
        Some(r) if r.starts_with("error") => ("✖", BAD),
        Some(_) => ("✔", ASST),
    };
    let short: String = res.unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
    egui::CollapsingHeader::new(RichText::new(format!("{mark} {}", call_label(n, args))).monospace().color(col)).id_salt(id).default_open(false).show(ui, |ui| {
        if !args.is_null() {
            ui.label(RichText::new(serde_json::to_string_pretty(args).unwrap_or_default().chars().take(3000).collect::<String>()).monospace().small().color(DIM));
        }
        if let Some(r) = res {
            let shown: String = r.chars().take(2500).collect();
            ui.label(RichText::new(&shown).monospace().small());
            ui.horizontal(|ui| {
                if r.chars().count() > 2500 && ui.small_button("View all").clicked() {
                    acts.push(Act::View(format!("{n} result"), r.to_string()));
                }
                if ui.small_button("Copy").clicked() {
                    acts.push(Act::Copy(r.to_string()));
                }
                if n == "artifact" {
                    if let Some(name) = args["name"].as_str() {
                        if ui.small_button("Open in side panel").clicked() {
                            acts.push(Act::DockArtifact(cube_core::tools::artifact::slug(name)));
                        }
                    }
                } else if ui.small_button("Show in side panel").clicked() {
                    acts.push(Act::DockText(call_label(n, args), r.to_string()));
                }
            });
        }
    });
    if !short.is_empty() {
        ui.label(RichText::new(format!("    {short}")).color(DIM).small());
    }
}

fn transcript(a: &mut App, ui: &mut egui::Ui, acts: &mut Vec<Act>) {
    let name = a.conv.as_ref().and_then(|c| c["vault"].as_str().map(str::to_string)).filter(|s| !s.is_empty()).unwrap_or_else(|| a.cfg.str("vault"));
    let name = std::path::Path::new(&name).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let msgs: Vec<J> = a.conv.as_ref().and_then(|c| c["messages"].as_array().cloned()).unwrap_or_default();
    if msgs.is_empty() && a.live.is_none() {
        empty_state(a, ui);
    }
    let upto = a.conv.as_ref().map_or(0, crate::mem_upto);
    let mem = a.conv.as_ref().and_then(|c| c["memory"]["text"].as_str().map(str::to_string));
    let mut i = 0;
    let mut last_user = None;
    let mut divided = false;
    while i < msgs.len() {
        if upto > 0 && !divided && i >= upto {
            divided = true;
            memory_divider(ui, upto, mem.as_deref().unwrap_or(""), a.conv.as_ref().and_then(|c| c["memory"]["batches"].as_u64()).unwrap_or(1));
        }
        if msgs[i]["role"] == "user" {
            user_bubble(a, ui, i, &msgs[i], acts);
            last_user = Some(i);
            i += 1;
            continue;
        }
        let s = i;
        while i < msgs.len() && msgs[i]["role"] != "user" {
            i += 1;
        }
        turn(a, ui, &msgs, s, i, last_user, &name, acts);
    }
    live(a, ui, &name, acts);
}

/// Where the conversation memory ends: the messages above were summarised into it and are no longer in the prompt.
fn memory_divider(ui: &mut egui::Ui, upto: usize, text: &str, batches: u64) {
    ui.add_space(10.0);
    egui::Frame::new().fill(CARD).stroke(egui::Stroke::new(1.0_f32, LINE)).corner_radius(8.0).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::CollapsingHeader::new(RichText::new(format!("🗐 Conversation memory: the first {upto} messages are summarised ({batches} batch{}) and no longer in the prompt", if batches == 1 { "" } else { "es" })).color(THINK))
            .id_salt("memdiv")
            .default_open(false)
            .show(ui, |ui| {
                ui.label(RichText::new(text).color(DIM));
            });
    });
}

fn empty_state(a: &mut App, ui: &mut egui::Ui) {
    ui.add_space(60.0);
    ui.vertical_centered(|ui| {
        crate::shell::logo(ui, 48.0);
        ui.label(RichText::new("Cube Harness").size(26.0).strong());
        ui.add_space(4.0);
        ui.label(RichText::new(crate::shell::short_model(a)).color(DIM));
        ui.add_space(16.0);
        for s in ["Explain what this model's KEEL setting does", "Write a Python script that renames photos by date", "Search the web for the latest egui release notes", "Make an HTML artifact: a pomodoro timer"] {
            if ui.add_sized([420.0, 30.0], egui::Button::new(RichText::new(s).color(Color32::from_gray(200))).corner_radius(8.0)).clicked() {
                a.input = s.to_string();
                a.ui.focus_input = true;
            }
        }
        ui.add_space(10.0);
        ui.label(RichText::new("Ctrl+K commands · Ctrl+N new chat · Ctrl+B chats · Ctrl+J side panel · Ctrl+, settings").color(DIM).small());
    });
}

fn live(a: &mut App, ui: &mut egui::Ui, name: &str, acts: &mut Vec<Act>) {
    let Some(l) = &a.live else { return };
    let model = if l.model.is_empty() { name.to_string() } else { l.model.clone() };
    let secs = l.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let nsteps: usize = l.rounds.iter().map(|r| r.items.iter().filter(|it| it.label.starts_with('⚙')).count()).sum();
    let rounds = l.rounds.clone();
    let parts = l.parts.clone();
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(&model).color(ASST).strong());
        ui.spinner();
        ui.label(RichText::new(format!("working · {secs:.0}s{}", if nsteps > 0 { format!(" · {nsteps} step{}", if nsteps == 1 { "" } else { "s" }) } else { String::new() })).color(DIM).small());
    });
    egui::Frame::new().fill(CARD).corner_radius(8.0).inner_margin(egui::Margin::symmetric(8, 6)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if rounds.is_empty() {
            ui.label(RichText::new("reading the prompt …").color(DIM));
        }
        for (ri, r) in rounds.iter().enumerate() {
            let cur = ri + 1 == rounds.len();
            egui::CollapsingHeader::new(RichText::new(format!("Round {} · {}", r.n, r.status)).color(if cur { TOOL } else { DIM }).small()).id_salt(("lround", ri)).default_open(cur).show(ui, |ui| {
                for it in &r.items {
                    ui.horizontal(|ui| {
                        if ui.link(RichText::new(&it.label).monospace()).clicked() && !it.detail.is_empty() {
                            acts.push(Act::View(it.label.clone(), it.detail.clone()));
                        }
                        ui.add(egui::Label::new(RichText::new(&it.status).color(DIM).small()).truncate());
                    });
                }
            });
        }
    });
    for (k, t) in &parts {
        match k.as_str() {
            "think" => {
                ui.label(RichText::new(t).italics().color(THINK));
            }
            "answer" => md(a, ui, t),
            "head" => {
                ui.add_space(6.0);
            }
            _ => {}
        }
    }
}

/// The model asked to run code ("ask" setting): a card in the chat. Allow once is the default; Always switches the
/// setting to auto.
pub fn approval_card(a: &mut App, ui: &mut egui::Ui) {
    let q = a.approval.lock().unwrap().as_ref().map(|x| x.0.clone());
    let Some(q) = q else { return };
    let mut answer: Option<(bool, bool)> = None;
    ui.add_space(8.0);
    egui::Frame::new().fill(Color32::from_rgb(0x33, 0x2c, 0x22)).stroke(egui::Stroke::new(1.0_f32, TOOL)).corner_radius(10.0).inner_margin(10.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("⚠ The model wants to run code").strong().color(TOOL));
        ui.add_space(4.0);
        ui.label(RichText::new(&q).monospace());
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.add(egui::Button::new(RichText::new("Allow once").color(ACCENT).strong()).min_size([100.0, 26.0].into())).clicked() {
                answer = Some((true, false));
            }
            if ui.button("Always allow").on_hover_text("Sets 'Model may run artifact code' to auto").clicked() {
                answer = Some((true, true));
            }
            if ui.button("Deny").clicked() {
                answer = Some((false, false));
            }
        });
    });
    if let Some((ok, always)) = answer {
        answer_approval(a, ok, always);
    }
}

pub fn answer_approval(a: &mut App, ok: bool, always: bool) {
    if let Some((_, tx)) = a.approval.lock().unwrap().take() {
        let _ = tx.send(ok);
    }
    if always {
        a.cfg.set("artifact_run_by_model", json!("auto"));
        a.save_cfg();
        a.configure_tools();
        crate::tabs::config_fill(a);
    }
    a.status = match (ok, always) {
        (true, true) => "allowed - the model now runs artifact code without asking (Settings > Tools to change)".into(),
        (true, false) => "allowed once: the model's run is starting".into(),
        _ => "denied the model's run".into(),
    };
}
