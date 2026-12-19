//! Capabilities pages: MCP servers (data/mcp.json, the Claude Desktop format) and webhooks (data/webhooks.json).

use crate::chat::CARD;
use crate::{App, ACCENT, ASST, BAD, DIM, TOOL};
use eframe::egui::{self, RichText, ScrollArea, TextEdit};
use serde_json::{json, Value as J};

fn head(ui: &mut egui::Ui, t: &str) {
    ui.label(RichText::new(t).size(15.0).strong());
}

/// Claude Desktop's config file on this machine, when there is one.
fn claude_desktop_config() -> Option<std::path::PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(std::path::PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".config"))
    }?;
    let f = base.join("Claude").join("claude_desktop_config.json");
    f.is_file().then_some(f)
}

fn set_enabled(a: &mut App, key: &str, on: bool) {
    let mut en = a.cfg.enabled_plugins();
    en.retain(|x| x != key);
    if on {
        en.push(key.to_string());
    }
    a.cfg.set("enabled_plugins", json!(en));
    a.save_cfg();
}

pub fn mcp(a: &mut App, ctx: &egui::Context) {
    let st = cube_core::mcp::status(&a.p);
    if st.iter().any(|x| x.1.starts_with("starting")) {
        ctx.request_repaint_after(std::time::Duration::from_millis(400));
    }
    egui::SidePanel::left("mcpleft").resizable(true).default_width(380.0).show(ctx, |ui| {
        ui.add_space(6.0);
        head(ui, "MCP servers");
        ui.label(RichText::new("Model Context Protocol servers add tools (files, GitHub, databases, browsers …). Their tools appear as mcp__server__tool. Same config format as Claude Desktop, Cursor and Hermes.").color(DIM).small());
        ui.horizontal(|ui| {
            if ui.button("Reconnect / reload").on_hover_text("Starts new or changed servers and reloads the tool list").clicked() {
                a.reload_tools();
                a.ui.mcp_msg = "reloaded".into();
            }
            if ui.button("Open mcp.json").clicked() {
                let f = cube_core::mcp::config_path(&a.p);
                if !f.exists() {
                    let _ = std::fs::write(&f, "{\n  \"mcpServers\": {}\n}\n");
                }
                let _ = open::that_detached(f);
            }
            if let Some(f) = claude_desktop_config() {
                if ui.button("Import from Claude Desktop").on_hover_text(f.display().to_string()).clicked() {
                    match std::fs::read_to_string(&f).map_err(anyhow::Error::from).and_then(|t| cube_core::mcp::import(&a.p, &t)) {
                        Ok(n) => {
                            a.ui.mcp_msg = format!("imported: {}", n.join(", "));
                            a.reload_tools();
                        }
                        Err(e) => a.ui.mcp_msg = format!("import failed: {e:#}"),
                    }
                }
            }
        });
        ui.separator();
        let enabled = a.cfg.enabled_plugins();
        let mut act: Option<(&str, String)> = None;
        ScrollArea::vertical().id_salt("mcplist").max_height(ui.available_height() - 230.0).show(ui, |ui| {
            if st.is_empty() {
                ui.label(RichText::new("No servers yet - paste a config block below.").color(DIM));
            }
            for (s, state, tools) in &st {
                let key = format!("mcp__{}", s.name);
                egui::Frame::new().fill(CARD).corner_radius(8.0).inner_margin(8.0).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let col = if state.starts_with("connected") { ASST } else if state.starts_with("failed") { BAD } else { DIM };
                        ui.label(RichText::new("⏺").color(col));
                        if ui.selectable_label(a.ui.mcp_sel.as_deref() == Some(&s.name), RichText::new(&s.name).strong()).clicked() {
                            a.ui.mcp_sel = Some(s.name.clone());
                        }
                        ui.label(RichText::new(s.kind()).color(DIM).small());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut on = enabled.contains(&key);
                            if ui.checkbox(&mut on, "tools on").on_hover_text("Offer all of this server's tools to the model").changed() {
                                act = Some((if on { "on" } else { "off" }, key.clone()));
                            }
                        });
                    });
                    ui.add(egui::Label::new(RichText::new(s.line()).monospace().small().color(DIM)).truncate());
                    ui.label(RichText::new(state).color(if state.starts_with("failed") { BAD } else { DIM }).small());
                    let _ = tools;
                });
                ui.add_space(4.0);
            }
        });
        if let Some((k, key)) = act {
            set_enabled(a, &key, k == "on");
        }
        ui.separator();
        ui.label(RichText::new("Add servers: paste an {\"mcpServers\": {...}} block").strong());
        ui.add(TextEdit::multiline(&mut a.ui.mcp_paste).desired_rows(6).desired_width(f32::INFINITY).font(egui::TextStyle::Monospace).hint_text("{\n  \"mcpServers\": {\n    \"fs\": {\"command\": \"npx\", \"args\": [\"-y\", \"@modelcontextprotocol/server-filesystem\", \"C:/work\"]}\n  }\n}"));
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Add").color(ACCENT)).clicked() {
                match cube_core::mcp::import(&a.p, &a.ui.mcp_paste) {
                    Ok(n) => {
                        a.ui.mcp_msg = format!("added {} - starting …", n.join(", "));
                        a.ui.mcp_paste.clear();
                        a.reload_tools();
                    }
                    Err(e) => a.ui.mcp_msg = format!("{e:#}"),
                }
            }
            ui.label(RichText::new(&a.ui.mcp_msg).color(DIM).small());
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        let Some(sel) = a.ui.mcp_sel.clone() else {
            ui.add_space(20.0);
            ui.label(RichText::new("Select a server to see its tools.").color(DIM));
            ui.add_space(10.0);
            ui.label(RichText::new("stdio servers run as child processes (their stderr goes to data\\logs\\mcp_<name>.log); http servers are reached at their URL with optional headers. A server that asks for sampling or roots gets 'not supported'.").color(DIM).small());
            return;
        };
        let Some((s, state, tools)) = st.iter().find(|x| x.0.name == sel) else { return };
        ui.horizontal(|ui| {
            head(ui, &s.name);
            ui.label(RichText::new(state).color(DIM));
        });
        ui.horizontal(|ui| {
            if ui.button(if s.disabled() { "Start server" } else { "Stop server" }).clicked() {
                let _ = cube_core::mcp::set_disabled(&a.p, &s.name, !s.disabled());
                a.reload_tools();
            }
            if ui.button(RichText::new("Remove").color(BAD)).clicked() {
                let _ = cube_core::mcp::remove(&a.p, &s.name);
                a.ui.mcp_sel = None;
                a.reload_tools();
            }
            if ui.button("Log").clicked() {
                let _ = open::that_detached(a.p.logs().join(format!("mcp_{}.log", s.name)));
            }
        });
        ui.label(RichText::new(serde_json::to_string_pretty(&s.spec).unwrap_or_default()).monospace().small().color(DIM));
        ui.separator();
        let enabled = a.cfg.enabled_plugins();
        let all_on = enabled.contains(&format!("mcp__{}", s.name));
        let mut toggles = Vec::new();
        ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            for t in tools {
                let n = format!("mcp__{}__{}", s.name, cube_core::mcp::clean(t["name"].as_str().unwrap_or("")));
                ui.horizontal(|ui| {
                    let mut on = all_on || enabled.contains(&n);
                    if ui.add_enabled(!all_on, egui::Checkbox::new(&mut on, "")).on_hover_text(if all_on { "on: the server's tools are all on" } else { "offer this tool alone" }).changed() {
                        toggles.push((n.clone(), on));
                    }
                    ui.label(RichText::new(t["name"].as_str().unwrap_or("")).monospace().color(TOOL));
                });
                ui.label(RichText::new(t["description"].as_str().unwrap_or("")).small());
                if let Some(p) = t["inputSchema"]["properties"].as_object() {
                    ui.label(RichText::new(format!("args: {}", p.keys().cloned().collect::<Vec<_>>().join(", "))).color(DIM).small());
                }
                ui.add_space(6.0);
            }
        });
        for (n, on) in toggles {
            set_enabled(a, &n, on);
        }
    });
}

pub fn webhooks(a: &mut App, ctx: &egui::Context) {
    let mut cfg = cube_core::webhooks::load(&a.p);
    let port = cube_core::webhooks::port(&cfg);
    let mut changed = false;
    egui::CentralPanel::default().show(ctx, |ui| {
        head(ui, "Webhooks");
        ui.label(RichText::new("Let other programs start a chat: POST to http://127.0.0.1:<port>/webhooks/<route>. Each delivery opens a new chat \"Webhook: <route>\" with the route's prompt, {payload} replaced by the request body. Deliveries queue and run one at a time.").color(DIM).small());
        ui.horizontal(|ui| {
            let mut on = a.cfg.bool("webhooks_on");
            if ui.checkbox(&mut on, RichText::new("Listen for webhooks").strong()).changed() {
                a.cfg.set("webhooks_on", json!(on));
                a.save_cfg();
                crate::shell::webhooks_sync(a);
            }
            match &a.ui.wh {
                Some(l) => ui.label(RichText::new(format!("listening on 127.0.0.1:{}", l.port)).color(ASST)),
                None => ui.label(RichText::new(if a.ui.wh_err.is_empty() { "off".to_string() } else { a.ui.wh_err.clone() }).color(if a.ui.wh_err.is_empty() { DIM } else { BAD })),
            };
            ui.label("port");
            let mut ps = port.to_string();
            if ui.add(TextEdit::singleline(&mut ps).desired_width(60.0)).changed() {
                if let Ok(p) = ps.parse::<u16>() {
                    cfg["port"] = json!(p);
                    changed = true;
                }
            }
        });
        ui.label(RichText::new("Only this PC can reach it (127.0.0.1). A route with a secret needs X-Hub-Signature-256: sha256=<HMAC-SHA256 of the body> - what GitHub sends.").color(DIM).small());
        ui.separator();
        let routes: Vec<(String, J)> = cfg["routes"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
        let mut remove = None;
        for (name, spec) in &routes {
            egui::Frame::new().fill(CARD).corner_radius(8.0).inner_margin(8.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let mut on = spec["enabled"].as_bool().unwrap_or(true);
                    if ui.checkbox(&mut on, RichText::new(name).strong()).changed() {
                        cfg["routes"][name]["enabled"] = json!(on);
                        changed = true;
                    }
                    let url = format!("http://127.0.0.1:{port}/webhooks/{name}");
                    ui.label(RichText::new(&url).monospace().small().color(DIM));
                    if ui.small_button("Copy URL").clicked() {
                        a.ctx.copy_text(url.clone());
                    }
                    if ui.small_button("curl").on_hover_text("Copy a test command").clicked() {
                        let sec = spec["secret"].as_str().unwrap_or("");
                        let body = "{\"text\":\"hello from curl\"}";
                        let sig = if sec.is_empty() { String::new() } else { format!(" -H \"X-Hub-Signature-256: sha256={}\"", cube_core::webhooks::hmac_hex(sec, body.as_bytes())) };
                        a.ctx.copy_text(format!("curl -X POST {url}{sig} -d \"{}\"", body.replace('"', "\\\"")));
                        a.status = "test command copied".into();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button(RichText::new("Remove").color(BAD)).clicked() {
                            remove = Some(name.clone());
                        }
                    });
                });
                ui.label(RichText::new(format!("secret: {}", if spec["secret"].as_str().map_or(true, |s| s.is_empty()) { "none" } else { "set" })).color(DIM).small());
                ui.label(RichText::new(spec["prompt"].as_str().unwrap_or("(default prompt)")).small());
            });
            ui.add_space(4.0);
        }
        if let Some(n) = remove {
            if let Some(o) = cfg["routes"].as_object_mut() {
                o.remove(&n);
            }
            changed = true;
        }
        ui.separator();
        ui.label(RichText::new("New route").strong());
        egui::Grid::new("whnew").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Route name");
            ui.add(TextEdit::singleline(&mut a.ui.wh_new.0).desired_width(220.0).hint_text("github"));
            ui.end_row();
            ui.label("Secret (optional)");
            ui.add(TextEdit::singleline(&mut a.ui.wh_new.1).desired_width(220.0).password(true));
            ui.end_row();
            ui.label("Prompt");
            ui.add(TextEdit::multiline(&mut a.ui.wh_new.2).desired_rows(3).desired_width(480.0).hint_text("Summarise this event and say if I need to act:\n{payload}"));
            ui.end_row();
        });
        if ui.button(RichText::new("Add route").color(ACCENT)).clicked() {
            let n: String = a.ui.wh_new.0.trim().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
            if n.is_empty() {
                a.status = "name the route (letters, digits, - and _)".into();
            } else {
                if !cfg["routes"].is_object() {
                    cfg["routes"] = json!({});
                }
                cfg["routes"][&n] = json!({"secret": a.ui.wh_new.1.trim(), "prompt": a.ui.wh_new.2.trim(), "enabled": true});
                a.ui.wh_new = Default::default();
                changed = true;
            }
        }
        if !a.ui.wh_log.is_empty() || !a.ui.wh_queue.is_empty() {
            ui.separator();
            ui.label(RichText::new(format!("Deliveries ({} waiting)", a.ui.wh_queue.len())).strong());
            for l in a.ui.wh_log.iter().rev().take(20) {
                ui.label(RichText::new(l).monospace().small().color(DIM));
            }
        }
    });
    if changed {
        if let Err(e) = cube_core::webhooks::save(&a.p, &cfg) {
            a.status = format!("cannot save webhooks.json: {e}");
        } else if a.ui.wh.as_ref().map_or(false, |l| l.port != cube_core::webhooks::port(&cfg)) {
            // a new port: restart the listener
            if let Some(l) = a.ui.wh.take() {
                l.stop();
            }
            crate::shell::webhooks_sync(a);
        }
    }
}
