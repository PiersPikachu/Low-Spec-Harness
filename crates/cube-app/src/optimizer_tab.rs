//! Optimizer tab: the storage optimizer for cube files - enable switch, settings, status and actions.
//! Everything it runs is in `cube_core::optimizer`; when the switch is off nothing is spawned or scanned.

use crate::tabs::Confirm;
use crate::{App, Job, ACCENT, ASST, BAD, DIM, TOOL};
use cube_core::optimizer::{self as opt, human_bytes, Action, OptConfig, Status};
use eframe::egui::{self, RichText, ScrollArea};
use serde_json::{json, Value as J};
use std::path::PathBuf;

const MAX_LOG: usize = 200_000;

#[derive(Default)]
pub struct OptState {
    pub busy: bool,
    pub running: String,
    pub log: String,
    pub status: Option<Status>,
    pub status_err: String,
    pub status_busy: bool,
    /// the tab was opened while enabled (status loaded, plan-on-open done)
    pub opened: bool,
    /// folder the bundle buttons act on
    pub folder: String,
}

/// Background results for this tab (sent through the window's job channel).
pub enum OptJob {
    Log(String),
    Status(Result<Box<Status>, String>),
    Done(String),
}

pub fn on_job(a: &mut App, j: OptJob) {
    match j {
        OptJob::Log(s) => {
            let t = &mut a.t.opt;
            t.log.push_str(&s);
            t.log.push('\n');
            if t.log.len() > MAX_LOG {
                let cut = t.log.len() - MAX_LOG;
                let cut = (cut..t.log.len()).find(|&i| t.log.is_char_boundary(i)).unwrap_or(t.log.len());
                t.log.drain(..cut);
            }
        }
        OptJob::Status(r) => {
            a.t.opt.status_busy = false;
            match r {
                Ok(s) => {
                    a.t.opt.status_err.clear();
                    a.t.opt.status = Some(*s);
                }
                Err(e) => a.t.opt.status_err = e,
            }
        }
        OptJob::Done(msg) => {
            a.t.opt.busy = false;
            a.t.opt.running.clear();
            a.status = msg;
            refresh(a);
        }
    }
}

/// A confirmed write action (from the window's confirmation dialog).
pub fn confirmed(a: &mut App, act: Action) {
    start(a, act);
}

fn cfg(a: &App) -> OptConfig {
    OptConfig::from(&a.p, &a.cfg)
}

fn refresh(a: &mut App) {
    let o = cfg(a);
    if !o.enabled || a.t.opt.status_busy || !o.problems().is_empty() {
        return;
    }
    a.t.opt.status_busy = true;
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let r = opt::status(&p, &o).map(Box::new).map_err(|e| format!("{e:#}"));
        let _ = tx.send(Job::Opt(OptJob::Status(r)));
    });
}

fn start(a: &mut App, act: Action) {
    let o = cfg(a);
    if a.t.opt.busy || !o.enabled {
        return;
    }
    a.t.opt.busy = true;
    a.t.opt.running = act.label();
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let t2 = tx.clone();
        let mut log = |s: String| {
            let _ = t2.send(Job::Opt(OptJob::Log(s)));
        };
        let msg = match opt::run(&p, &o, &act, &mut log) {
            Ok((oc, _)) => format!("optimizer {}: {}", act.label(), oc.text()),
            Err(e) => {
                log(format!("! {e:#}"));
                format!("optimizer {}: {e:#}", act.label())
            }
        };
        let _ = tx.send(Job::Opt(OptJob::Done(msg)));
    });
}

/// Ask before anything that writes cube files.
fn ask(a: &mut App, act: Action) {
    let text = match &act {
        Action::MigrateApply => "Migrate every Hermes cube that passes its gates to S1 (minified, duplicate snapshots dropped)?\n\nEach file is gated on the real Hermes reader and an exact inverse, backed up, then replaced atomically. Revert restores the original bytes.".to_string(),
        Action::MigrateRevert => "Restore every migrated cube to its original bytes (sha256-checked)?".to_string(),
        Action::BundleApply(d) => format!("Bundle the cubes in\n{}\n\ninto one _bundle.cvb with a small stub at every path (or rebundle new cubes into it)?\n\nAll members must pass their gates or nothing is written. Revert restores the original files.", d.display()),
        Action::BundleRevert(d) => format!("Unbundle\n{}\n\nevery stub back to its original v1 file (sha256-checked); the bundle is moved to the backups?", d.display()),
        _ => return start(a, act),
    };
    a.ask("Storage optimizer", &text, Confirm::Optimizer(act));
}

fn head(ui: &mut egui::Ui, t: &str) {
    ui.label(RichText::new(t).size(15.0).strong());
}

/// One text setting; written to the config as typed, saved when the field loses focus.
fn text_key(a: &mut App, ui: &mut egui::Ui, key: &str, hint: &str) {
    let mut s = a.cfg.str(key);
    let r = ui.add(egui::TextEdit::singleline(&mut s).hint_text(hint).desired_width(f32::INFINITY));
    if r.changed() {
        a.cfg.set(key, json!(s));
    }
    if r.lost_focus() {
        a.save_cfg();
    }
}

fn settings(a: &mut App, ui: &mut egui::Ui, open: bool) {
    egui::CollapsingHeader::new("Settings").id_salt("optset").default_open(open).show(ui, |ui| {
        egui::Grid::new("optgrid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
            ui.label("Scripts folder");
            text_key(a, ui, "optimizer_dir", "tools\\storage_optimizer (in the harness folder)");
            ui.end_row();
            ui.label("Python");
            text_key(a, ui, "optimizer_python", "python (from PATH)");
            ui.end_row();
            ui.label("State folder");
            text_key(a, ui, "optimizer_state", "data\\optimizer (plans, manifest, backups)");
            ui.end_row();
            ui.label("Scan folders\n(one per line)");
            let mut s = match a.cfg.get("optimizer_roots") {
                J::Array(x) => x.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join("\n"),
                J::String(x) => x.replace(';', "\n"),
                _ => String::new(),
            };
            let r = ui.add(egui::TextEdit::multiline(&mut s).desired_rows(2).hint_text("empty: the scripts' defaults").desired_width(f32::INFINITY));
            if r.changed() {
                let v: Vec<J> = s.lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| json!(l)).collect();
                a.cfg.set("optimizer_roots", J::Array(v));
            }
            if r.lost_focus() {
                a.save_cfg();
            }
            ui.end_row();
            ui.label("Hermes skills folder");
            text_key(a, ui, "optimizer_hermes_skills", "default: the scripts' own");
            ui.end_row();
            ui.label("cube_text_encoder folder");
            text_key(a, ui, "optimizer_cte_dir", "default: the scripts' own");
            ui.end_row();
            ui.label("Bundled cubes folder (tests)");
            text_key(a, ui, "optimizer_cubes", "default: the scripts' own");
            ui.end_row();
            ui.label("Readers allowed")
                .on_hover_text("hermes: only steps the Hermes cube_context_store can read\ncte: also cube_text_encoder-only steps\nany: also steps needing new readers");
            let cur = OptConfig::from(&a.p, &a.cfg).compat;
            egui::ComboBox::from_id_salt("optcompat").selected_text(cur.clone()).show_ui(ui, |ui| {
                for c in ["hermes", "cte", "any"] {
                    if ui.selectable_label(cur == c, c).clicked() {
                        a.cfg.set("optimizer_compat", json!(c));
                        a.save_cfg();
                    }
                }
            });
            ui.end_row();
            ui.label("Minimum saving per step");
            let mut g = OptConfig::from(&a.p, &a.cfg).min_gain;
            let r = ui.add(egui::Slider::new(&mut g, 0.0..=0.9).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
            if r.changed() {
                a.cfg.set("optimizer_min_gain", json!((g * 100.0).round() / 100.0));
            }
            if r.drag_stopped() || r.lost_focus() {
                a.save_cfg();
            }
            ui.end_row();
            ui.label("");
            let mut b = a.cfg.bool("optimizer_plan_on_open");
            if ui.checkbox(&mut b, "Plan when this tab opens (read-only)").changed() {
                a.cfg.set("optimizer_plan_on_open", json!(b));
                a.save_cfg();
            }
            ui.end_row();
        });
    });
}

fn status_panel(a: &mut App, ui: &mut egui::Ui) {
    head(ui, "Status");
    let Some(s) = a.t.opt.status.clone() else {
        if a.t.opt.status_busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("reading status ...").color(DIM));
            });
        } else if !a.t.opt.status_err.is_empty() {
            ui.label(RichText::new(format!("status: {}", a.t.opt.status_err)).color(BAD));
        }
        return;
    };
    let h = &s.checks.hermes;
    let yes = |b: bool| if b { RichText::new("yes").color(ASST) } else { RichText::new("no").color(BAD) };
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Python {}", s.paths.python_version));
        ui.label(RichText::new("·").color(DIM));
        ui.label("cube_text_encoder");
        ui.label(yes(s.checks.cte_found));
        ui.label(RichText::new("·").color(DIM));
        ui.label("Hermes reader:");
        if !h.found {
            ui.label(RichText::new("not found").color(BAD));
        } else {
            ui.label("S4");
            ui.label(yes(h.reads_s4));
            ui.label("S5 stubs");
            ui.label(yes(h.reads_s5));
            ui.label("restore");
            ui.label(yes(h.restore_snapshot));
        }
    });
    for e in &s.errors {
        ui.label(RichText::new(e).color(BAD).small());
    }
    match &s.plan {
        None => {
            ui.label(RichText::new("No plan yet: press Plan (read-only, trial-encodes every candidate step).").color(DIM));
        }
        Some(p) => {
            ui.label(format!(
                "Plan {} ({} readers, min saving {:.0}%): {} files, {} on disk -> {} planned",
                p.generated, p.policy, p.min_gain * 100.0, p.files, human_bytes(p.disk_bytes), human_bytes(p.planned_bytes)
            ));
            let counts: Vec<String> = p.status_counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
            ui.label(RichText::new(counts.join("   ")).color(DIM).small());
            // S5 folders the user removed from this list (Config optimizer_s5_hidden): not shown, never offered here
            let hidden: Vec<String> = match a.cfg.get("optimizer_s5_hidden") {
                J::Array(x) => x.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
                _ => Vec::new(),
            };
            let same = |x: &str, y: &str| x.trim_end_matches(['\\', '/']).eq_ignore_ascii_case(y.trim_end_matches(['\\', '/']));
            let shown: Vec<_> = p.collection.iter().filter(|f| !hidden.iter().any(|h| same(h, &f.folder))).collect();
            if !shown.is_empty() {
                egui::Grid::new("optcol").num_columns(7).spacing([10.0, 4.0]).striped(true).show(ui, |ui| {
                    for x in ["", "state", "members", "now", "bundled", "folder / next", "remove"] {
                        ui.label(RichText::new(x).color(DIM).small());
                    }
                    ui.end_row();
                    for f in shown {
                        let pick = ui.add_enabled(!a.t.opt.busy, egui::Button::new("use").small()).on_hover_text("Bundle buttons act on this folder");
                        if pick.clicked() {
                            a.t.opt.folder = f.folder.clone();
                        }
                        let col = if f.state == "BUNDLED" && f.action == "up to date" { ASST } else { TOOL };
                        ui.label(RichText::new(&f.state).color(col));
                        ui.label(f.members.to_string());
                        ui.label(human_bytes(f.now_bytes));
                        ui.label(human_bytes(f.s5_bytes));
                        ui.label(format!("{}\n{}", f.folder, f.action));
                        ui.horizontal(|ui| {
                            if f.state == "BUNDLED"
                                && ui.add_enabled(!a.t.opt.busy, egui::Button::new("unbundle ...").small())
                                    .on_hover_text("Remove the bundle: every stub back to its original file (sha256-checked), _bundle.cvb moved to the backups")
                                    .clicked()
                            {
                                ask(a, Action::BundleRevert(PathBuf::from(&f.folder)));
                            }
                            if ui.add_enabled(!a.t.opt.busy, egui::Button::new("hide").small())
                                .on_hover_text("Take this folder off the S5 list (files untouched). 'show hidden' below brings it back.")
                                .clicked()
                            {
                                let mut v: Vec<J> = hidden.iter().map(|h| json!(h)).collect();
                                v.push(json!(f.folder));
                                a.cfg.set("optimizer_s5_hidden", J::Array(v));
                                a.save_cfg();
                                if same(&a.t.opt.folder, &f.folder) {
                                    a.t.opt.folder.clear();
                                }
                            }
                        });
                        ui.end_row();
                    }
                });
            }
            if !hidden.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{} S5 folder(s) hidden", hidden.len())).color(DIM).small())
                        .on_hover_text(hidden.join("\n"));
                    if ui.small_button("show hidden").clicked() {
                        a.cfg.set("optimizer_s5_hidden", J::Array(Vec::new()));
                        a.save_cfg();
                    }
                });
            }
            for q in &p.quarantine {
                ui.label(RichText::new(format!("quarantined: {} - {}", q.file, q.reason)).color(BAD).small()).on_hover_text(&q.path);
            }
        }
    }
    let m = &s.manifest;
    let steps: Vec<String> = m.latest_step.iter().map(|(k, v)| format!("{k} {v}")).collect();
    ui.label(format!(
        "Migrated: {} cube paths ({}){}",
        m.paths,
        if steps.is_empty() { "none".into() } else { steps.join(", ") },
        m.last_applied.as_ref().map(|t| format!(", last change {t}")).unwrap_or_default()
    ));
    for b in &m.bundles {
        ui.label(RichText::new(format!("bundle {} {}", human_bytes(b.bytes), b.path)).color(if b.exists { DIM } else { BAD }).small());
    }
    match &s.tests {
        Some(t) => ui.label(RichText::new(format!("Tests {}: {}", t.ran.clone().unwrap_or_default(), if t.pass { "all pass" } else { "FAILURES" })).color(if t.pass { ASST } else { BAD })),
        None => ui.label(RichText::new("Tests: never run").color(DIM)),
    };
}

fn actions(a: &mut App, ui: &mut egui::Ui, ready: bool) {
    head(ui, "Actions");
    let idle = ready && !a.t.opt.busy;
    let reads_s5 = a.t.opt.status.as_ref().map_or(false, |s| s.checks.hermes.reads_s5);
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(ready && !a.t.opt.status_busy, egui::Button::new("Refresh status")).clicked() {
            refresh(a);
        }
        if ui.add_enabled(idle, egui::Button::new(RichText::new("Plan").color(ACCENT))).on_hover_text("Read-only: trial-encodes every candidate step for every cube and folder, writes optimizer_plan.json").clicked() {
            start(a, Action::Plan);
        }
        if ui.add_enabled(idle, egui::Button::new("Audit")).on_hover_text("Re-verify every migrated cube against the manifest (read-only)").clicked() {
            start(a, Action::Audit);
        }
        if ui.add_enabled(idle && cfg!(windows), egui::Button::new("Run tests")).on_hover_text("All regression suites on temp copies of the original cubes (run_tests.bat, ~30 s)").clicked() {
            start(a, Action::Tests);
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("S1 minified cubes:");
        if ui.add_enabled(idle, egui::Button::new("S1 dry run")).on_hover_text("Minify + drop duplicate snapshots in every scanned cube (read-only)").clicked() {
            start(a, Action::MigrateDry);
        }
        if ui.add_enabled(idle, egui::Button::new("S1 apply ...")).clicked() {
            ask(a, Action::MigrateApply);
        }
        if ui.add_enabled(idle, egui::Button::new("S1 revert ...")).clicked() {
            ask(a, Action::MigrateRevert);
        }
    });
    ui.horizontal(|ui| {
        ui.label("S5 bundle folder:");
        ui.add(egui::TextEdit::singleline(&mut a.t.opt.folder).hint_text("pick 'use' in the table, or type a folder").desired_width(f32::INFINITY));
    });
    let folder = PathBuf::from(a.t.opt.folder.trim());
    let o = cfg(a);
    let target = if a.t.opt.folder.trim().is_empty() { Err("no folder".to_string()) } else { opt::bundle_target_ok(&o, &folder) };
    ui.horizontal_wrapped(|ui| {
        let ok = idle && target.is_ok();
        if ui.add_enabled(ok, egui::Button::new("Bundle dry run")).on_disabled_hover_text("pick 'use' on a folder in the table first").clicked() {
            start(a, Action::BundleDry(folder.clone()));
        }
        let why = if !reads_s5 { "the installed Hermes reader cannot read bundle stubs" } else { "bundle (or rebundle new cubes) after every gate passes" };
        if ui.add_enabled(ok && reads_s5, egui::Button::new("Bundle apply ...")).on_hover_text(why).on_disabled_hover_text(why).clicked() {
            ask(a, Action::BundleApply(folder.clone()));
        }
        if ui.add_enabled(ok, egui::Button::new("Bundle revert ...")).clicked() {
            ask(a, Action::BundleRevert(folder.clone()));
        }
        if let Err(e) = &target {
            if !a.t.opt.folder.trim().is_empty() {
                ui.label(RichText::new(e).color(BAD).small());
            }
        }
    });
}

/// Model cubes: the memory plan for the selected model vault (weights unchanged). Runs the tuner, which for a dense model
/// that streams with a GPU tries each draft with layers held in VRAM against none held, requires the same greedy text
/// from every candidate, and saves the fastest to the vault's tuned.json; 'Use in chat' / selecting the model applies it.
fn model_cube(a: &mut App, ui: &mut egui::Ui) {
    head(ui, "Model cubes (memory plan)");
    ui.label(RichText::new(
        "Weights stay as stored (lossless). Measures which draft, draft depth and layers held in VRAM (next to RAM pins) give \
         the most tokens per second on this machine, rejects any setup whose output differs, and saves it with the model.",
    ).color(DIM).small());
    let name = a.cfg.str("vault");
    let path = cube_core::paths::resolve_vault(&a.p, &a.cfg, &name).ok();
    let Some(v) = path else {
        ui.label(RichText::new("No model selected (Models tab: select a vault and 'Use in chat').").color(DIM));
        return;
    };
    if let Ok(vv) = cube_vault::Vault::open(&v) {
        let what = if vv.meta().moe.is_some() {
            "mixture of experts: tries the output layer on the GPU vs the CPU (more VRAM for the expert tier) and the expert \
             prefetch depth, against no VRAM tiers"
        } else {
            "dense: tries each draft, draft depth 8 / 12 and layers held in VRAM, against no layers held"
        };
        ui.label(RichText::new(format!("{name}: {what}.")).color(DIM).small());
    }
    let tuned = std::fs::read(cube_vault::side_file(&v, "tuned.json")).ok().and_then(|b| serde_json::from_slice::<J>(&b).ok());
    match tuned.as_ref() {
        Some(t) if !t["plan"].is_null() => {
            let gain = t["plan"]["gain_pct"].as_f64().map_or(String::new(), |g| format!(" ({g:+.1}% vs no layers held)"));
            ui.label(RichText::new(format!("{name}: plan from {} - {} tok/s{gain}, {}", t["date"].as_str().unwrap_or(""), t["tok_s"], t["settings"])).color(ASST));
            ui.label(RichText::new(t["plan"]["how"].as_str().unwrap_or("")).color(DIM).small());
        }
        Some(t) => {
            ui.label(RichText::new(format!("{name}: tuned {} ({} tok/s, {}), no memory plan yet", t["date"].as_str().unwrap_or(""), t["tok_s"], t["settings"])).color(DIM));
        }
        None => {
            ui.label(RichText::new(format!("{name}: no plan yet")).color(DIM));
        }
    }
    ui.horizontal(|ui| {
        if ui.add_enabled(!a.t.hub_busy, egui::Button::new(RichText::new("Plan memory").color(ACCENT))).on_hover_text(
            "Runs the Models-tab tuner on this model (each candidate twice; the 14B takes ~30 min). The log is in the Models tab.",
        ).clicked() {
            crate::tabs::hub_tune(a, v.clone());
            a.tab = crate::Tab::Models;
        }
        if tuned.as_ref().map_or(false, |t| !t["plan"].is_null()) && ui.button("Use in chat").on_hover_text("Apply the saved plan to Config and open the chat").clicked() {
            crate::tabs::use_vault(a, &name, &v);
        }
    });
}

pub fn optimizer(a: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ScrollArea::vertical().id_salt("optscroll").show(ui, |ui| {
            head(ui, "Storage optimizer");
            ui.label(RichText::new(
                "Steps cube files down the storage ladder (S1 minified, S4 compact, S5 one bundle per folder) without losing a byte: \
                 every step is gated on the real Hermes reader and an exact inverse, backed up, and reversible.",
            ).color(DIM).small());
            let mut on = a.cfg.bool("optimizer_enabled");
            if ui.checkbox(&mut on, RichText::new("Enabled").strong()).changed() {
                a.cfg.set("optimizer_enabled", json!(on));
                a.save_cfg();
                a.t.opt.opened = false;
                a.status = format!("storage optimizer {}", if on { "enabled" } else { "disabled" });
            }
            if !on {
                ui.label(RichText::new(
                    "Off: nothing runs and nothing is scanned. Cubes already migrated or bundled stay readable - the Hermes reader does not depend on this tab.",
                ).color(DIM));
                return;
            }
            let o = cfg(a);
            let problems = o.problems();
            if !a.t.opt.opened {
                a.t.opt.opened = true;
                refresh(a);
                if o.plan_on_open && problems.is_empty() {
                    start(a, Action::Plan);
                }
            }
            for pr in &problems {
                ui.label(RichText::new(pr).color(BAD));
            }
            settings(a, ui, !problems.is_empty());
            ui.separator();
            status_panel(a, ui);
            ui.separator();
            actions(a, ui, problems.is_empty());
            ui.separator();
            model_cube(a, ui);
            ui.separator();
            ui.horizontal(|ui| {
                head(ui, "Log");
                if a.t.opt.busy {
                    ui.spinner();
                    ui.label(RichText::new(format!("running: {}", a.t.opt.running)).color(TOOL));
                }
                if ui.button("Clear").clicked() {
                    a.t.opt.log.clear();
                }
                if ui.button("Open log file").clicked() {
                    let _ = open::that_detached(a.p.logs().join(opt::LOG_FILE));
                }
            });
            ScrollArea::vertical().id_salt("optlog").max_height(260.0).stick_to_bottom(true).show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(&a.t.opt.log).monospace().small()).wrap());
            });
            ui.separator();
            head(ui, "Vaults");
            ui.label(RichText::new("Model vault steps (codec per drive, container steps, redundant checkpoints) with the 5-gate check come next.").color(DIM).small());
        });
    });
}
