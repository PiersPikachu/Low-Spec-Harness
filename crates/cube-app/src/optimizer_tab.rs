//! Optimizer tab: the storage optimizer for cube files - enable switch, settings, status and actions.
//! Everything it runs is in `cube_core::optimizer`; when the switch is off nothing is spawned or scanned.

use crate::tabs::Confirm;
use crate::{App, Job, ACCENT, ASST, BAD, DIM, TOOL};
use cube_core::optimizer::{self as opt, human_bytes, Action, OptConfig, Status};
use eframe::egui::{self, RichText, ScrollArea};
use serde_json::{json, Value as J};
use std::path::PathBuf;

const MAX_LOG: usize = 200_000;

/// The plain-language description shown under "What it does with your .skill files".
const ABOUT: &[(&str, &str)] = &[
    ("What a .skill file is",
     "A cube file: text (notes, knowledge, conversation context) stored as layers of numbers, each layer with a hash so a \
      reader can prove it got the text back unchanged. Hermes writes them (cube-context-store), cube_text_encoder writes \
      them, other tools (cube-local-agent) write their own variants. Stored that way a file is many times the size of its \
      text (polykv_shared_pool.skill: 2,736 characters in 27,694 bytes)."),
    ("1. Check (plan, audit, tests)",
     "Plan reads every .skill file under the scan folders and tries each smaller form in a temporary folder, without \
      touching your files. Each file gets a label: PLAN (can shrink), AT_FLOOR (already smallest), DUPLICATE (an exact \
      copy of another file), DERIVABLE (can be rebuilt from another file), BUNDLED (already a stub in a bundle), \
      QUARANTINE (cannot be read safely, left alone). Audit re-checks every file already changed against the change log. \
      Tests run the regression suites on temporary copies of the original files."),
    ("2. Minified skill cubes (S1)",
     "Rewrites a Hermes .skill file without whitespace and without duplicate snapshots. Same layers, same hashes; Hermes \
      reads it as before. The plan shows the saving for each file."),
    ("3. Skills bundled folder (S5)",
     "Puts the text of every .skill file in one folder into a single compressed _bundle.cvb in that folder. Each .skill \
      file is replaced by a ~270-byte stub that says where its text is in the bundle and how to rebuild every layer and \
      hash; the Hermes reader follows it. A folder of 44 files: 84 KB -> 57 KB, and the bundle compresses the text across \
      files. A new .skill file added later is folded in by Apply again (rebundle)."),
    ("The rules every step follows",
     "Before a file is replaced, three checks must pass: the text decoded from the new form equals the original's; the \
      real Hermes reader loads the new form with every layer's hash valid; and the original file can be rebuilt from the \
      new form byte for byte. A bundle is all-or-nothing: if one file fails, nothing is written. The original is copied \
      to the backups first, the replacement is atomic, and the change log (translate_manifest.jsonl) records both \
      hashes. Revert restores the exact original bytes."),
    ("What it never does",
     "It never changes text, never deletes a file you did not ask it to remove, never touches files outside the scan \
      folders, and never installs anything into Hermes. Files written by other tools whose stubs this Hermes reader \
      cannot follow are refused (the plan says GATE WILL REFUSE)."),
    ("Where things are",
     "Scripts: tools\\storage_optimizer. Plans, backups and the change log: the state folder in Settings. Log: \
      data\\logs\\optimizer_log.txt. Your own bundles can live in data\\skill_cubes (New folder in harness)."),
];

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
    /// actions still to run after the current one ("Check" = plan, audit, tests)
    pub queue: std::collections::VecDeque<Action>,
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
            match a.t.opt.queue.pop_front() {
                Some(next) => start(a, next),
                None => refresh(a),
            }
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
    if matches!(act, Action::FolderMove(..) | Action::FolderDelete(_) | Action::FolderMerge(..) | Action::BundleApply(_) | Action::BundleRevert(_))
        && !a.t.opt.queue.contains(&Action::Plan)
    {
        a.t.opt.queue.push_back(Action::Plan); // the table then shows the folders as they are now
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
        Action::MigrateApply => "Minify every Hermes .skill file that passes its gates (whitespace and duplicate snapshots dropped)?\n\nEach file is gated on the real Hermes reader and an exact inverse, backed up, then replaced atomically. Revert restores the original bytes.".to_string(),
        Action::MigrateRevert => "Restore every minified .skill file to its original bytes (sha256-checked)?".to_string(),
        Action::BundleApply(d) => format!("Bundle the cubes in\n{}\n\ninto one _bundle.cvb with a small stub at every path (or rebundle new cubes into it)?\n\nAll members must pass their gates or nothing is written. Revert restores the original files.", d.display()),
        Action::BundleRevert(d) => format!("Unbundle\n{}\n\nevery stub back to its original v1 file (sha256-checked); the bundle is moved to the backups?", d.display()),
        Action::FolderMove(x, y) => format!(
            "Move the whole folder\n{}\nto\n{}\n\n(stubs, _bundle.cvb and every other file). At the new place every stub must rebuild its exact original and the Hermes reader must load it, or it is moved back. The change log follows the files.\n\nAnything that looks for these files at the old path (Hermes' cube_knowledge_base, for one) will not find them there any more.",
            x.display(), y.display()
        ),
        Action::FolderDelete(d) => format!(
            "Delete\n{}\n\nThe whole folder is moved into the optimizer's backups (backup\\deleted\\<time>__<name>), so it can be recovered by moving it back. Hermes will no longer find these cubes at their old paths.",
            d.display()
        ),
        Action::FolderMerge(x, y) => format!(
            "Merge the .skill files of\n{}\ninto\n{}\nand bundle them there as one?\n\nChecked first in a temporary folder (no name in both folders, every gate passes), else nothing changes. The first folder's bundle is unbundled and its .skill files move; its other files stay.",
            x.display(), y.display()
        ),
        Action::SkillsFromFolder(d, k) => format!(
            "Write the text of every .skill file in\n{}\nas a harness skill in\n{}\n\n(one <name>.md each, author: storage-optimizer; in chat type /name to insert one). A skill of yours with the same name is never overwritten. The cubes are not changed.",
            d.display(), k.display()
        ),
        Action::SkillsRemove(k) => format!("Remove every harness skill the optimizer wrote in\n{}\n\n(moved to the backups; your own skills stay)?", k.display()),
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
                egui::CollapsingHeader::new(format!("Bundled folders ({})", shown.len())).id_salt("optcolh").default_open(true).show(ui, |ui| {
                    egui::Grid::new("optcol").num_columns(5).spacing([10.0, 2.0]).striped(true).show(ui, |ui| {
                        for x in ["", "state", "files", "size now -> bundled", "folder"] {
                            ui.label(RichText::new(x).color(DIM).small());
                        }
                        ui.end_row();
                        for f in shown {
                            let fp = PathBuf::from(&f.folder);
                            let free = !a.t.opt.busy;
                            ui.horizontal(|ui| {
                                if ui.add_enabled(free, egui::Button::new("use").small()).on_hover_text("The Skills bundled folder buttons below act on this folder").clicked() {
                                    a.t.opt.folder = f.folder.clone();
                                }
                                ui.add_enabled_ui(free, |ui| {
                                    ui.menu_button("manage", |ui| {
                                        if ui.button("move ...").on_hover_text("Pick the folder to move it into (it keeps its name)").clicked() {
                                            ui.close_menu();
                                            if let Some(parent) = rfd::FileDialog::new().set_title("Move the folder into ...").pick_folder() {
                                                let name = fp.file_name().map(|x| x.to_owned()).unwrap_or_default();
                                                ask(a, Action::FolderMove(fp.clone(), parent.join(name)));
                                            }
                                        }
                                        if ui.button("merge into ...").on_hover_text("Pick another folder of .skill files: this folder's cubes join its bundle").clicked() {
                                            ui.close_menu();
                                            if let Some(into) = rfd::FileDialog::new().set_title("Merge into which folder?").pick_folder() {
                                                ask(a, Action::FolderMerge(fp.clone(), into));
                                            }
                                        }
                                        if ui.button("as harness skills ...").on_hover_text("Each cube's text as a harness skill (data\\skills\\<name>.md), /name in chat").clicked() {
                                            ui.close_menu();
                                            ask(a, Action::SkillsFromFolder(fp.clone(), a.p.skills()));
                                        }
                                        if f.state == "BUNDLED"
                                            && ui.button("unbundle ...").on_hover_text("Every stub back to its original file (sha256-checked); _bundle.cvb moved to the backups").clicked()
                                        {
                                            ui.close_menu();
                                            ask(a, Action::BundleRevert(fp.clone()));
                                        }
                                        ui.separator();
                                        if ui.button("remove from this list").on_hover_text("The folder and its files stay as they are; it is just not listed or offered here any more ('show removed' brings it back)").clicked() {
                                            ui.close_menu();
                                            let mut v: Vec<J> = hidden.iter().map(|h| json!(h)).collect();
                                            v.push(json!(f.folder));
                                            a.cfg.set("optimizer_s5_hidden", J::Array(v));
                                            a.save_cfg();
                                            if same(&a.t.opt.folder, &f.folder) {
                                                a.t.opt.folder.clear();
                                            }
                                        }
                                    });
                                });
                            });
                            let col = if f.state == "BUNDLED" && f.action == "up to date" { ASST } else { TOOL };
                            ui.label(RichText::new(&f.state).color(col));
                            ui.label(f.members.to_string());
                            ui.label(format!("{} -> {}", human_bytes(f.now_bytes), human_bytes(f.s5_bytes)));
                            ui.vertical(|ui| {
                                let name = fp.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| f.folder.clone());
                                ui.label(RichText::new(name).strong()).on_hover_text(&f.folder);
                                let next: String = f.action.chars().take(90).collect();
                                ui.label(RichText::new(if f.action.chars().count() > 90 { format!("{next} ...") } else { next }).color(DIM).small())
                                    .on_hover_text(&f.action);
                            });
                            ui.end_row();
                        }
                    });
                });
            }
            if !hidden.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{} folder(s) removed from this list", hidden.len())).color(DIM).small())
                        .on_hover_text(hidden.join("\n"));
                    if ui.small_button("show removed").clicked() {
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
        let check = ui
            .add_enabled(idle, egui::Button::new(RichText::new("Check").color(ACCENT)))
            .on_hover_text(
                "Plan + audit + tests, one after the other (all read-only on your cubes, ~1 min):\n\
                 plan: trial-encode every possible step for every .skill file and folder, write optimizer_plan.json\n\
                 audit: re-verify every file already changed against the change log\n\
                 tests: the regression suites on temporary copies of the original cubes",
            );
        if check.clicked() {
            a.t.opt.queue.clear();
            a.t.opt.queue.push_back(Action::Audit);
            if cfg!(windows) {
                a.t.opt.queue.push_back(Action::Tests);
            }
            start(a, Action::Plan);
        }
        if !a.t.opt.queue.is_empty() {
            ui.label(RichText::new(format!("then: {}", a.t.opt.queue.iter().map(|x| x.label()).collect::<Vec<_>>().join(", "))).color(DIM).small());
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Minified skill cubes").strong()).on_hover_text(
            "Every Hermes .skill file that passes its gates is rewritten without whitespace and without duplicate \
             snapshots (step S1). Hermes reads it unchanged; nothing else about the file changes.",
        );
        if ui.add_enabled(idle, egui::Button::new("Dry run")).on_hover_text("Show what would change and how many bytes it saves (writes nothing)").clicked() {
            start(a, Action::MigrateDry);
        }
        if ui.add_enabled(idle, egui::Button::new("Apply ...")).on_hover_text("Back up, gate and replace every file that passes").clicked() {
            ask(a, Action::MigrateApply);
        }
        if ui.add_enabled(idle, egui::Button::new("Revert ...")).on_hover_text("Every minified file back to its original bytes").clicked() {
            ask(a, Action::MigrateRevert);
        }
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Skills bundled folder").strong()).on_hover_text(
            "All .skill files of one folder go into one compressed _bundle.cvb in that folder; each file becomes a small \
             stub (~270 B) that the Hermes reader follows into the bundle (step S5).",
        );
        if ui.add_enabled(!a.t.opt.busy, egui::Button::new("Browse ...")).on_hover_text("Pick the folder in the file explorer").clicked() {
            let mut d = rfd::FileDialog::new().set_title("Folder of .skill files to bundle");
            if !a.t.opt.folder.trim().is_empty() {
                d = d.set_directory(a.t.opt.folder.trim());
            }
            if let Some(f) = d.pick_folder() {
                a.t.opt.folder = f.display().to_string();
            }
        }
        if ui.add_enabled(!a.t.opt.busy, egui::Button::new("New folder in harness ...")).on_hover_text(
            "Create data\\skill_cubes\\<name> inside the harness for your own bundled .skill files and select it",
        ).clicked() {
            let base = a.p.data.join("skill_cubes");
            let name = stamp();
            let d = base.join(format!("bundle_{name}"));
            match std::fs::create_dir_all(&d) {
                Ok(()) => {
                    a.t.opt.folder = d.display().to_string();
                    a.status = format!("created {}: add .skill files, then Dry run / Apply", d.display());
                }
                Err(e) => a.status = format!("could not create {}: {e}", d.display()),
            }
        }
    });
    ui.add(egui::TextEdit::singleline(&mut a.t.opt.folder).hint_text("type a folder, click Browse, or 'use' a row in the table").desired_width(f32::INFINITY));
    let folder = PathBuf::from(a.t.opt.folder.trim());
    let o = cfg(a);
    let target = if a.t.opt.folder.trim().is_empty() { Err("no folder".to_string()) } else { opt::bundle_target_ok(&o, &folder) };
    ui.horizontal_wrapped(|ui| {
        let ok = idle && target.is_ok();
        if ui.add_enabled(ok, egui::Button::new("Dry run")).on_hover_text("Build the bundle in memory and run every gate (writes nothing)")
            .on_disabled_hover_text("choose a folder first").clicked()
        {
            start(a, Action::BundleDry(folder.clone()));
        }
        let why = if !reads_s5 { "the installed Hermes reader cannot read bundle stubs" } else { "bundle (or rebundle new files) after every gate passes" };
        if ui.add_enabled(ok && reads_s5, egui::Button::new("Apply ...")).on_hover_text(why).on_disabled_hover_text(why).clicked() {
            ask(a, Action::BundleApply(folder.clone()));
        }
        if ui.add_enabled(ok, egui::Button::new("Revert ...")).on_hover_text("Every stub back to its original file; the bundle moves to the backups").clicked() {
            ask(a, Action::BundleRevert(folder.clone()));
        }
        if ui.add_enabled(target.is_ok() && !a.t.opt.busy, egui::Button::new("Add .skill files ...")).on_hover_text(
            "Copy .skill files into this folder (the originals stay where they are; a name already there is skipped)",
        ).clicked() {
            if let Some(fs) = rfd::FileDialog::new().set_title("Copy .skill files into the bundle folder").add_filter("cube", &["skill"]).pick_files() {
                let (mut n, mut skip) = (0, 0);
                for f in fs {
                    let dst = folder.join(f.file_name().unwrap_or_default());
                    if dst.exists() {
                        skip += 1;
                    } else if std::fs::copy(&f, &dst).is_ok() {
                        n += 1;
                    }
                }
                a.status = format!("copied {n} .skill file(s) into {}{}", folder.display(), if skip > 0 { format!(", {skip} skipped (name exists)") } else { String::new() });
            }
        }
        if ui.add_enabled(folder.is_dir(), egui::Button::new("Open folder")).clicked() {
            let _ = open::that_detached(&folder);
        }
        if ui.add_enabled(ok, egui::Button::new("As harness skills ...")).on_hover_text("Each cube's text as a harness skill (data\\skills\\<name>.md), /name in chat").clicked() {
            ask(a, Action::SkillsFromFolder(folder.clone(), a.p.skills()));
        }
        if let Err(e) = &target {
            if !a.t.opt.folder.trim().is_empty() {
                ui.label(RichText::new(e).color(BAD).small());
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Move, merge, unbundle, use as harness skills, remove from the list: the 'manage' menu on each row of Bundled folders above.").color(DIM).small());
        if ui.add_enabled(idle, egui::Button::new("Remove cube skills ...").small()).on_hover_text("Remove every harness skill the optimizer wrote (your own stay)").clicked() {
            ask(a, Action::SkillsRemove(a.p.skills()));
        }
    });
}

pub fn stamp() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // UTC yyyymmdd_hhmmss without a date crate
    let (days, rem) = (s / 86400, s % 86400);
    let (h, mi, se) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let z = days as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{se:02}")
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
                "Makes your .skill cube files (Hermes context stores, cube_text_encoder cubes, other cube writers) smaller on disk \
                 without changing a single character of what they hold.",
            ).color(DIM));
            egui::CollapsingHeader::new("What it does with your .skill files").id_salt("optabout").default_open(false).show(ui, |ui| {
                for (t, d) in ABOUT {
                    ui.label(RichText::new(*t).strong());
                    ui.label(RichText::new(*d).color(DIM).small());
                    ui.add_space(3.0);
                }
            });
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
