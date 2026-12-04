//! Skill compressor tab: drop .skill files or folders of them; each is copied into a harness folder
//! (data/skill_cubes/<name>), the copy compressed on its own (the smallest step every optimizer gate passes for),
//! then the folder can be bundled. The originals are only read. Runs tools/storage_optimizer/compress_into.py.

use crate::{App, Job, Tab, ACCENT, ASST, BAD, DIM, TOOL};
use cube_core::optimizer::{self as opt, human_bytes, Action, OptConfig};
use eframe::egui::{self, RichText, ScrollArea};
use std::path::PathBuf;

pub struct CompState {
    pub inputs: Vec<PathBuf>,
    pub dest: String,
    pub bundle: bool,
    pub busy: bool,
    pub log: String,
    /// per-file results of the last run: (file, step, before, after, note)
    pub rows: Vec<(String, String, u64, u64, String)>,
    pub last: String,
}

impl Default for CompState {
    fn default() -> Self {
        CompState { inputs: Vec::new(), dest: String::new(), bundle: true, busy: false, log: String::new(), rows: Vec::new(), last: String::new() }
    }
}

/// A log line from the running script (FILE lines become table rows).
pub fn on_log(a: &mut App, s: &str) {
    let t = &mut a.t.comp;
    if let Some(rest) = s.strip_prefix("FILE\t") {
        let f: Vec<&str> = rest.splitn(5, '\t').collect();
        if f.len() >= 4 {
            t.rows.push((f[0].into(), f[1].into(), f[2].parse().unwrap_or(0), f[3].parse().unwrap_or(0), f.get(4).unwrap_or(&"").to_string()));
            return;
        }
    }
    t.log.push_str(s);
    t.log.push('\n');
    if t.log.len() > 100_000 {
        let cut = t.log.len() - 100_000;
        let cut = (cut..t.log.len()).find(|&i| t.log.is_char_boundary(i)).unwrap_or(t.log.len());
        t.log.drain(..cut);
    }
}

pub fn on_done(a: &mut App) {
    a.t.comp.busy = false;
}

fn base(a: &App) -> PathBuf {
    a.p.data.join("skill_cubes")
}

fn add(a: &mut App, p: PathBuf) {
    if !a.t.comp.inputs.contains(&p) {
        a.t.comp.inputs.push(p);
    }
}

fn run(a: &mut App, apply: bool) {
    let mut o = OptConfig::from(&a.p, &a.cfg);
    o.enabled = true; // this tab runs the optimizer's own scripts whether or not the Optimizer tab is switched on
    let list = std::env::temp_dir().join("cube_skill_compressor_list.txt");
    let body: String = a.t.comp.inputs.iter().map(|p| format!("{}\n", p.display())).collect();
    if let Err(e) = std::fs::write(&list, body) {
        a.status = format!("could not write {}: {e}", list.display());
        return;
    }
    let act = Action::Compress { list, dest: PathBuf::from(a.t.comp.dest.trim()), bundle: a.t.comp.bundle, apply };
    a.t.comp.busy = true;
    a.t.comp.rows.clear();
    a.t.comp.log.clear();
    a.t.comp.last = act.label();
    let (p, tx) = (a.p.clone(), a.jtx.clone());
    std::thread::spawn(move || {
        let t2 = tx.clone();
        let mut log = |s: String| {
            let _ = t2.send(Job::Log(Tab::Compressor, s));
        };
        match opt::run(&p, &o, &act, &mut log) {
            Ok((oc, _)) => log(format!("= {}: {}", act.label(), oc.text())),
            Err(e) => log(format!("! {e:#}")),
        }
        let _ = tx.send(Job::Done(Tab::Compressor));
    });
}

pub fn compressor(a: &mut App, ctx: &egui::Context) {
    // files dropped on the window while this tab is open
    let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
    for p in dropped {
        add(a, p);
    }
    let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
    if a.t.comp.dest.trim().is_empty() {
        a.t.comp.dest = base(a).join("compressed").display().to_string();
    }
    egui::CentralPanel::default().show(ctx, |ui| {
        ScrollArea::vertical().id_salt("compscroll").show(ui, |ui| {
            ui.heading("Skill compressor");
            ui.label(RichText::new(
                "Drop uncompressed .skill files, or folders full of them. Each one is copied into a folder inside the harness \
                 and the copy is compressed on its own, to the smallest form that passes every check of the storage \
                 optimizer (the text decodes unchanged, the Hermes reader loads it, the original can be rebuilt byte for byte). \
                 Then the whole folder can be bundled into one _bundle.cvb. Your original files are only read, never changed.",
            ).color(DIM));
            ui.add_space(6.0);
            // drop zone
            let stroke = if hovering { egui::Stroke::new(2.0_f32, ACCENT) } else { egui::Stroke::new(1.0_f32, DIM) };
            egui::Frame::group(ui.style()).stroke(stroke).inner_margin(egui::Margin::same(14)).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(if hovering { "Release to add" } else { "Drop .skill files or folders here" }).size(16.0).color(if hovering { ACCENT } else { TOOL }));
                    ui.horizontal(|ui| {
                        if ui.button("Add files ...").clicked() {
                            if let Some(fs) = rfd::FileDialog::new().set_title(".skill files to compress").add_filter("cube", &["skill"]).pick_files() {
                                for f in fs {
                                    add(a, f);
                                }
                            }
                        }
                        if ui.button("Add folder ...").clicked() {
                            if let Some(d) = rfd::FileDialog::new().set_title("Folder of .skill files (sub-folders included)").pick_folder() {
                                add(a, d);
                            }
                        }
                        if ui.add_enabled(!a.t.comp.inputs.is_empty(), egui::Button::new("Clear list")).clicked() {
                            a.t.comp.inputs.clear();
                        }
                    });
                });
            });
            let mut drop_i = None;
            for (i, p) in a.t.comp.inputs.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui.small_button("x").on_hover_text("take off the list").clicked() {
                        drop_i = Some(i);
                    }
                    let kind = if p.is_dir() { "folder" } else if p.extension().map_or(false, |e| e == "skill") { "file" } else { "not a .skill file" };
                    ui.label(RichText::new(kind).color(if kind == "not a .skill file" { BAD } else { DIM }).small());
                    ui.label(p.display().to_string());
                });
            }
            if let Some(i) = drop_i {
                a.t.comp.inputs.remove(i);
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Save into").strong());
                let mut existing: Vec<String> = std::fs::read_dir(base(a))
                    .map(|r| r.flatten().filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
                    .unwrap_or_default();
                existing.sort();
                let cur = PathBuf::from(a.t.comp.dest.trim()).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
                egui::ComboBox::from_id_salt("compdest").selected_text(if cur.is_empty() { "choose".to_string() } else { cur }).show_ui(ui, |ui| {
                    for n in &existing {
                        if ui.selectable_label(false, n).clicked() {
                            a.t.comp.dest = base(a).join(n).display().to_string();
                        }
                    }
                });
                if ui.button("New folder ...").on_hover_text("data\\skill_cubes\\bundle_<time>").clicked() {
                    let d = base(a).join(format!("bundle_{}", crate::optimizer_tab::stamp()));
                    match std::fs::create_dir_all(&d) {
                        Ok(()) => a.t.comp.dest = d.display().to_string(),
                        Err(e) => a.status = format!("could not create {}: {e}", d.display()),
                    }
                }
                if ui.button("Browse ...").clicked() {
                    if let Some(d) = rfd::FileDialog::new().set_title("Folder to save the compressed .skill files in").set_directory(base(a)).pick_folder() {
                        a.t.comp.dest = d.display().to_string();
                    }
                }
                let d = PathBuf::from(a.t.comp.dest.trim());
                if ui.add_enabled(d.is_dir(), egui::Button::new("Open")).clicked() {
                    let _ = open::that_detached(&d);
                }
            });
            ui.add(egui::TextEdit::singleline(&mut a.t.comp.dest).desired_width(f32::INFINITY));
            ui.checkbox(&mut a.t.comp.bundle, "Then bundle the folder (one compressed _bundle.cvb, a ~270-byte stub per file)");
            let ready = !a.t.comp.busy && !a.t.comp.inputs.is_empty() && !a.t.comp.dest.trim().is_empty();
            ui.horizontal(|ui| {
                if ui.add_enabled(ready, egui::Button::new("Dry run")).on_hover_text("Measure every file in a temp folder; nothing is written").clicked() {
                    run(a, false);
                }
                if ui.add_enabled(ready, egui::Button::new(RichText::new("Compress").color(ACCENT))).on_hover_text("Copy, compress and (if ticked) bundle").clicked() {
                    run(a, true);
                }
                if a.t.comp.busy {
                    ui.spinner();
                    ui.label(RichText::new(&a.t.comp.last).color(TOOL));
                }
            });
            if !a.t.comp.rows.is_empty() {
                ui.separator();
                let (b, f): (u64, u64) = a.t.comp.rows.iter().fold((0, 0), |s, r| (s.0 + r.2, s.1 + r.3));
                ui.label(RichText::new(format!("{} file(s): {} -> {} each compressed{}", a.t.comp.rows.len(), human_bytes(b), human_bytes(f),
                    if f > 0 && b > f { format!(" ({:.1}x smaller)", b as f64 / f as f64) } else { String::new() })).strong());
                egui::Grid::new("comprows").num_columns(5).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for x in ["file", "result", "before", "after", "note"] {
                        ui.label(RichText::new(x).color(DIM).small());
                    }
                    ui.end_row();
                    for (n, st, b, af, note) in &a.t.comp.rows {
                        ui.label(n);
                        let col = match st.as_str() {
                            "text_compact_v3" | "ccs_v1_min" => ASST,
                            "ALREADY" => DIM,
                            _ => TOOL,
                        };
                        ui.label(RichText::new(match st.as_str() {
                            "text_compact_v3" => "compact (S4)",
                            "ccs_v1_min" => "minified (S1)",
                            "COPIED" => "copied as is",
                            "ALREADY" => "already there",
                            "SKIP" => "skipped",
                            x => x,
                        }).color(col));
                        ui.label(human_bytes(*b));
                        ui.label(human_bytes(*af));
                        ui.label(RichText::new(note).color(DIM).small());
                        ui.end_row();
                    }
                });
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Log").strong());
                if ui.small_button("Clear").clicked() {
                    a.t.comp.log.clear();
                }
            });
            ScrollArea::vertical().id_salt("complog").max_height(220.0).stick_to_bottom(true).show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(&a.t.comp.log).monospace().small()).wrap());
            });
        });
    });
}
