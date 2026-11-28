//! Models tab, bottom-left corner: a red button under a hinged safety cover. Click the cover to lift it (it
//! closes again by itself after 15 s); then the button asks "are you sure" and runs the Phase 6c vault move
//! (tools/storage_optimizer/vault_move.bat) elevated: Windows shows its UAC prompt, the move runs as
//! administrator in its own window, and its log is tailed into the Models log. Nothing is ever deleted.
use crate::tabs::Confirm;
use crate::{App, Job, Tab, ASST, BAD, TOOL};
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Rect, RichText, Sense, Stroke};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The vault the button moves unless `vault_move_src` is set in harness_config.json.
pub const DEFAULT_SRC: &str = r"D:\models\vaults_parked\vault_hermes14b_huff";
const RECOVER_AFTER: Duration = Duration::from_secs(15);
const LOG: &str = "vault_move_log.txt";
const RESULT: &str = "vault_move_result.json";

#[derive(Default)]
pub struct VmState {
    /// cover lifted
    pub open: bool,
    pub opened: Option<Instant>,
    /// an elevated move is running
    pub running: Arc<AtomicBool>,
    /// (source path, GB) measured the first time the pop-up is shown
    pub src_gb: Option<(String, f64)>,
}

impl VmState {
    pub fn busy(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

fn src_of(a: &App) -> String {
    let s = a.cfg.str("vault_move_src");
    if s.trim().is_empty() { DEFAULT_SRC.into() } else { s }
}

fn dir_bytes(p: &Path) -> u64 {
    std::fs::read_dir(p).map(|r| r.flatten().map(|e| {
        let q = e.path();
        if q.is_dir() { dir_bytes(&q) } else { e.metadata().map(|m| m.len()).unwrap_or(0) }
    }).sum()).unwrap_or(0)
}

fn size_gb(a: &mut App) -> f64 {
    let src = src_of(a);
    match &a.t.vm.src_gb {
        Some((s, gb)) if *s == src => *gb,
        _ => {
            let gb = dir_bytes(Path::new(&src)) as f64 / 1e9;
            a.t.vm.src_gb = Some((src, gb));
            gb
        }
    }
}

/// Diagonal black/amber hazard stripes inside `r`.
fn stripes(p: &egui::Painter, r: Rect, rounding: f32) {
    p.rect_filled(r, rounding, Color32::from_rgb(232, 182, 36));
    let c = p.with_clip_rect(r.intersect(p.clip_rect()));
    let mut x = r.left() - r.height();
    while x < r.right() {
        c.line_segment([pos2(x, r.bottom()), pos2(x + r.height(), r.top())], Stroke::new(4.0_f32, Color32::from_rgb(25, 25, 25)));
        x += 12.0;
    }
}

/// The hover pop-up on the cover and the button: what admin rights mean here, and the warning.
fn warning(ui: &mut egui::Ui, src: &str, gb: f64, dst: &Path, busy: bool) {
    ui.set_max_width(430.0);
    ui.label(RichText::new("⚠ Runs with Windows administrator rights").color(BAD).strong());
    ui.label(
        "The uncovered button asks Windows to run tools\\storage_optimizer\\vault_move.bat as administrator. \
         Windows shows its UAC prompt; if you allow it, the move runs in its own window with full administrator \
         rights, which can change any file on this PC, not only the harness folder.",
    );
    ui.add_space(4.0);
    ui.label(RichText::new("What it does").strong());
    ui.label(format!(
        "1. benchmarks {src} ({gb:.1} GB) on its current drive (a 14B on the USB drive needs minutes per token)\n\
         2. copies every file to the C: staging folder, sha256 on both ends\n\
         3. cube check --decode on the copy\n\
         4. benchmarks the copy: the greedy tokens must be identical\n\
         5. only if it is at least 5% faster: moves the copy into {}\n\
         Nothing is deleted: the original stays where it is. Files it writes are owned by the Administrators group.",
        dst.display()
    ));
    ui.add_space(4.0);
    ui.label(RichText::new("Are you sure?").color(TOOL).strong());
    ui.label("It takes about 10-15 minutes and needs about 20 GB free on C:. Do not unplug the USB drive or sleep the PC \
              while it runs. Close a loaded chat model first if RAM is tight.");
    if busy {
        ui.label(RichText::new("A move is running now - see the log on the right.").color(ASST));
    }
}

pub fn corner(a: &mut App, ctx: &egui::Context) {
    let area = ctx.available_rect();
    let size = vec2(156.0, 66.0);
    let pos = pos2(area.left() + 10.0, area.bottom() - size.y - 10.0);
    if a.t.vm.open {
        if a.t.vm.opened.map_or(true, |t| t.elapsed() > RECOVER_AFTER) {
            a.t.vm.open = false;                                  // the cover closes again by itself
        } else {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }
    let busy = a.t.vm.busy();
    let src = src_of(a);
    let dst = a.p.vaults();
    let gb = size_gb(a);                                          // measured once, then cached
    let mut lift = false;
    let mut close = false;
    let mut press = false;
    egui::Area::new(egui::Id::new("vault_move_corner")).order(egui::Order::Foreground).fixed_pos(pos).show(ctx, |ui| {
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let lid_h = 14.0;
        let btn = Rect::from_min_max(pos2(rect.left(), rect.top() + lid_h), rect.right_bottom());
        let open = a.t.vm.open;
        let br = ui.interact(btn, ui.id().with("vm_btn"), if open && !busy { Sense::click() } else { Sense::hover() });
        let p = ui.painter();
        let red = if busy {
            Color32::from_rgb(110, 30, 30)
        } else if open && br.hovered() {
            Color32::from_rgb(240, 45, 45)
        } else {
            Color32::from_rgb(190, 25, 25)
        };
        p.rect_filled(btn, 8.0, red);
        p.rect_stroke(btn, 8.0, Stroke::new(1.5_f32, Color32::from_rgb(90, 0, 0)), egui::StrokeKind::Inside);
        p.text(btn.center(), Align2::CENTER_CENTER, if busy { "MOVING ..." } else { "MOVE 14B -> C:" }, FontId::proportional(14.0), Color32::WHITE);
        if open {
            let lid = Rect::from_min_max(rect.left_top(), pos2(rect.right(), rect.top() + lid_h - 2.0));
            stripes(p, lid, 3.0);
            let left = RECOVER_AFTER.saturating_sub(a.t.vm.opened.map_or(Duration::ZERO, |t| t.elapsed())).as_secs();
            let lr = ui.interact(lid, ui.id().with("vm_lid"), Sense::click()).on_hover_text(format!("Close the cover (closes by itself in {left} s)"));
            close = lr.clicked();
            press = br.clicked();
            br.on_hover_ui(|ui| warning(ui, &src, gb, &dst, busy));
        } else {
            let cov = btn.expand(3.0);
            let cr = ui.interact(cov, ui.id().with("vm_cover"), if busy { Sense::hover() } else { Sense::click() });
            stripes(p, cov, 9.0);
            let label = Rect::from_center_size(cov.center(), vec2(96.0, 20.0));
            p.rect_filled(label, 4.0, Color32::from_rgb(232, 182, 36));
            p.text(cov.center(), Align2::CENTER_CENTER, if busy { "MOVE RUNNING" } else { "LIFT COVER" }, FontId::proportional(13.0), Color32::BLACK);
            lift = cr.clicked();
            cr.on_hover_ui(|ui| warning(ui, &src, gb, &dst, busy)); // only the cover is visible while closed
        }
    });
    if lift {
        a.t.vm.open = true;
        a.t.vm.opened = Some(Instant::now());
    }
    if close {
        a.t.vm.open = false;
    }
    if press {
        a.t.vm.open = false;
        let msg = format!(
            "Run the vault move as ADMINISTRATOR?\n\n\
             Windows will show a UAC prompt. If you allow it, vault_move.bat runs with full administrator rights \
             (it can change any file on this PC).\n\n\
             Source: {src} ({gb:.1} GB) - read only, never deleted.\n\
             Target: {} (staged on C: first; kept only if the copy is sha256-identical, decodes, gives the same \
             greedy tokens and is at least 5% faster).\n\n\
             About 10-15 minutes. Do not unplug the USB drive or sleep the PC.\n\nAre you sure?",
            dst.display()
        );
        a.ask("Administrator rights: are you sure?", &msg, Confirm::VaultMove);
    }
}

/// The "are you sure" dialog was confirmed: launch the bat elevated and tail its log into the Models log.
pub fn confirmed(a: &mut App) {
    let bat = a.p.root.join("tools").join("storage_optimizer").join("vault_move.bat");
    let log = a.p.logs().join(LOG);
    let result = a.p.logs().join(RESULT);
    let tx = a.jtx.clone();
    if a.t.vm.busy() {
        return;
    }
    if !cfg!(windows) {
        let _ = tx.send(Job::Log(Tab::Models, "vault move: the elevated launch is Windows only".into()));
        return;
    }
    if !bat.exists() {
        let _ = tx.send(Job::Log(Tab::Models, format!("vault move: {} not found", bat.display())));
        return;
    }
    let src = src_of(a);
    let py = a.cfg.str("optimizer_python");
    let _ = std::fs::create_dir_all(a.p.logs());
    let _ = std::fs::write(&log, "");                            // tail from the start of this run only
    let _ = std::fs::remove_file(&result);
    let running = a.t.vm.running.clone();
    running.store(true, Ordering::SeqCst);
    let _ = tx.send(Job::Log(Tab::Models, "vault move: asking Windows for administrator rights (UAC prompt) ...".into()));
    std::thread::spawn(move || {
        let out = launch(&bat, &src, &py, &log, &tx);
        let _ = tx.send(Job::Log(Tab::Models, out));
        running.store(false, Ordering::SeqCst);
    });
}

/// The PowerShell that starts the bat elevated. Not `Start-Process <bat> -Verb RunAs`: Windows runs that as
/// `cmd.exe /C "%1" %*` (HKCR\batfile\shell\runas), and with several quoted arguments cmd strips the first and last
/// quote, so the bat never starts ("The filename, directory name, or volume label syntax is incorrect" - seen
/// 2026-11-28). Instead cmd.exe itself is elevated with `/d /c ""bat" "a" "b" nopause"`: cmd strips exactly the outer
/// pair. `elevate` false drops -Verb RunAs (for testing the same line without a UAC prompt).
pub fn elevated_ps(bat: &str, src: &str, py: &str, elevate: bool) -> String {
    let q = |s: &str| s.replace('\'', "''");
    let line = format!("/d /c \"\"{bat}\" \"{src}\" \"{py}\" nopause\"");
    format!(
        "try {{ $p = Start-Process -FilePath 'cmd.exe' -ArgumentList '{}'{} -Wait -PassThru -ErrorAction Stop; exit $p.ExitCode }} \
         catch {{ [Console]::Error.WriteLine($_.Exception.Message); exit 1223 }}",
        q(&line),
        if elevate { " -Verb RunAs" } else { " -WindowStyle Hidden" }
    )
}

/// Run [`elevated_ps`]; tail the log while it runs; return the final line.
fn launch(bat: &Path, src: &str, py: &str, log: &PathBuf, tx: &std::sync::mpsc::Sender<Job>) -> String {
    use std::process::{Command, Stdio};
    let ps = elevated_ps(&bat.display().to_string(), src, py, true);
    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &ps]).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW for powershell itself; the elevated cmd shows its own window
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return format!("vault move: cannot start powershell: {e}"),
    };
    let mut seen = 0usize;
    let tail = |seen: &mut usize| {
        if let Ok(s) = std::fs::read_to_string(log) {
            if s.len() < *seen {
                *seen = 0; // the bat truncated it
            }
            for l in s[*seen..].lines() {
                if !l.trim().is_empty() {
                    let _ = tx.send(Job::Log(Tab::Models, format!("  {l}")));
                }
            }
            *seen = s.len();
        }
    };
    let status = loop {
        tail(&mut seen);
        match child.try_wait() {
            Ok(Some(st)) => break st.code(),
            Ok(None) => std::thread::sleep(Duration::from_millis(1000)),
            Err(e) => return format!("vault move: {e}"),
        }
    };
    tail(&mut seen);
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        use std::io::Read;
        let _ = e.read_to_string(&mut err);
    }
    let verdict = std::fs::read_to_string(log.with_file_name(RESULT)).ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|v| format!("{} - {}", v["verdict"].as_str().unwrap_or("?"), v["why"].as_str().unwrap_or("")));
    match (status, verdict) {
        (Some(1223), _) => format!("vault move: not started - {}", if err.trim().is_empty() { "the UAC prompt was declined" } else { err.trim() }),
        (_, Some(v)) => format!("vault move finished: {v}"),
        (c, None) if std::fs::metadata(log).map_or(true, |m| m.len() == 0) => format!(
            "vault move: the elevated window closed (exit {}) before vault_move.bat wrote anything - the bat did not start",
            c.map_or("?".into(), |c| c.to_string())),
        (c, None) => format!("vault move: ended (exit {}) without a result - see {}", c.map_or("?".into(), |c| c.to_string()), log.display()),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_source_is_the_parked_14b() {
        assert!(super::DEFAULT_SRC.ends_with("vault_hermes14b_huff"));
    }

    #[test]
    fn elevated_line_wraps_the_whole_cmd_line_in_one_outer_pair() {
        let ps = super::elevated_ps(r"C:\h\v.bat", r"D:\m\it's", r"C:\py.exe", true);
        assert!(ps.contains(r#"-FilePath 'cmd.exe' -ArgumentList '/d /c ""C:\h\v.bat" "D:\m\it''s" "C:\py.exe" nopause"' -Verb RunAs"#), "{ps}");
        assert!(!super::elevated_ps("a", "b", "c", false).contains("RunAs"));
    }
}
