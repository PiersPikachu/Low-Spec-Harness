//! The user's own SearXNG (the WSL distro `searxng`) for the web plugin: its state, and the Config tab's two buttons,
//! which run the scripts in `scripts/searxng/` exactly as a double-click would (minus the final `pause`).
//! Settings survive an uninstall: `searxng_uninstall.bat` copies them to `data/searxng/saved` and `searxng_setup.bat`
//! installs them again.

use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use std::io::BufRead;
use std::path::PathBuf;
use std::time::Duration;

pub const DISTRO: &str = "searxng";
pub const ADDR: &str = "127.0.0.1:8888";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    /// wsl.exe found
    pub wsl: bool,
    /// the distro is registered
    pub installed: bool,
    /// something answers on 127.0.0.1:8888
    pub running: bool,
    /// settings kept in data/searxng/saved (used by the next install)
    pub saved: bool,
}

impl Status {
    pub fn line(&self) -> String {
        if !self.wsl {
            return "WSL is not available on this PC".into();
        }
        let s = match (self.installed, self.running) {
            (true, true) => format!("installed, running on http://{ADDR}"),
            (true, false) => "installed, stopped (the web plugin starts it when it searches)".into(),
            (false, true) => format!("not installed, but something answers on {ADDR}"),
            (false, false) => "not installed".into(),
        };
        format!("{s}{}", if self.saved { "; saved settings kept for the next install" } else { "" })
    }
}

pub fn saved_dir(p: &Paths) -> PathBuf {
    p.data.join("searxng").join("saved")
}

pub fn script(p: &Paths, name: &str) -> PathBuf {
    p.root.join("scripts").join("searxng").join(name)
}

/// `wsl -l -q` prints UTF-16LE (UTF-8 with WSL_UTF8=1): distro names, one per line.
pub fn parse_distros(b: &[u8]) -> Vec<String> {
    let odd_zeros = b.iter().skip(1).step_by(2).filter(|&&x| x == 0).count();
    let text = if b.starts_with(&[0xff, 0xfe]) || (b.len() >= 2 && odd_zeros * 2 >= b.len() / 2) {
        let u: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&u)
    } else {
        String::from_utf8_lossy(b).into_owned()
    };
    text.trim_start_matches('\u{feff}').lines().map(|l| l.trim().trim_matches('\0').to_string()).filter(|l| !l.is_empty()).collect()
}

fn listening() -> bool {
    std::net::TcpStream::connect_timeout(&ADDR.parse().unwrap(), Duration::from_millis(300)).is_ok()
}

/// State without starting anything (`wsl -l -q` does not boot a distro).
pub fn status(p: &Paths) -> Status {
    let saved = saved_dir(p).join("settings.yml").exists();
    let running = listening();
    let mut c = std::process::Command::new("wsl.exe");
    c.args(["-l", "-q"]).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    match c.output() {
        Ok(o) => Status { wsl: true, installed: parse_distros(&o.stdout).iter().any(|d| d.eq_ignore_ascii_case(DISTRO)), running, saved },
        Err(_) => Status { wsl: false, installed: false, running, saved },
    }
}

/// Run one of the bat files with no console and no final pause; every output line goes to `log`. Returns the output.
pub fn run_bat(p: &Paths, name: &str, log: &mut dyn FnMut(String)) -> Result<String> {
    let f = script(p, name);
    if !f.exists() {
        bail!("{} is missing", f.display());
    }
    if !cfg!(windows) {
        bail!("{name}: SearXNG is set up through WSL, on Windows only");
    }
    let mut c = std::process::Command::new("cmd.exe");
    c.arg("/D").arg("/C").arg(&f).current_dir(&p.root).env("CUBE_NOPAUSE", "1");
    c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    log(format!("> {}", f.strip_prefix(&p.root).unwrap_or(&f).display()));
    let mut ch = c.spawn().with_context(|| format!("cannot run {}", f.display()))?;
    let err = ch.stderr.take().map(|e| std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut std::io::BufReader::new(e), &mut s);
        s
    }));
    let mut all = String::new();
    if let Some(out) = ch.stdout.take() {
        let mut r = std::io::BufReader::new(out);
        let mut line = Vec::new();
        while r.read_until(b'\n', &mut line).map_or(false, |n| n > 0) {
            // cmd writes the console code page; the logs are ASCII apart from file names
            let s = String::from_utf8_lossy(&line).trim_end().to_string();
            line.clear();
            all.push_str(&s);
            all.push('\n');
            log(s);
        }
    }
    let st = ch.wait()?;
    if let Some(e) = err.and_then(|h| h.join().ok()).filter(|e| !e.trim().is_empty()) {
        for l in e.lines() {
            log(l.to_string());
        }
        all.push_str(&e);
    }
    if !st.success() {
        log(format!("{name} exited with {st}"));
    }
    Ok(all)
}

/// Button 1: searxng_setup.bat (installs or updates; restores saved settings), then searxng_start.bat.
pub fn install_and_start(p: &Paths, log: &mut dyn FnMut(String)) -> Result<()> {
    let out = run_bat(p, "searxng_setup.bat", log)?;
    if !out.contains("SEARXNG READY") {
        bail!("setup did not finish - see the log above (and data\\logs\\searxng_setup_log.txt)");
    }
    run_bat(p, "searxng_start.bat", log)?;
    if !listening() {
        bail!("SearXNG did not start on {ADDR}");
    }
    Ok(())
}

/// Button 2: searxng_stop.bat, then searxng_uninstall.bat (settings saved first).
pub fn stop_and_uninstall(p: &Paths, log: &mut dyn FnMut(String)) -> Result<()> {
    run_bat(p, "searxng_stop.bat", log)?;
    let out = run_bat(p, "searxng_uninstall.bat", log)?;
    if !out.contains("SEARXNG REMOVED") {
        bail!("uninstall did not finish - see the log above (and data\\logs\\searxng_uninstall_log.txt)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distro_list_utf16_and_utf8() {
        let mut b = vec![0xff, 0xfe];
        for c in "Ubuntu\r\nsearxng\r\ncube-sandbox\r\n".encode_utf16() {
            b.extend_from_slice(&c.to_le_bytes());
        }
        assert_eq!(parse_distros(&b), ["Ubuntu", "searxng", "cube-sandbox"]);
        let b: Vec<u8> = "Ubuntu\r\nsearxng\r\n".encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
        assert_eq!(parse_distros(&b), ["Ubuntu", "searxng"]);
        assert_eq!(parse_distros(b"searxng\n"), ["searxng"]);
        assert!(parse_distros(b"").is_empty());
    }
}
