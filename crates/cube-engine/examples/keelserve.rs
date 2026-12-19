//! keelserve: the `cube` CLI's `serve` and `vault-file` commands without the GPU/app crates, for testing
//! tools/keel/recall_engine.py on small vaults. Options after the vault are ignored except --ctx and --batch.
use cube_engine::{open_cpu, serve::Server, Options};
use cube_vault::Vault;
use std::io::BufRead;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "vault-file" => {
            let v = Vault::open(&a[2])?;
            let b = v.file(&a[3]).ok_or_else(|| anyhow::anyhow!("no {} in the vault", a[3]))?;
            std::fs::write(&a[4], b)?;
        }
        "serve" => {
            let v = Vault::open(&a[2])?;
            let mut o = Options::default();
            let num = |k: &str, d: usize| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(d);
            o.ctx = num("--ctx", 4096);
            o.batch = num("--batch", 64);
            let e = open_cpu(v, o)?;
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for l in std::io::stdin().lock().lines() {
                    if tx.send(l.unwrap()).is_err() {
                        break;
                    }
                }
            });
            let mut s = Server { e, ring_margin: None, log: None, dump: None, ignore_eos: false };
            s.run(rx, &mut std::io::stdout())?;
        }
        x => anyhow::bail!("unknown command {x}"),
    }
    Ok(())
}
