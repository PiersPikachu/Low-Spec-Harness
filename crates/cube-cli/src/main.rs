//! `cube`: command-line tool for the Rust Cube Harness.

use anyhow::{bail, Context, Result};
use cube_vault::{huff4::Huff4, mxf, rans4::Rans4, stream, Codec, Vault};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const USAGE: &str = "usage:
  cube info <vault>                     model description and streams
  cube check <vault> [--decode]         verify every stream checksum (--decode: also decode every matrix)
  cube convert <vault>                  write vault.cv8 next to a v3-v7 vault (streams untouched)
  cube convert --single <vault> <out>   one-file vault: <out> = vault_x/vault.cv8 or x.cv8 (streams copied byte for byte)
  cube convert --folder <vault> <dir>   back to a folder: <dir>/vault.bin + vault.cv8
  cube reencode <vault>                 re-encode every matrix and compare with the stored bytes (codec parity)
  cube pack <model_dir> <vault> [--rans4] [--mxf4] [--convert-matrices] [--level q8|q6|q5|q4]
                                        pack a Hugging Face checkpoint (lossless; --convert-matrices rounds F16/F32 to bf16;
                                        --level: lossy, grouped integer matrices with a per-weight error bound)
  cube level <lossless vault> <out> --level q8|q6|q5|q4   size-level copy of a vault (no checkpoint needed)
  cube gate <lossless vault> <level vault>... [--tokens N] [--chunk N] [--text FILE] [--write] [engine options]
                                        precision gate: KL and top-token agreement vs lossless on fixed text
                                        (--write: store the certificate in the level vault; a FAIL is then refused
                                        by the engine unless --allow-failed-gate)
  cube spec <target> <draft> [--k N] [--tokens N] [--tree W[,W..] [--tree-budget N[,N..]] [--tree-verify match|rrs[,..]]]
                                        speculative decoding; --tree: also as a tree of W children per node (static:
                                        chain + side leaves; --tree-budget N: dynamic best-first tree of N nodes).
                                        Sampling: match = identical to the target alone (same seed), rrs = multi-candidate
                                        rejection sampling (exact in distribution; check with --dist N)
  cube treecheck <vault>                tree verification pass == plain passes along each branch (bit for bit)
                                        (--gpu-offload / --host-offload: on that path)
  cube gpubench <vault> [--tokens N] [--layer L]
                                        prompt kernels on one layer's largest matrix: ms, GFLOP/s, bit-identity to the
                                        fused kernel; copy speed to VRAM (pageable / page-locked)
  cube kvcheck <vault> [--gpu-offload|--host-offload] [engine options]
                                        saved prompt cache: 30 tokens saved, loaded into a new engine, 10 more tokens -
                                        logits bit-identical to one 40-token pass; other tokens refused
  cube offloadcheck <vault> [--host-offload] [--hold N|auto] [engine options]   (--hold: layers resident on the device; must match no hold bit for bit)
                                        dense matrix products on the GPU (or the host stand-in) vs the CPU engine:
                                        logits relL2 over a prompt, greedy tokens, time per pass
  cube draftcheck <target vault> <draft vault>... [--tokens N] [--chunk N] [--text FILE]
                                        how often the target's next token is in each draft's top 1/2/3/4 (fixed text)
  cube verify-source <vault> <model_dir>   compare every tensor of a vault with its source checkpoint
  cube download <org/repo> <dir>        download a Hugging Face model's weights, configs and tokenizer (resumable)
  cube adapt <checkpoint> [--gate] [--pack VAULT]   which engine / architecture file runs it, what the file misses;
                                        --gate: parity gate with its config (needs .venv); --pack: pack with the file
  cube adapt-list                       architecture files and their gate results
  cube compress <checkpoint> <dir>      pack a checkpoint into <dir>/vault_<name>_huff and check it (as the Models tab)
  cube adapt-gate [model_type]          parity gates for the architecture files (default configs; needs .venv)
  cube vault-file <vault> <name> [out]  write a file kept in the vault (tokenizer.json, config.json...) to out
  cube hot-experts <vault> [--gb N] [--by reads|uses|auto --held FILE] [--counts FILE] [--cover FILE]
                                        copy the experts most often read from disk (counts from chat --expert-use) to an
                                        NVMe expert file in data/hot_experts/<vault> (default 5 GB, keeps 2 GB free);
                                        --cover FILE: only report the share of FILE's disk reads it would serve;
                                        --by auto: the ranking that serves more of FILE's (--held) disk reads
  cube serve <vault> [--ctx N] [--threads N] [--batch N] [--resident-mb MB] [--expert-mb MB] [--kv16] [--log FILE] [--gpu | --gpu-layers N] [--patch FILE.wpat]
                                        run the engine on the nvme_engine_u line protocol (stdin/stdout)
  cube chat <vault> [--prompt TEXT] [--tools a,b] [--think|--no-think] [--mode auto|cpu] [--max-new N] [--ctx N] [--greedy] [--seed N] [--draft auto|none|VAULT] [--k N] [--prefill-batch N] [--count] [--tool-rounds N] [--kv-cache-mb N] [--gpu-hold auto|off|N] [--route-probe] [--expert-read-threads N] [--no-overlap] [--no-hot] [--expert-use [FILE]]
                                        talk to a model (with tools); without --prompt reads lines from stdin
  cube gpu-check <vault> [--ctx N] [--tokens N] [--layers N]   GPU engine vs CPU engine: logits, hidden states, greedy text, speed
  cube bench <vault> [--prompt N] [--tokens N] [serve options]   greedy prefill + decode timing (synthetic tokens)
  cube chat-bench <vault> [--mode auto|cpu] [--rounds N] [--max-new N] [--threads N] [--cpu-head]
                                        real chat replies in one session, as the app runs them: tok/s per reply, expert tier hits
  cube setup                            first-time setup: data folders, settings that fit this folder (moved/copied: rebased)
  cube tune <vault>                     what the Models tab's Tune does: measure candidate settings, write <vault>/tuned.json
  cube spec <target> <draft> [--k 8] [--tokens N] [--ctx N] [--temp T --top-p P --top-k K --seed S] [--text TEXT]
            [--draft-cpu] [--patch F] [--draft-patch F] [--dist N]
                                        speculative decoding vs the target alone: same tokens (greedy), speed, tokens per pass;
                                        --dist N: N sampled runs each way, distance between the token distributions
  cube patch-test-file <vault> <out.wpat> [scale]   random rank-1 patches on layers 0-1 (engine checks)
  cube mem                              free RAM, this process, the largest processes
  cube recommend <vault>                the settings the app picks for this vault on this machine now (context sized to RAM)";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("info") => info(a.get(2).context(USAGE)?),
        Some("hot-experts") => hot_experts(&a),
        Some("vault-file") => {
            // a file kept in the vault (tokenizer.json, config.json, chat template...) written out
            let v = Vault::open(a.get(2).context(USAGE)?)?;
            let name = a.get(3).context(USAGE)?;
            let b = v.file(name).with_context(|| format!("{name} is not in this vault"))?;
            let out = a.get(4).cloned().unwrap_or_else(|| name.clone());
            std::fs::write(&out, &b)?;
            println!("{out}: {} bytes", b.len());
            Ok(())
        }
        Some("check") => check(a.get(2).context(USAGE)?, a.iter().any(|x| x == "--decode")),
        Some("convert") if a.iter().any(|x| x == "--single" || x == "--folder") => {
            let pos: Vec<&String> = a[2..].iter().filter(|x| !x.starts_with("--")).collect();
            let (src, out) = (pos.first().context(USAGE)?, std::path::Path::new(pos.get(1).context(USAGE)?));
            let v = Vault::open(src)?;
            let t = Instant::now();
            let mut last = 0u64;
            let mut prog = |d: u64, n: u64| {
                if d >= last + (1 << 30) || d == n {
                    last = d;
                    eprintln!("  {:.1} / {:.1} GB", d as f64 / 1e9, n as f64 / 1e9);
                }
            };
            let single = a.iter().any(|x| x == "--single");
            if single {
                v.write_single(out, &mut prog)?;
            } else {
                v.write_folder(out, &mut prog)?;
            }
            let w = Vault::open(out)?;
            anyhow::ensure!(w.n_streams() == v.n_streams() && w.single_file() == single, "re-open check failed");
            for i in 0..v.n_streams() {
                anyhow::ensure!(w.stream(i).hash == v.stream(i).hash && w.stream(i).padded == v.stream(i).padded, "stream {i} differs");
            }
            if single {
                w.verify_data()?;
            }
            println!("wrote {} ({}, {} streams, {:.1} s)", out.display(), if single { "single file" } else { "vault.bin + vault.cv8" }, w.n_streams(), t.elapsed().as_secs_f64());
            Ok(())
        }
        Some("convert") => {
            let n = Vault::convert(a.get(2).context(USAGE)?)?;
            let v = Vault::open(a.get(2).unwrap())?;
            println!("wrote vault.cv8 ({n} bytes): {:?}, {} layers, {} streams", v.meta().arch, v.meta().layers, v.n_streams());
            Ok(())
        }
        Some("reencode") => reencode(a.get(2).context(USAGE)?),
        Some("pack") => {
            let (m, o) = (a.get(2).context(USAGE)?, a.get(3).context(USAGE)?);
            let opt = cube_pack::Options {
                codec: if a.iter().any(|x| x == "--rans4") { Codec::Rans4 } else { Codec::Huff4 },
                convert: a.iter().any(|x| x == "--convert-matrices"),
                mxf2: !a.iter().any(|x| x == "--mxf4"),
                repo: None,
                level: a.iter().position(|x| x == "--level").map(|i| a.get(i + 1).cloned().context("--level needs q8, q6, q5 or q4")).transpose()?,
            };
            let t0 = Instant::now();
            let arch = a.iter().position(|x| x == "--arch").map(|i| a.get(i + 1).cloned().context("--arch needs an architecture file")).transpose()?;
            let r = match arch {
                Some(f) => cube_pack::pack_with_arch(std::path::Path::new(m), std::path::Path::new(o), &opt, std::path::Path::new(&f), &|s: &str| eprint!("\r{s}      "))?,
                None => cube_pack::pack(std::path::Path::new(m), std::path::Path::new(o), &opt, &|s: &str| eprint!("\r{s}      "))?,
            };
            eprintln!();
            println!(
                "packed {:?}: {} streams, raw {:.1} MB -> {:.1} MB ({:.4}), lossy={}, {:.1}s",
                r.arch, r.streams, r.raw as f64 / 1e6, r.stored as f64 / 1e6, r.stored as f64 / r.raw.max(1) as f64, r.lossy, t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Some("level") => {
            let (src, o) = (a.get(2).context(USAGE)?, a.get(3).context(USAGE)?);
            let lv = a.iter().position(|x| x == "--level").and_then(|i| a.get(i + 1)).context("--level q8|q6|q5|q4")?;
            let t0 = Instant::now();
            let r = cube_pack::relevel(std::path::Path::new(src), std::path::Path::new(o), lv, &|s: &str| eprint!("\r{s}      "))?;
            eprintln!();
            println!(
                "level {lv}: {} streams, raw {:.1} MB -> {:.1} MB ({:.4}), {:.1}s",
                r.streams, r.raw as f64 / 1e6, r.stored as f64 / 1e6, r.stored as f64 / r.raw.max(1) as f64, t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Some("gate") => gate(&a),
        Some("draftcheck") => draftcheck(&a),
        Some("treecheck") => treecheck(&a),
        Some("offloadcheck") => offloadcheck(&a),
        Some("kvcheck") => kvcheck(&a),
        Some("gpubench") => {
            let v = Vault::open(a.get(2).context(USAGE)?)?;
            let n = a.iter().position(|x| x == "--tokens").and_then(|i| a.get(i + 1)).map_or(Ok(512), |x| x.parse())?;
            let l = a.iter().position(|x| x == "--layer").and_then(|i| a.get(i + 1)).map_or(Ok(0), |x| x.parse())?;
            print!("{}", cube_gpu::kernel_bench(&v, l, n)?);
            Ok(())
        }
        Some("yarn") => {
            let c: serde_json::Value = serde_json::from_slice(&std::fs::read(a.get(2).context(USAGE)?)?)?;
            let hd = c["head_dim"].as_u64().context("head_dim")? as usize;
            let (inv, att) = cube_pack::yarn(&c, hd)?;
            println!("{att:.17}");
            println!("{}", inv.iter().map(|x| format!("{:08x}", x.to_bits())).collect::<Vec<_>>().join(" "));
            Ok(())
        }
        Some("serve") => serve(&a),
        Some("adapt") => adapt(&a),
        Some("compress") => {
            // what the Models tab's "Compress selected" does: pack (built-in engine or architecture file), check
            let p = cube_core::paths::Paths::discover();
            let c = cube_core::paths::Config::load(&p);
            let (src, dst) = (std::path::PathBuf::from(a.get(2).context(USAGE)?), std::path::PathBuf::from(a.get(3).context(USAGE)?));
            let v = cube_core::hub::compress_local(&p, &c, &src, &dst, None, false, &mut |s| println!("{s}"), &|| false)?;
            println!("vault: {}", v.display());
            Ok(())
        }
        Some("adapt-list") => {
            let p = cube_core::paths::Paths::discover();
            let (files, errs) = cube_core::adapter::list(&p);
            for f in &files {
                let gates: Vec<String> = f.arch.model_types.iter().map(|mt| format!("{mt}: {}", cube_core::adapter::gate_record(&p, f, mt).map_or("not gated".to_string(), |g| g["result"].as_str().unwrap_or("?").to_string()))).collect();
                println!("{:<12} {}  [{}]", f.arch.name, f.path.display(), gates.join(", "));
            }
            for e in errs {
                println!("unreadable: {e}");
            }
            Ok(())
        }
        Some("adapt-gate") => {
            // the parity gate for every model type of every architecture file (default configs), or one model type
            let p = cube_core::paths::Paths::discover();
            let only = a.get(2).filter(|x| !x.starts_with("--")).cloned();
            let (files, _) = cube_core::adapter::list(&p);
            let mut bad = 0;
            let mut n = 0;
            for f in &files {
                for mt in &f.arch.model_types {
                    if only.as_ref().is_some_and(|o| o != mt) || cube_core::adapter::for_model_type(&p, mt).map(|x| x.path) != Some(f.path.clone()) {
                        continue;
                    }
                    n += 1;
                    if !cube_core::adapter::run_gate(&p, f, mt, None, &mut |s| println!("{s}"))? {
                        bad += 1;
                    }
                }
            }
            println!("adapt-gate: {n} model types, {bad} failed");
            anyhow::ensure!(n > 0, "no architecture file lists {}", only.unwrap_or_default());
            anyhow::ensure!(bad == 0, "{bad} gates failed");
            Ok(())
        }
        Some("download") => {
            // resumable: files already complete are skipped, a partial one continues where it stopped
            let repo = a.get(2).context(USAGE)?;
            let dir = std::path::Path::new(a.get(3).context(USAGE)?);
            // progress lines (indented) on stderr, the rest on stdout (a bat can log stdout and still show progress)
            cube_core::hub::download(repo, dir, &mut |s: String| if s.starts_with("  ") { eprintln!("{s}") } else { println!("{s}") }, &|| false)
        }
        Some("bench") => bench(&a),
        Some("chat-bench") => chat_bench(&a),
        Some("recommend") => {
            let (s, notes) = cube_core::settings::recommended(std::path::Path::new(a.get(2).context(USAGE)?))?;
            for n in notes {
                println!("{n}");
            }
            println!("{}", serde_json::Value::Object(s));
            Ok(())
        }
        Some("setup") => {
            // first-time setup: make the settings fit the folder this harness sits in (fresh clone, moved, copied)
            let p = cube_core::paths::Paths::discover();
            for l in cube_core::setup::first_time(&p)? {
                println!("{l}");
            }
            Ok(())
        }
        Some("tune") => {
            let p = cube_core::paths::Paths::discover();
            p.ensure_dirs();
            let cfg = cube_core::paths::Config::load(&p);
            let v = cube_core::paths::canon(std::path::Path::new(a.get(2).context(USAGE)?));
            cube_core::hub::tune(&p, &cfg, &v, 64, &mut |s| println!("{s}"))?;
            Ok(())
        }
        Some("patch-test-file") => {
            // a random rank-1 patch on every matrix of layers 0 and 1 (for checking that engines apply patches alike)
            let v = Vault::open(a.get(2).context(USAGE)?)?;
            let m = v.meta();
            let scale: f32 = a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1.0);
            let mut st = 0x9E3779B97F4A7C15u64;
            let mut rnd = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                ((st >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.2 * scale
            };
            let ks = if m.arch == cube_vault::meta::Arch::Dense { 7 } else { 4 };
            let mut list = Vec::new();
            for l in 0..m.layers.min(2) {
                for k in 0..ks {
                    let (od, id) = cube_engine::patch::dims(m, k);
                    list.push(cube_engine::patch::Patch { l, k, u: (0..od).map(|_| rnd()).collect(), w: (0..id).map(|_| rnd()).collect() });
                }
            }
            let out = a.get(3).context(USAGE)?;
            cube_engine::patch::Patches { list, source: String::new() }.save(std::path::Path::new(out))?;
            println!("wrote {out}");
            Ok(())
        }
        Some("spec") => spec(&a),
        Some("mem") => {
            println!("{}", cube_core::hw::mem_report());
            Ok(())
        }
        Some("chat") => chat(&a),
        Some("gpu-check") => gpu_check(&a),
        Some("verify-source") => {
            let v = Vault::open(a.get(2).context(USAGE)?)?;
            let (n, bad) = cube_pack::verify_against_source_with(&v, std::path::Path::new(a.get(3).context(USAGE)?), &|s: &str| eprintln!("{s}"))?;
            println!("verify-source: {n} tensors compared, {bad} mismatches");
            if bad > 0 {
                bail!("{bad} mismatches");
            }
            Ok(())
        }
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

fn info(dir: &str) -> Result<()> {
    let v = Vault::open(dir)?;
    let m = v.meta();
    println!(
        "{}: {} (v8 manifest: {}{})",
        dir,
        match v.legacy_version {
            Some(x) => format!("WVAULT {x}"),
            None => "v8".into(),
        },
        v.legacy_version.is_none(),
        if v.single_file() { ", single file" } else { "" }
    );
    if let Some(mo) = &m.moe {
        // what the RAM expert cache works with: experts differ in stored size
        let n = mo.n_experts_total(m.layers);
        let sz: Vec<u64> = (0..n).map(|i| v.stream(mo.expert_stream0 + i).padded).collect();
        let (mn, mx) = (sz.iter().min().copied().unwrap_or(0), sz.iter().max().copied().unwrap_or(0));
        let mean = sz.iter().sum::<u64>() as f64 / n.max(1) as f64;
        println!("experts: {n} streams, stored size min {:.2} / mean {:.2} / max {:.2} MB", mn as f64 / 1e6, mean / 1e6, mx as f64 / 1e6);
        // misses of one layer that sit next to each other in the file are read as one read
        let next: usize = (0..n.saturating_sub(1)).filter(|&i| { let (a, b) = (v.stream(mo.expert_stream0 + i), v.stream(mo.expert_stream0 + i + 1)); a.off + a.padded == b.off }).count();
        println!("experts directly followed in the file by the next expert: {next} of {}", n.saturating_sub(1));
    }
    println!("{}", serde_json::to_string_pretty(m)?);
    let total: u64 = v.manifest.streams.iter().map(|s| s.e.padded).sum();
    println!("{} streams, {:.3} GB; resident {} floats; rope table {}", v.n_streams(), total as f64 / 1e9, v.resident().len(), v.manifest.rope_inv.len());
    Ok(())
}

/// What one sub-blob is, from the model description and the stream role.
/// What a sub-blob holds: told by its magic (QNT1 / MXF4 / MXF2 / "F32 "), else the vault's weight codec.
fn sub_kind(v: &Vault, b: &[u8]) -> &'static str {
    match b.get(0..4) {
        Some(m) if m == cube_vault::quant::MAGIC => "quant",
        Some(b"MXF4") | Some(b"MXF2") => "mxf",
        Some(b"F32 ") => "f32",
        _ => match v.meta().codec {
            Codec::Huff4 => "huff4",
            Codec::Rans4 => "rans4",
        },
    }
}

fn check(dir: &str, decode: bool) -> Result<()> {
    let v = Vault::open(dir)?;
    let t0 = Instant::now();
    let bad = AtomicUsize::new(0);
    let mats = AtomicUsize::new(0);
    let bytes: u64 = v.manifest.streams.iter().map(|s| s.e.padded).sum();
    (0..v.n_streams()).into_par_iter().try_for_each(|i| -> Result<()> {
        let buf = match v.read_stream_checked(i) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e:#}");
                bad.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        };
        if decode {
            for b in stream::sub_blobs(&buf)?.iter() {
                match sub_kind(&v, b) {
                    "quant" => {
                        cube_vault::quant::Quant::parse(b)?.decode();
                    }
                    "huff4" => {
                        Huff4::parse(b)?.decode_bits();
                    }
                    "rans4" => {
                        Rans4::parse(b)?.decode_bits();
                    }
                    "mxf" => {
                        mxf::Mxf::parse(b)?.all_scales();
                    }
                    _ => {
                        mxf::f32_view(b)?;
                    }
                }
                mats.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    })?;
    if v.single_file() {
        if let Err(e) = v.verify_data() {
            eprintln!("{e:#}");
            bad.fetch_add(1, Ordering::Relaxed);
        }
    }
    let s = t0.elapsed().as_secs_f64();
    let bad = bad.into_inner();
    println!(
        "vault {}: {} streams, {:.0} MB in {:.1}s ({:.0} MB/s){}, bad={}",
        if bad == 0 { "OK" } else { "CORRUPT" },
        v.n_streams(),
        bytes as f64 / 1e6,
        s,
        bytes as f64 / 1e6 / s,
        if decode { format!(", {} sub-blobs decoded", mats.into_inner()) } else { String::new() },
        bad
    );
    if bad > 0 {
        bail!("{bad} bad streams");
    }
    Ok(())
}

/// Decode every matrix and encode it again with the Rust encoders; the bytes must equal the stored blob (made by the
/// Python packers), and the whole rebuilt stream must equal the stored stream.
fn reencode(dir: &str) -> Result<()> {
    let v = Vault::open(dir)?;
    let t0 = Instant::now();
    let same = AtomicUsize::new(0);
    let diff = AtomicUsize::new(0);
    (0..v.n_streams()).into_par_iter().try_for_each(|i| -> Result<()> {
        let buf = v.read_stream(i)?;
        let subs = stream::sub_blobs(&buf)?;
        let mut rebuilt: Vec<Vec<u8>> = Vec::new();
        for b in subs.iter() {
            let nb = match sub_kind(&v, b) {
                // lossy: the source is not in the vault, so there is nothing to re-encode from (copied as stored)
                "quant" => b.to_vec(),
                "huff4" => {
                    let h = Huff4::parse(b)?;
                    cube_vault::huff4::compress(&h.decode_bits(), h.rows, h.cols)?
                }
                "rans4" => {
                    let r = Rans4::parse(b)?;
                    cube_vault::rans4::encode(&r.decode_bits(), r.rows, r.cols, r.mbits, r.r)?
                }
                "mxf" => {
                    let m = mxf::Mxf::parse(b)?;
                    if &b[0..4] == b"MXF2" {
                        mxf::mxf2_blob(m.blocks(), &m.all_scales(), m.rows, m.nb)?
                    } else {
                        mxf::mxf4_blob(m.blocks(), &m.all_scales(), m.rows, m.nb)
                    }
                }
                _ => mxf::f32_blob(&mxf::f32_view(b)?),
            };
            rebuilt.push(nb);
        }
        let refs: Vec<&[u8]> = rebuilt.iter().map(|x| x.as_slice()).collect();
        let (sb, size) = stream::build(&refs);
        if sb == buf && size == v.stream(i).size {
            same.fetch_add(1, Ordering::Relaxed);
        } else {
            eprintln!("stream {i}: rebuilt bytes differ");
            diff.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    })?;
    let (s, d) = (same.into_inner(), diff.into_inner());
    println!("reencode: {s} streams byte-identical, {d} different ({:.1}s)", t0.elapsed().as_secs_f64());
    if d > 0 {
        bail!("{d} streams differ");
    }
    Ok(())
}

fn engine_opts(a: &[String], from: usize, extra: &mut Vec<(String, String)>) -> Result<(cube_engine::Options, usize, Option<String>)> {
    let mut o = cube_engine::Options::default();
    let mut threads = 0usize;
    let mut log: Option<String> = None;
    let mut i = from;
    let val = |i: usize| -> Result<&String> { a.get(i + 1).with_context(|| format!("{} needs a value", a[i])) };
    while i < a.len() {
        match a[i].as_str() {
            "--ctx" => { o.ctx = val(i)?.parse()?; i += 1; }
            "--threads" => { threads = val(i)?.parse()?; i += 1; }
            "--batch" => { o.batch = val(i)?.parse::<usize>()?.max(1); i += 1; }
            "--resident-mb" => { o.resident_mb = if val(i)? == "auto" { -1.0 } else { val(i)?.parse()? }; i += 1; }
            "--expert-mb" => { o.expert_cache_mb = val(i)?.parse()?; i += 1; }
            "--kv16" => o.kv16 = true,
            "--hot" => { o.hot_dir = Some(std::path::PathBuf::from(val(i)?)); i += 1; }
            "--log" => { log = Some(val(i)?.clone()); i += 1; }
            // accepted for compatibility with nvme_engine_u; no effect here
            "--cached" | "--gpu" => {}
            "--gpu-layers" => { i += 1; }
            "--io-threads" => { o.io_threads = val(i)?.parse::<usize>()?.max(1); i += 1; }
            "--io-chunk" => { o.io_chunk_mb = val(i)?.parse::<usize>()?.max(1); i += 1; }
            "--io-ahead" => { o.io_ahead = val(i)?.parse::<usize>()?.max(1); i += 1; }
            "--io-buffered" => o.io_mode = cube_engine::model::IoMode::Buffered,
            "--io-direct" => o.io_mode = cube_engine::model::IoMode::Direct,
            "--log-detail" | "--vram-mb" | "--dev-experts-cpu" | "--patch" | "--hold" => { i += 1; }
            "--cpu-head" | "--dev-head-cpu" | "--gpu-offload" | "--host-offload" => {}
            "--allow-failed-gate" => o.allow_failed_gate = true,
            "--route-probe" => o.route_probe = true,
            "--expert-read-threads" => { o.expert_read_threads = val(i)?.parse()?; i += 1; }
            "--no-overlap" => o.no_expert_overlap = true,
            "--prefetch" => {
                o.prefetch = 2;
                if let Some(n) = a.get(i + 1).filter(|x| x.starts_with(|c: char| c.is_ascii_digit())) {
                    o.prefetch = n.parse()?;
                    i += 1;
                }
            }
            "--prompt" | "--tokens" => { extra.push((a[i].clone(), val(i)?.clone())); i += 1; }
            x => bail!("unknown option {x}"),
        }
        i += 1;
    }
    if let Ok(m) = std::env::var("NVME_KV_MARGIN") { o.kv_margin = m.parse().unwrap_or(1024); }
    if threads == 0 {
        threads = std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(2).max(1);
    }
    o.threads = threads;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    Ok((o, threads, log))
}

/// gpt-oss: put a device expert tier under the RAM cache. `--gpu` (VRAM, budget `--vram-mb` or free VRAM - 600 MB) or
/// `--dev-experts-cpu N` (N slots in host memory, the same tiering without a GPU, for tests). Returns a description.
/// --gpu-offload: dense layers' matrix products on the GPU as the layers stream; --host-offload: the same plumbing computed
/// on the CPU (a stand-in that must match the plain engine bit for bit).
/// `--hold N|auto`: keep layers resident on the offload device (auto: as many as fit in free VRAM - 400 MB - attention).
fn attach_offload(a: &[String], e: &mut cube_engine::Engine) -> Result<Option<String>> {
    let hold = a.iter().position(|x| x == "--hold").and_then(|i| a.get(i + 1)).cloned();
    if a.iter().any(|x| x == "--gpu-offload") {
        let mut o = cube_gpu::GpuOffload::open(&e.vault)?;
        let mut what = String::new();
        if let Some(h) = &hold {
            let free = cube_gpu::vram().map_or(0u64, |v| v.0 as u64);
            let spare = 400_000_000 + cube_gpu::GpuOffload::attention_reserve(&e.vault, e.opt.ctx, e.opt.batch.max(512));
            let mut plan = cube_gpu::GpuOffload::hold_plan(&e.vault, free.saturating_sub(spare));
            if h != "auto" {
                plan.truncate(h.parse()?);
            }
            let b = o.hold(&e.vault, &plan)?;
            what = format!(", {} layers resident in VRAM ({:.2} GB)", cube_engine::backend::LayerOffload::held(&o).len(), b as f64 / 1e9);
        }
        e.attach_offload(Box::new(o))?;
        return Ok(Some(format!("matrix products on the GPU (--gpu-offload){what}")));
    }
    if a.iter().any(|x| x == "--host-offload") {
        let mut o = cube_engine::backend::HostOffload::new(e.m.codec);
        let mut what = String::new();
        if let Some(h) = &hold {
            let n: usize = if h == "auto" { e.m.layers / 2 } else { h.parse()? };
            let layers: Vec<usize> = (0..e.m.layers).rev().take(n).collect();
            o.hold(&e.vault, &layers)?;
            what = format!(", {} layers held by the stand-in", layers.len());
        }
        e.attach_offload(Box::new(o))?;
        return Ok(Some(format!("matrix products through the host stand-in offload (--host-offload){what}")));
    }
    Ok(None)
}

fn attach_dev_experts(a: &[String], e: &mut cube_engine::Engine) -> Result<Option<String>> {
    if a.iter().any(|x| x == "--dev-head-cpu") {
        let h = cube_engine::model::HostHead::new(&e.vault)?;
        e.attach_head(Box::new(h))?;
    }
    if e.m.moe.is_none() {
        return Ok(None);
    }
    let num = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|x| x.parse::<u64>().ok());
    if let Some(n) = num("--dev-experts-cpu") {
        let d = cube_engine::model::HostExperts::new(&e.m, n as usize)?;
        let s = cube_engine::store::ExpertDevice::describe(&d);
        e.attach_expert_device(Box::new(d));
        return Ok(Some(s));
    }
    if a.iter().any(|x| x == "--gpu") {
        let budget = num("--vram-mb").map(|mb| mb * 1_000_000);
        return Ok(Some(cube_gpu::attach_moe_tiers(e, !a.iter().any(|x| x == "--cpu-head"), 600_000_000, budget)?));
    }
    Ok(None)
}

/// `--resident-mb auto`: what the app pins (free RAM - 1.5 GB - KV cache, x 0.8); MoE models also get the app's prompt batch.
fn auto_ram(v: &Vault, o: &mut cube_engine::Options) {
    if o.resident_mb < 0.0 {
        let kv = cube_core::hw::kv_bytes(v.meta(), o.ctx, o.kv16) / 1e6;
        o.resident_mb = ((cube_core::hw::ram_mb().1 - 1500.0 - kv).max(0.0)) * 0.8;
        if v.meta().moe.is_some() {
            o.batch = 128;
        }
    }
}

/// `--patch file.wpat`: rank-1 weight patches for this model
fn cli_patches(a: &[String], m: &cube_vault::meta::ModelMeta) -> Result<Option<std::sync::Arc<cube_engine::patch::Patches>>> {
    match a.iter().position(|x| x == "--patch").and_then(|i| a.get(i + 1)) {
        Some(f) => {
            let p = cube_engine::patch::Patches::load(std::path::Path::new(f), m)?;
            eprintln!("applying {} rank-1 weight patches from {f}", p.list.len());
            Ok(Some(std::sync::Arc::new(p)))
        }
        None => Ok(None),
    }
}

fn spec(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let (tv, dv) = (a.get(2).context(USAGE)?, a.get(3).context(USAGE)?);
    let flag = |k: &str| a.iter().any(|x| x == k);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let num = |k: &str, d: f64| opt(k).and_then(|x| x.parse::<f64>().ok()).unwrap_or(d);
    let (k, ntok, ctx) = (num("--k", 8.0) as usize, num("--tokens", 48.0) as usize, num("--ctx", 1024.0) as usize);
    let (temp, topp, topk, seed) = (num("--temp", 0.0) as f32, num("--top-p", 0.8) as f32, num("--top-k", 20.0) as i32, num("--seed", 1.0) as u64);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(2).max(1);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    let v = Vault::open(tv)?;
    let tok = cube_core::template::Tok::from_vault(&v).ok();
    let mut o = cube_engine::Options { ctx, resident_mb: -1.0, threads, ..Default::default() };
    auto_ram(&v, &mut o);
    // a tree pass is one target batch: room for the largest --tree-budget (the app uses 512 with GPU products)
    let maxb = opt("--tree-budget").map_or(0, |b| b.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).max().unwrap_or(0));
    o.batch = if flag("--gpu-offload") { 512 } else { o.batch.max(maxb + 1) };
    let mut t = cube_engine::Engine::open(v, o.clone())?;
    if let Some(p) = cli_patches(a, &t.m.clone())? {
        t.attach_patches(p);
    }
    let dvault = Vault::open(dv)?;
    let dpatch = match opt("--draft-patch") {
        Some(f) => Some(std::sync::Arc::new(cube_engine::patch::Patches::load(std::path::Path::new(&f), dvault.meta())?)),
        None => None,
    };
    // a size-level draft runs on the CPU (no GPU kernels for levels until P4)
    let level_draft = dvault.meta().level.is_some();
    let mut d: Box<dyn Backend> = match cube_gpu::gpu().filter(|_| !flag("--draft-cpu") && !level_draft) {
        Some(g) => {
            let mut x = cube_gpu::GpuDense::open(&dvault, ctx, None)?;
            if let Some(p) = &dpatch {
                x.attach_patches(p)?;
            }
            println!("draft on {}", g.name);
            Box::new(x)
        }
        None => {
            let mut x = cube_engine::Engine::open(dvault, cube_engine::Options { ctx, resident_mb: 1e9, threads, ..Default::default() })?;
            if let Some(p) = dpatch {
                x.attach_patches(p);
            }
            println!("draft on the CPU{}", if level_draft { " (size level)" } else { "" });
            Box::new(x)
        }
    };
    // the target's offload after the draft, as in the app: layers held in VRAM (--hold) take what the draft left
    if let Some(d) = attach_offload(a, &mut t)? {
        println!("target: {d}");
    }
    let eos: Vec<u32> = t.m.eos.iter().filter(|&&e| e >= 0).map(|&e| e as u32).collect();
    let prompt: Vec<u32> = match (&tok, opt("--text")) {
        (Some(tk), text) if tk.chat_template.is_some() => tk.apply(&serde_json::json!([{"role": "user", "content": text.unwrap_or_else(|| "In one sentence, what is lossless compression?".into())}]), None, &serde_json::Map::new())?,
        _ => (0..24u32).map(|i| (1000 + 7919 * i) % t.m.vocab as u32).collect(),
    };
    let show = |o: &[u32]| tok.as_ref().map_or_else(|| format!("{o:?}"), |tk| format!("{:?}", tk.decode(o, false)));
    println!("prompt {} tokens, k={k}, temp={temp}", prompt.len());
    if let Some(n) = opt("--dist").and_then(|x| x.parse::<usize>().ok()) {
        let tree = match opt("--tree") {
            Some(ws) => Some(tree_opts(&ws, k, opt("--tree-budget"), opt("--tree-verify").or(Some("rrs".into())), temp, topp, topk, seed)?.remove(0)),
            None => None,
        };
        if let Some(o) = &tree {
            println!("distribution test of the tree {}", tree_name(o));
        }
        return spec_dist(&mut t, d.as_mut(), k, &prompt, n, temp, topp, topk, &eos, tree);
    }
    let tm = Instant::now();
    let (r, _, rs) = cube_engine::backend::generate(&mut t, &prompt, ntok, temp, topp, topk, seed, &eos, &mut |_| false)?;
    let plain_s = tm.elapsed().as_secs_f64();
    println!("PLAIN {} tokens, {:.2} tok/s decode, {plain_s:.1} s total\n  {}", r.len(), rs.tok_s, show(&r));
    t.reset();
    d.reset();
    let tm = Instant::now();
    let (sp, _, st, ss) = cube_engine::spec::generate(&mut t, d.as_mut(), k, &prompt, ntok, temp, topp, topk, seed, &eos, &mut |_| false)?;
    let spec_s = tm.elapsed().as_secs_f64();
    println!("SPEC  {} tokens, {:.2} tok/s decode, {spec_s:.1} s total\n  {}", sp.len(), st.tok_s, show(&sp));
    println!("{}", ss.line(k, sp.len()));
    println!("speed-up (decode) x{:.2}", st.tok_s / rs.tok_s.max(1e-9));
    let same = |x: &[u32]| r.iter().zip(x).position(|(a, b)| a != b).or((r.len() != x.len()).then(|| r.len().min(x.len())));
    if temp <= 0.0 {
        match same(&sp) {
            None => println!("MATCH: greedy output IDENTICAL to the target alone ({} tokens)", r.len()),
            Some(i) => bail!("MISMATCH at token {i}: plain {:?} spec {:?}", r.get(i), sp.get(i)),
        }
    }
    // --tree W[,W2..]: the same draft as a tree; --tree-budget N: dynamic tree of N nodes; --tree-verify match|rrs
    if let Some(ws) = opt("--tree") {
        for o in tree_opts(&ws, k, opt("--tree-budget"), opt("--tree-verify"), temp, topp, topk, seed)? {
            t.reset();
            d.reset();
            let tm = Instant::now();
            let (tr, _, tt, ts) = cube_engine::spec::generate_tree(&mut t, d.as_mut(), &o, &prompt, ntok, &eos, &mut |_| false)?;
            let tree_s = tm.elapsed().as_secs_f64();
            let name = tree_name(&o);
            println!("TREE {name} {} tokens, {:.2} tok/s decode, {tree_s:.1} s total", tr.len(), tt.tok_s);
            println!("  {}", ts.tree_line(tr.len()));
            println!("  speed-up (decode) x{:.2} vs plain, x{:.2} vs the chain", tt.tok_s / rs.tok_s.max(1e-9), tt.tok_s / st.tok_s.max(1e-9));
            if temp > 0.0 && o.verify == cube_engine::spec::TreeVerify::Rrs {
                println!("  (rrs: sampled output differs from the plain run by design; exactness of its distribution: --dist N)");
                continue;
            }
            match same(&tr) {
                None => println!("MATCH: tree {name} output IDENTICAL to the target alone ({} tokens)", r.len()),
                Some(i) => bail!("MISMATCH (tree {name}) at token {i}: plain {:?} tree {:?}", r.get(i), tr.get(i)),
            }
        }
    }
    if let Some(d) = t.offload_describe() {
        println!("offload: {d}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tree_opts(ws: &str, k: usize, budget: Option<String>, verify: Option<String>, temp: f32, topp: f32, topk: i32, seed: u64) -> Result<Vec<cube_engine::spec::TreeOpts>> {
    use cube_engine::spec::{TreeOpts, TreeVerify};
    // every combination of the comma lists: --tree 2,3 --tree-budget 0,24 --tree-verify match,rrs
    let list = |x: Option<String>, d: &str| x.unwrap_or_else(|| d.into()).split(',').map(|y| y.trim().to_string()).collect::<Vec<_>>();
    let mut v = Vec::new();
    for vf in list(verify, "match") {
        let verify = match vf.as_str() {
            "match" => TreeVerify::Match,
            "rrs" => TreeVerify::Rrs,
            x => bail!("--tree-verify {x}: match or rrs"),
        };
        if temp <= 0.0 && verify == TreeVerify::Rrs {
            continue; // greedy is always match
        }
        for b in list(budget.clone(), "0") {
            for w in ws.split(',') {
                v.push(TreeOpts { w: w.trim().parse()?, depth: k, budget: b.parse()?, temp, topp, topk, seed, verify });
            }
        }
    }
    anyhow::ensure!(!v.is_empty(), "no tree to run");
    Ok(v)
}

fn tree_name(o: &cube_engine::spec::TreeOpts) -> String {
    let shape = if o.budget > 0 { format!("w={} budget={}", o.w, o.budget) } else { format!("w={}", o.w) };
    if o.temp > 0.0 { format!("{shape} {:?}", o.verify).to_lowercase() } else { shape }
}

/// N sampled 3-token continuations of `prompt` from the target alone and with the draft: per position, the total variation
/// distance between the two empirical token distributions, next to the distance between two halves of the plain runs (noise).
#[allow(clippy::too_many_arguments)]
fn spec_dist(t: &mut dyn cube_engine::Backend, d: &mut dyn cube_engine::Backend, k: usize, prompt: &[u32], n: usize, temp: f32, topp: f32, topk: i32, eos: &[u32], tree: Option<cube_engine::spec::TreeOpts>) -> Result<()> {
    use std::collections::HashMap;
    anyhow::ensure!(temp > 0.0, "--dist needs --temp > 0");
    let base = prompt.len() - 1;
    let pre = |b: &mut dyn cube_engine::Backend| -> Result<()> {
        b.reset();
        let bs = b.batch();
        for ch in prompt[..base].chunks(bs) {
            b.forward(ch, 0, false)?;
        }
        Ok(())
    };
    pre(t)?;
    pre(d)?;
    let last = &prompt[base..];
    let len = 4;
    let (mut plain, mut spec, mut draft): (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>) = (Vec::new(), Vec::new(), Vec::new());
    let tm = Instant::now();
    let _ = eos;
    for i in 0..n {
        let seed = 1000 + i as u64 * 7919;
        t.set_pos(base)?;
        let (o, ..) = cube_engine::backend::generate(t, last, len, temp, topp, topk, seed, &[], &mut |_| false)?;
        plain.push(o);
        t.set_pos(base)?;
        d.set_pos(base)?;
        let (o, ..) = match &tree {
            Some(tr) => cube_engine::spec::generate_tree(t, d, &cube_engine::spec::TreeOpts { seed: seed ^ 0x5555, ..tr.clone() }, last, len, &[], &mut |_| false)?,
            None => cube_engine::spec::generate(t, d, k, last, len, temp, topp, topk, seed ^ 0x5555, &[], &mut |_| false)?,
        };
        spec.push(o);
        // control: the draft alone (what a broken accept rule that keeps every drafted token would produce)
        d.set_pos(base)?;
        let (o, ..) = cube_engine::backend::generate(d, last, len, temp, topp, topk, seed ^ 0x3333, &[], &mut |_| false)?;
        draft.push(o);
        if (i + 1) % 100 == 0 {
            println!("  {} / {n} ({:.0} s)", i + 1, tm.elapsed().as_secs_f64());
        }
    }
    let tvd = |x: &[&Vec<u32>], y: &[&Vec<u32>], p: usize| -> f64 {
        let mut h: HashMap<u32, (f64, f64)> = HashMap::new();
        for s in x {
            h.entry(s[p]).or_default().0 += 1.0 / x.len() as f64;
        }
        for s in y {
            h.entry(s[p]).or_default().1 += 1.0 / y.len() as f64;
        }
        0.5 * h.values().map(|(a, b)| (a - b).abs()).sum::<f64>()
    };
    let h = n / 2;
    let (pa, pb): (Vec<&Vec<u32>>, Vec<&Vec<u32>>) = (plain[..h].iter().collect(), plain[h..].iter().collect());
    let (sa, sb): (Vec<&Vec<u32>>, Vec<&Vec<u32>>) = (spec[..h].iter().collect(), spec[h..].iter().collect());
    let mut worst: f64 = 0.0;
    for p in 0..len {
        let noise = tvd(&pa, &pb, p);
        let (x1, x2) = (tvd(&pa, &sb, p), tvd(&sa, &pb, p));
        let distinct = plain.iter().map(|s| s[p]).collect::<std::collections::HashSet<_>>().len();
        let dr: Vec<&Vec<u32>> = draft[h..].iter().collect();
        let ctl = tvd(&pa, &dr, p);
        println!("position {p}: TV(target, spec) {x1:.3} / {x2:.3}   noise TV(target, target) {noise:.3}   control TV(target, draft alone) {ctl:.3}   ({distinct} distinct tokens)");
        worst = worst.max((x1.max(x2) - noise) / noise.max(0.02));
    }
    println!("DIST {}", if worst < 1.0 { "OK: spec within the sampling noise of the target alone" } else { "SUSPECT: spec further from the target than sampling noise" });
    Ok(())
}

fn tiers_line(e: &dyn cube_engine::Backend) -> Option<String> {
    e.expert_tiers().map(|(r, d, m, rc, dc)| format!("M ram_hits={r} vram_hits={d} misses={m} ram_slots={rc} vram_slots={dc} hit_pct={:.1}", 100.0 * (r + d) as f64 / (r + d + m).max(1) as f64))
}

fn serve(a: &[String]) -> Result<()> {
    let vdir = a.get(2).context(USAGE)?;
    let (o, threads, log) = engine_opts(a, 3, &mut Vec::new())?;
    let t0 = Instant::now();
    let v = Vault::open(vdir)?;
    let mut o = o;
    auto_ram(&v, &mut o);
    let (gpu_all, gpu_layers) = (a.iter().any(|x| x == "--gpu"), a.iter().position(|x| x == "--gpu-layers").and_then(|i| a.get(i + 1)).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0));
    let moe = v.meta().moe.is_some();
    let pt = cli_patches(a, v.meta())?;
    let qwen4 = v.meta().arch == cube_vault::meta::Arch::Qwen4Moe;
    let graph = v.meta().arch == cube_vault::meta::Arch::Graph;
    let (e, ring_margin): (Box<dyn cube_engine::Backend>, Option<usize>) = if graph {
        anyhow::ensure!(pt.is_none() && !gpu_all && gpu_layers == 0, "architecture-file models run on the CPU graph engine (no patches or GPU modes yet)");
        (Box::new(cube_engine::GraphEngine::open(v, o)?), None)
    } else if qwen4 {
        anyhow::ensure!(pt.is_none() && gpu_layers == 0, "Qwen4-MoE: no weight patches or split mode yet");
        let mut e = cube_engine::Qwen4Engine::open(v, o)?;
        let num = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|x| x.parse::<u64>().ok());
        // stand-ins without a GPU (same tiering code, CPU maths), or the VRAM tiers
        if a.iter().any(|x| x == "--dev-head-cpu") {
            let h = cube_engine::model::HostHead::new(&e.vault)?;
            e.attach_head(Box::new(h))?;
        }
        if let Some(n) = num("--dev-experts-cpu") {
            let d = cube_engine::model::HostExperts::new(&e.m, n as usize)?;
            eprintln!("{}", cube_engine::store::ExpertDevice::describe(&d));
            e.attach_expert_device(Box::new(d));
        } else if gpu_all {
            let budget = num("--vram-mb").map(|mb| mb * 1_000_000);
            eprintln!("{}", cube_gpu::attach_qwen4_tiers(&mut e, !a.iter().any(|x| x == "--cpu-head"), 600_000_000, budget)?);
        }
        (Box::new(e), None)
    } else if gpu_all && !moe {
        let mut g = cube_gpu::GpuDense::open(&v, o.ctx, None)?;
        if let Some(p) = &pt {
            g.attach_patches(p)?;
        }
        (Box::new(g), None)
    } else {
        let mut e = cube_engine::Engine::open(v, o)?;
        if let Some(p) = &pt {
            e.attach_patches(p.clone());
        }
        if let Some(d) = attach_dev_experts(a, &mut e)? {
            eprintln!("expert tier: {d}");
        }
        if let Some(d) = attach_offload(a, &mut e)? {
            eprintln!("{d}");
        }
        if gpu_layers > 0 {
            let mut g = cube_gpu::GpuDense::open(&e.vault, e.opt.ctx, Some(gpu_layers))?;
            if let Some(p) = &pt {
                g.attach_patches(p)?;
            }
            e.attach_prefix(Box::new(g));
        }
        let rm = if e.has_ring() { Some(e.opt.kv_margin) } else { None };
        (Box::new(e), rm)
    };
    let logf = match &log { Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(p)?), None => None };
    let dump = match std::env::var("NVME_DUMP_H") { Ok(p) => Some(std::fs::File::create(p)?), Err(_) => None };
    eprintln!("engine ready: {} layers, {threads} threads, {:.0} MB pinned, {:.2}s", e.meta().layers, e.pinned_bytes() as f64 / 1e6, t0.elapsed().as_secs_f64());
    let mut s = cube_engine::serve::Server { e, ring_margin, log: logf, dump, ignore_eos: std::env::var("NVME_IGNORE_EOS").is_ok() };
    let rx = cube_engine::serve::stdin_lines();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    s.run(rx, &mut out)
}

fn bench(a: &[String]) -> Result<()> {
    let vdir = a.get(2).context(USAGE)?;
    let mut ex = Vec::new();
    let (o, threads, _) = engine_opts(a, 3, &mut ex)?;
    let get = |k: &str, d: usize| ex.iter().find(|(x, _)| x == k).and_then(|(_, v)| v.parse().ok()).unwrap_or(d);
    let (np, nt) = (get("--prompt", 8), get("--tokens", 16));
    let t0 = Instant::now();
    let v = Vault::open(vdir)?;
    let mut o = o;
    auto_ram(&v, &mut o);
    let pt = cli_patches(a, v.meta())?;
    let mut e = cube_engine::Engine::open(v, o)?;
    if let Some(p) = pt {
        e.attach_patches(p);
    }
    if let Some(d) = attach_offload(a, &mut e)? {
        println!("{d}");
    }
    if let Some(d) = attach_dev_experts(a, &mut e)? {
        println!("expert tier: {d}");
    }
    println!("BENCH {:?} layers={} threads={threads} open_s={:.2} pinned_MB={:.0} resident_MB={:.0} io={}", e.m.arch, e.m.layers, t0.elapsed().as_secs_f64(), e.pinned_bytes() as f64 / 1e6, e.opt.resident_mb, e.io_describe().replace(' ', "_"));
    let prompt: Vec<u32> = (0..np as u32).map(|i| 100 + i * 7).collect();
    let tp = Instant::now();
    let b = e.opt.batch;
    for (i, ch) in prompt.chunks(b).enumerate() {
        e.forward(ch, u8::from((i + 1) * b >= np), false)?;
    }
    let pms = tp.elapsed().as_secs_f64() * 1e3;
    let mut tok = cube_engine::sample::argmax(&e.logits) as u32;
    let (mut ms, mut w, mut r, mut by, mut at, mut cm, mut lm) = (Vec::new(), 0.0, 0.0, 0u64, 0.0, 0.0, 0.0);
    for _ in 0..nt {
        let t = Instant::now();
        e.forward(&[tok], 1, false)?;
        tok = cube_engine::sample::argmax(&e.logits) as u32;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        w += e.timing.wait_ms; r += e.timing.read_ms; cm += e.timing.comp_ms; lm += e.timing.lm_ms; by += e.timing.bytes_read; at += e.timing.attn_ms;
        println!("T {tok}");
    }
    let tot: f64 = ms.iter().sum();
    let late: f64 = ms[ms.len() / 2..].iter().sum::<f64>();
    let late_tok_s = (ms.len() - ms.len() / 2) as f64 * 1e3 / late.max(1e-9);
    ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("S prompt={np} prefill_ms={pms:.0} prefill_tok_s={:.2} tok_s={:.3} ms_tok={:.1} p50_ms={:.1} stall_pct={:.0} read_MBps={:.0} attn_pct={:.1} streamed_MB_tok={:.0}",
        np as f64 * 1e3 / pms, nt as f64 * 1e3 / tot, tot / nt as f64, ms[ms.len() / 2], 100.0 * w / tot, if r > 0.0 { by as f64 / 1e3 / r } else { 0.0 }, 100.0 * at / tot, by as f64 / 1e6 / nt as f64);
    println!("D comp_ms_tok={:.1} lm_ms_tok={:.1} wait_ms_tok={:.1} second_half_tok_s={late_tok_s:.3}", cm / nt as f64, lm / nt as f64, w / nt as f64);
    if let Some(d) = e.offload_describe() {
        println!("O {d}");
    }
    if let Some(l) = tiers_line(&e) { println!("{l}"); }
    if let Some((pi, pu)) = e.prefetch_stats().filter(|_| e.opt.prefetch > 0) {
        println!("P prefetch={} issued={pi} used={pu} ({:.0}% of prefetches used)", e.opt.prefetch, 100.0 * pu as f64 / pi.max(1) as f64);
    }
    Ok(())
}

/// `cube adapt <checkpoint> [--gate] [--pack VAULT]`: which engine or architecture file runs a checkpoint, what the
/// file misses; the parity gate with the checkpoint's own config; packing with the file.
fn adapt(a: &[String]) -> Result<()> {
    let p = cube_core::paths::Paths::discover();
    let ck = std::path::PathBuf::from(a.get(2).context(USAGE)?);
    let r = cube_core::adapter::report(&p, &ck)?;
    for l in r.lines() {
        println!("{l}");
    }
    if r.native.is_some() {
        return Ok(());
    }
    let af = r.arch.as_ref().and_then(|_| cube_core::adapter::for_model_type(&p, &r.model_type));
    if a.iter().any(|x| x == "--gate") {
        let af = af.as_ref().context("no architecture file to gate")?;
        let pass = cube_core::adapter::run_gate(&p, af, &r.model_type, Some(&ck.join("config.json")), &mut |s| println!("{s}"))?;
        anyhow::ensure!(pass, "parity gate FAILED: the architecture file does not reproduce transformers for this config");
    }
    if let Some(i) = a.iter().position(|x| x == "--pack") {
        let out = a.get(i + 1).context("--pack needs a vault folder")?;
        anyhow::ensure!(r.can_pack(), "the architecture file does not cover this checkpoint (see above)");
        let af = af.context("no architecture file")?;
        let t0 = Instant::now();
        let rep = cube_pack::pack_with_arch(&ck, std::path::Path::new(out), &cube_pack::Options::default(), &af.path, &|s: &str| eprint!("\r{s}      "))?;
        eprintln!();
        println!("packed {:?} with {}: {} streams, raw {:.1} MB -> {:.1} MB ({:.4}), lossy={}, {:.1}s", rep.arch, af.arch.name, rep.streams, rep.raw as f64 / 1e6, rep.stored as f64 / 1e6, rep.stored as f64 / rep.raw.max(1) as f64, rep.lossy, t0.elapsed().as_secs_f64());
    }
    Ok(())
}

fn chat(a: &[String]) -> Result<()> {
    use cube_core::{paths, session::{Event, Session}, tools::Tools};
    let p = paths::Paths::discover();
    p.ensure_dirs();
    let mut cfg = paths::Config::load(&p);
    let vault = a.get(2).context(USAGE)?;
    cfg.set("vault", serde_json::json!(cube_core::paths::canon(std::path::Path::new(vault)).to_string_lossy().into_owned()));
    let mut prompt: Option<String> = None;
    let mut count = false; // --count: print the prompt's token count (system, tools, history) and exit before generating
    let mut use_file: Option<Option<std::path::PathBuf>> = None;
    let mut i = 3;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--prompt" => { prompt = Some(v); i += 1; }
            "--tools" => { cfg.set("enabled_plugins", serde_json::json!(v.split(',').filter(|x| !x.is_empty()).collect::<Vec<_>>())); i += 1; }
            "--think" => cfg.set("think", serde_json::json!(true)),
            "--no-think" => cfg.set("think", serde_json::json!(false)),
            "--greedy" => cfg.set("greedy", serde_json::json!(true)),
            "--max-new" => { cfg.set("max_new", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--ctx" => { cfg.set("ctx", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--seed" => { cfg.set("seed", serde_json::json!(v.parse::<u64>()?)); i += 1; }
            "--mode" => { cfg.set("mode", serde_json::json!(v)); i += 1; }
            "--threads" => { cfg.set("threads", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--system" => { cfg.set("system", serde_json::json!(v)); i += 1; }
            "--draft" => { cfg.set("draft", serde_json::json!(v)); i += 1; }
            "--k" => { cfg.set("k", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--patch" => { cfg.set("patch", serde_json::json!(v)); i += 1; }
            "--prefill-batch" => { cfg.set("prefill_batch", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--count" => count = true,
            "--kv-cache-mb" => { cfg.set("kv_cache_mb", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--tool-rounds" => { cfg.set("max_tool_rounds", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--gpu-hold" => { cfg.set("gpu_hold", serde_json::json!(v)); i += 1; }
            "--route-probe" => cfg.set("route_probe", serde_json::json!(true)),
            "--expert-read-threads" => { cfg.set("expert_read_threads", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--no-overlap" => cfg.set("no_expert_overlap", serde_json::json!(true)),
            "--no-hot" => cfg.set("no_hot", serde_json::json!(true)),
            "--expert-use" => {
                // add this run's per-expert uses / disk reads to FILE (default data/expert_use/<vault>.json)
                use_file = Some(a.get(i + 1).filter(|x| !x.starts_with("--")).map(std::path::PathBuf::from));
                if matches!(use_file, Some(Some(_))) { i += 1; }
            }
            x => bail!("unknown option {x}"),
        }
        i += 1;
    }
    let th = cfg.i64("threads");
    if th > 0 { rayon::ThreadPoolBuilder::new().num_threads(th as usize).build_global().ok(); }
    let t0 = Instant::now();
    let mut s = Session::open(&p, &cfg)?;
    eprintln!("{}\nloaded in {:.1}s - {}", s.banner, t0.elapsed().as_secs_f64(), s.how);
    let tools = Tools::load(&p, &cfg.str("python"));
    if let Some(d) = p.artifacts().parent() {
        cube_core::runners::seed(&d.join("artifact_types"));
    }
    // the command line has no one to ask: "ask" behaves like "off" here
    *tools.artifacts.policy.lock().unwrap() = cube_core::tools::artifact::RunPolicy {
        model: cfg.str("artifact_run_by_model"),
        sandbox: cfg.bool("artifact_sandbox"),
    };
    let enabled = cfg.enabled_plugins();
    let mut history: Vec<serde_json::Value> = Vec::new();
    let lines: Vec<String> = match &prompt { Some(x) => vec![x.clone()], None => std::io::stdin().lines().map_while(|l| l.ok()).collect() };
    for user in lines {
        if user.trim().is_empty() { continue; }
        history.push(serde_json::json!({"role": "user", "content": user}));
        let on = |e: Event| match e {
            Event::Thinking(t) => eprint!("\x1b[2m{t}\x1b[0m"),
            Event::Assistant(t) => print!("{t}"),
            Event::AssistantNext => println!(),
            Event::Tool(t) => eprint!("\x1b[33m{t}\x1b[0m"),
            Event::Act(j) => {
                if j["ev"] == "prefill" {
                    eprintln!("\n[round: prompt {} tokens, {} read in {:.1} s; {:.3} tok/s decode{}{}]", j["tokens"], j["new"], j["s"].as_f64().unwrap_or(0.0), j["tok_s"].as_f64().unwrap_or(0.0), j["cache"].as_str().map(|c| format!("; {c}")).unwrap_or_default(), j["experts"].as_str().map(|c| format!("; {c}")).unwrap_or_default() + &j["io"].as_str().map(|c| format!("; {c}")).unwrap_or_default());
                    if let Some(r) = j["routes"].as_str() {
                        eprintln!("[{r}]");
                    }
                }
                if j["ev"] == "prompt" {
                    eprintln!("[prompt {} tokens]", j["tokens"]);
                    if count {
                        println!("PROMPT {} tokens", j["tokens"]);
                        std::process::exit(0);
                    }
                }
            }
        };
        use std::io::Write;
        let (new, stats) = s.reply(&p, &history, &cfg.str("system"), &tools, &enabled, cfg.i64("max_tool_rounds").max(0) as usize, &mut |e| { on(e); let _ = std::io::stdout().flush(); }, &|| false)?;
        println!("\n[{stats}]");
        history.extend(new);
    }
    if let Some(f) = use_file {
        let c = s.eng.expert_use().context("--expert-use: not a mixture-of-experts model")?;
        let f = f.unwrap_or_else(|| cube_engine::hot::counts_path(&p.data, &s.vault_path));
        let all = c.merge_into(&f, &s.name)?;
        eprintln!("[expert use: this run {} uses / {} disk reads added to {} (now {} / {})]", c.uses.iter().sum::<u64>(), c.reads.iter().sum::<u64>(), f.display(), all.uses.iter().sum::<u64>(), all.reads.iter().sum::<u64>());
    }
    Ok(())
}

fn hot_experts(a: &[String]) -> Result<()> {
    use cube_engine::hot;
    let vdir = std::path::PathBuf::from(a.get(2).context(USAGE)?);
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let p = cube_core::paths::Paths::discover();
    let v = Vault::open(&vdir)?;
    let m = v.meta().clone();
    let mo = m.moe.clone().context("not a mixture-of-experts model")?;
    let n = mo.n_experts_total(m.layers);
    let cf = arg("--counts").map(std::path::PathBuf::from).unwrap_or_else(|| hot::counts_path(&p.data, &vdir));
    let c = hot::Counts::load(&cf, n).with_context(|| format!("no use counts: run cube chat ... --expert-use first ({})", cf.display()))?;
    let gb: f64 = arg("--gb").map(|x| x.parse()).transpose()?.unwrap_or(5.0);
    let mut by = arg("--by").unwrap_or_else(|| "reads".into());
    anyhow::ensure!(by == "reads" || by == "uses" || by == "auto", "--by reads|uses|auto");
    let out = hot::dir_for(&p.data, &vdir);
    println!("{}: {n} experts; counts {}: {} uses, {} disk reads", vdir.display(), cf.display(), c.uses.iter().sum::<u64>(), c.reads.iter().sum::<u64>());
    if let Some(f) = arg("--cover") {
        let held = hot::Counts::load(std::path::Path::new(&f), n)?;
        for b in ["reads", "uses"] {
            let ch = hot::choose(&v, &m, &c, b, (gb * 1e9) as u64)?;
            println!("ranked by {b}: {} experts in {gb} GB would serve {:.1}% of the {} disk reads in {f}", ch.len(), 100.0 * hot::cover(&ch, &held), held.reads.iter().sum::<u64>());
        }
        return Ok(());
    }
    // keep 2 GB free on the drive (an existing file is replaced, so its size counts as free)
    let old = std::fs::metadata(out.join("hot.bin")).map(|x| x.len()).unwrap_or(0);
    std::fs::create_dir_all(&out)?;
    let free = cube_core::storage::free_bytes(&out) + old;
    let budget = ((gb * 1e9) as u64).min(free.saturating_sub(2_000_000_000));
    anyhow::ensure!(budget > 0, "{} has {:.1} GB free: not enough to keep 2 GB free", out.display(), free as f64 / 1e9);
    if by == "auto" {
        let f = arg("--held").context("--by auto needs --held FILE (use counts of a run left out of --counts)")?;
        let held = hot::Counts::load(std::path::Path::new(&f), n)?;
        let cv = |b: &str| -> Result<f64> { Ok(hot::cover(&hot::choose(&v, &m, &c, b, budget)?, &held)) };
        let (r, u) = (cv("reads")?, cv("uses")?);
        by = if u > r { "uses".into() } else { "reads".into() };
        println!("held-out {f}: ranked by reads serves {:.1}%, by uses {:.1}% of its disk reads: by {by}", 100.0 * r, 100.0 * u);
    }
    let ch = hot::choose(&v, &m, &c, &by, budget)?;
    println!("copying {} experts ranked by {by} ({:.2} GB of {:.2} GB allowed) to {}", ch.len(), ch.iter().map(|&i| v.stream(mo.expert_stream0 + i).padded).sum::<u64>() as f64 / 1e9, budget as f64 / 1e9, out.display());
    let t0 = Instant::now();
    let bytes = hot::build(&v, &m, &ch, &out, |k, t| {
        if k % 50 == 0 || k == t {
            eprint!("\r  {k}/{t} copied and checked ({:.0} s)   ", t0.elapsed().as_secs_f64());
        }
    })?;
    eprintln!();
    let h = hot::HotFile::open(&out, &v, &m)?;
    println!("{} ({:.2} GB written, every copy checked against the vault's hash before writing and read back after; reads are checked again in use, {:.0} s)", h.describe(), bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
    Ok(())
}

fn gpu_check(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context(USAGE)?;
    let arg = |k: &str, d: usize| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(d);
    let (ctx, ntok) = (arg("--ctx", 512), arg("--tokens", 32));
    match cube_gpu::gpu() {
        Some(g) => println!("GPU: {} (compute {}.{}), VRAM free {:.2} GB", g.name, g.cc.0, g.cc.1, cube_gpu::vram().map_or(0.0, |v| v.0 as f64 / 1e9)),
        // --dev-experts-cpu: the MoE check with the host stand-in tier runs without a GPU
        None if a.iter().any(|x| x == "--dev-experts-cpu") => println!("no GPU: host stand-in expert tier"),
        None => bail!("no CUDA device found (NVIDIA driver not loaded)"),
    }
    let v = Vault::open(vdir)?;
    let m = v.meta().clone();
    let half = arg("--layers", m.layers / 2).max(1);
    println!("model: {:?} {} layers, codec {:?}; VRAM needed whole {:.2} GB, {half} layers {:.2} GB", m.arch, m.layers, m.codec,
        cube_gpu::vram_needed(&v, ctx, None) as f64 / 1e9, cube_gpu::vram_needed(&v, ctx, Some(half)) as f64 / 1e9);
    let prompt: Vec<u32> = (0..24u32).map(|i| (1000 + 7919 * i) % m.vocab as u32).collect();
    let o = cube_engine::Options { ctx, ..Default::default() };
    let t = Instant::now();
    let mut cpu = cube_engine::Engine::open(Vault::open(vdir)?, o.clone())?;
    let pt = cli_patches(a, &cpu.m.clone())?;
    if let Some(p) = &pt {
        cpu.attach_patches(p.clone());
    }
    let t_open = t.elapsed().as_secs_f64();
    let cmp = |x: &[f32], y: &[f32]| -> (f64, f64, bool) {
        let (mut d2, mut n2, mut mx) = (0f64, 0f64, 0f64);
        for (p, q) in x.iter().zip(y) {
            let d = (*p as f64 - *q as f64).abs();
            d2 += d * d;
            n2 += (*p as f64) * (*p as f64);
            mx = mx.max(d);
        }
        ((d2 / n2.max(1e-30)).sqrt(), mx, cube_engine::sample::argmax(x) == cube_engine::sample::argmax(y))
    };
    if m.moe.is_some() {
        return gpu_check_experts(a, vdir, &prompt, o, ntok, cpu, &cmp);
    }
    let free = cube_gpu::vram().map_or(0, |v| v.0 as u64);
    let whole = cube_gpu::vram_needed(&v, ctx, None) + 300_000_000 < free;
    let mut ok = true;
    let oc: Vec<u32>;
    let gen = |b: &mut dyn Backend| -> Result<(Vec<u32>, f64)> {
        b.reset();
        let (out, _, st) = cube_engine::backend::generate(b, &prompt, ntok, 0.0, 1.0, 1, 1, &[], &mut |_| false)?;
        Ok((out, st.tok_s))
    };
    if whole {
        let t = Instant::now();
        let mut gpu = cube_gpu::GpuDense::open(&v, ctx, None)?;
        if let Some(p) = &pt {
            gpu.attach_patches(p)?;
        }
        println!("opened: CPU {t_open:.1}s, GPU {:.1}s ({:.0} MB VRAM)", t.elapsed().as_secs_f64(), gpu.vram_bytes() as f64 / 1e6);
        // 1. prompt logits + per-layer hidden states
        cpu.forward(&prompt, 1, true)?;
        Backend::forward(&mut gpu, &prompt, 1, true)?;
        let (rl, mx, am) = cmp(&cpu.logits, gpu.logits());
        println!("prompt logits: relL2 {rl:.2e}  maxabs {mx:.2e}  argmax {}", if am { "same" } else { "DIFFERENT" });
        ok &= rl < 1e-3 && am;
        if let (Some(hc), Some(hg)) = (cpu.dump_hidden.as_ref(), gpu.dump_hidden()) {
            let hid = m.hidden;
            let worst = (0..m.layers).map(|l| cmp(&hc[l * hid..(l + 1) * hid], &hg[l * hid..(l + 1) * hid]).0).fold(0f64, f64::max);
            println!("hidden states, worst layer relL2 {worst:.2e}");
            ok &= worst < 1e-3;
        }
        // 2. greedy continuation
        let (c, sc) = gen(&mut cpu)?;
        let (og, sg) = gen(&mut gpu)?;
        let same = c.iter().zip(&og).take_while(|(a, b)| a == b).count();
        println!("greedy {ntok} tokens: {same} identical before the first difference; CPU {sc:.2} tok/s, GPU {sg:.2} tok/s");
        ok &= same >= ntok.min(8);
        oc = c;
    } else {
        println!("the whole model does not fit in free VRAM ({:.2} GB): GPU-resident check skipped, split mode only", free as f64 / 1e9);
        let (c, sc) = gen(&mut cpu)?;
        println!("CPU greedy {ntok} tokens: {sc:.2} tok/s");
        oc = c;
    }
    // 3. split mode
    let mut sp = cube_engine::Engine::open(Vault::open(vdir)?, o)?;
    let mut spg = cube_gpu::GpuDense::open(&v, ctx, Some(half))?;
    if let Some(p) = &pt {
        sp.attach_patches(p.clone());
        spg.attach_patches(p)?;
    }
    sp.attach_prefix(Box::new(spg));
    let (os, ss) = gen(&mut sp)?;
    let same2 = oc.iter().zip(&os).take_while(|(a, b)| a == b).count();
    cpu.reset();
    sp.reset();
    cpu.forward(&prompt, 1, false)?;
    sp.forward(&prompt, 1, false)?;
    let (rl2, _, am2) = cmp(&cpu.logits, &sp.logits);
    println!("split ({half} layers on GPU): logits relL2 {rl2:.2e} argmax {}, greedy {same2}/{ntok} identical, {ss:.2} tok/s", if am2 { "same" } else { "DIFFERENT" });
    ok &= rl2 < 1e-3 && am2;
    println!("GPU CHECK {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        bail!("GPU results differ from the CPU engine");
    }
    Ok(())
}

/// gpt-oss: the CPU engine alone against CPU + a VRAM expert tier with a tiny RAM cache, so nearly every expert is computed on the GPU.
fn gpu_check_experts(a: &[String], vdir: &str, prompt: &[u32], o: cube_engine::Options, ntok: usize, mut cpu: cube_engine::Engine, cmp: &dyn Fn(&[f32], &[f32]) -> (f64, f64, bool)) -> Result<()> {
    use cube_engine::Backend;
    let mut ok = true;
    // RAM cache: top_k slots only (a 1-byte budget rounds up to the minimum), so experts are evicted into the device tier
    let mut t = cube_engine::Engine::open(Vault::open(vdir)?, cube_engine::Options { expert_cache_mb: 1e-6, ..o })?;
    if let Some(p) = cli_patches(a, &t.m.clone())? {
        t.attach_patches(p);
    }
    let desc = match attach_dev_experts(a, &mut t)? {
        Some(d) => d,
        None => cube_gpu::attach_moe_tiers(&mut t, !a.iter().any(|x| x == "--cpu-head"), 600_000_000, None)?,
    };
    println!("expert tier: {desc}; RAM cache forced to top_k slots so evicted experts run from the device tier");
    // pass 1 fills the tiers, pass 2 runs (mostly) from the device tier
    for pass in 1..=2 {
        cpu.reset();
        t.reset();
        cpu.forward(prompt, 1, false)?;
        t.forward(prompt, 1, false)?;
        let (rl, mx, am) = cmp(&cpu.logits, &t.logits);
        println!("pass {pass} prompt logits: relL2 {rl:.2e} maxabs {mx:.2e} argmax {}  {}", if am { "same" } else { "DIFFERENT" }, tiers_line(&t).unwrap_or_default());
        ok &= rl < 1e-3 && am;
    }
    let gen = |b: &mut dyn cube_engine::Backend| -> Result<(Vec<u32>, f64)> {
        b.reset();
        let (out, _, st) = cube_engine::backend::generate(b, prompt, ntok, 0.0, 1.0, 1, 1, &[], &mut |_| false)?;
        Ok((out, st.tok_s))
    };
    let (c, sc) = gen(&mut cpu)?;
    let (g, sg) = gen(&mut t)?;
    let same = c.iter().zip(&g).take_while(|(x, y)| x == y).count();
    println!("greedy {ntok} tokens: {same} identical before the first difference; CPU {sc:.2} tok/s, tiered {sg:.2} tok/s");
    println!("{}", tiers_line(&t).unwrap_or_default());
    ok &= same >= ntok.min(8);
    if t.expert_tiers().map_or(0, |x| x.1) == 0 {
        println!("the device tier computed no expert: this run does not test it");
        ok = false;
    }
    println!("GPU CHECK {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        bail!("device-tier results differ from the CPU engine");
    }
    Ok(())
}

const CHAT_BENCH: [&str; 6] = [
    "In two sentences, explain what a compiler does.",
    "Write a Python function that reverses a string.",
    "What were the main causes of the First World War?",
    "Give me a recipe for a simple tomato soup.",
    "Explain the difference between TCP and UDP to a beginner.",
    "Write a short poem about autumn rain.",
];

/// chat-bench <vault> [--mode auto|cpu|gpu|split] [--rounds N] [--max-new N] [--threads N]: real chat replies in one session
/// (the app's engine choice and RAM budget), tok/s per reply and the expert tiers' hits - warm-cache speed on real text.
fn chat_bench(a: &[String]) -> Result<()> {
    use cube_core::{paths, session::Session, tools::Tools};
    let p = paths::Paths::discover();
    p.ensure_dirs();
    let mut cfg = paths::Config::load(&p);
    let vault = a.get(2).context(USAGE)?;
    cfg.set("vault", serde_json::json!(cube_core::paths::canon(std::path::Path::new(vault)).to_string_lossy().into_owned()));
    cfg.set("greedy", serde_json::json!(true));
    cfg.set("think", serde_json::json!(false));
    cfg.set("max_new", serde_json::json!(128));
    let mut rounds = 2usize;
    let mut i = 3;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--mode" => cfg.set("mode", serde_json::json!(v)),
            "--rounds" => rounds = v.parse()?,
            "--max-new" => cfg.set("max_new", serde_json::json!(v.parse::<i64>()?)),
            "--threads" => cfg.set("threads", serde_json::json!(v.parse::<i64>()?)),
            "--cpu-head" => {
                cfg.set("cpu_head", serde_json::json!(true));
                i += 1;
                continue;
            }
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let t0 = Instant::now();
    let mut s = Session::open(&p, &cfg)?;
    println!("CHAT-BENCH {} mode={} open_s={:.1}\n  {}", s.name, cfg.str("mode"), t0.elapsed().as_secs_f64(), s.how);
    let tools = Tools { list: Vec::new(), artifacts: std::sync::Arc::new(cube_core::tools::artifact::Artifacts::new(p.artifacts())) };
    let mut per_round = Vec::new();
    for r in 1..=rounds {
        let mut sp = Vec::new();
        for pr in CHAT_BENCH {
            let (_, st) = s.reply(&p, &[serde_json::json!({"role": "user", "content": pr})], "", &tools, &[], 0, &mut |_| {}, &|| false)?;
            let x = st.split(" tok/s").next().and_then(|x| x.rsplit(' ').next()).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            sp.push(x);
            println!("round {r}: {x:6.3} tok/s  {:<60}  {}", pr, tiers_line(s.eng.as_ref()).unwrap_or_default());
        }
        let avg = sp.iter().sum::<f64>() / sp.len() as f64;
        println!("round {r} average {avg:.3} tok/s");
        per_round.push(avg);
    }
    println!("RESULT {}", per_round.iter().enumerate().map(|(i, x)| format!("round{}={x:.3}", i + 1)).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn gate(a: &[String]) -> Result<()> {
    let rv = a.get(2).context(USAGE)?;
    // gate options; vault paths (not starting with --) are the levels; everything else goes to the engine
    let (mut tokens, mut chunk, mut text, mut write) = (1024usize, 256usize, None, false);
    let mut levels: Vec<String> = Vec::new();
    let mut rest: Vec<String> = a[..3].to_vec();
    let mut i = 3;
    let takes_value = ["--ctx", "--threads", "--batch", "--resident-mb", "--expert-mb", "--log", "--io-threads", "--io-chunk", "--io-ahead", "--expert-read-threads"];
    while i < a.len() {
        match a[i].as_str() {
            "--tokens" => { tokens = a.get(i + 1).context("--tokens N")?.parse()?; i += 1; }
            "--chunk" => { chunk = a.get(i + 1).context("--chunk N")?.parse()?; i += 1; }
            "--text" => { text = Some(a.get(i + 1).context("--text FILE")?.clone()); i += 1; }
            "--write" => write = true,
            x if !x.starts_with("--") => levels.push(x.to_string()),
            x => {
                rest.push(x.to_string());
                if takes_value.contains(&x) {
                    rest.push(a.get(i + 1).with_context(|| format!("{x} needs a value"))?.clone());
                    i += 1;
                }
            }
        }
        i += 1;
    }
    anyhow::ensure!(!levels.is_empty(), "cube gate <lossless vault> <level vault> [<level vault> ...]");
    let mut ex = Vec::new();
    let (mut o, threads, _) = engine_opts(&rest, 3, &mut ex)?;
    if o.resident_mb == 0.0 {
        o.resident_mb = -1.0; // auto, measured as each engine opens
    }
    let t0 = Instant::now();
    let g = cube_core::gate::GateOpts { tokens, chunk, engine: o, text_file: text };
    let lp: Vec<&std::path::Path> = levels.iter().map(std::path::Path::new).collect();
    let ps = cube_core::gate::run(std::path::Path::new(rv), &lp, &g, &|s: &str| eprint!("\r{s}      "))?;
    eprintln!();
    for (l, p) in levels.iter().zip(&ps) {
        println!("GATE {} {}", Vault::open(l)?.meta().level.clone().unwrap_or_default(), cube_core::gate::describe(p));
        if write {
            cube_core::gate::write(std::path::Path::new(l), p)?;
            println!("     certificate written to {}", std::path::Path::new(l).join(cube_vault::MANIFEST).display());
        }
    }
    println!("time {:.1}s, threads {threads}", t0.elapsed().as_secs_f64());
    Ok(())
}

fn draftcheck(a: &[String]) -> Result<()> {
    let rv = a.get(2).context(USAGE)?;
    let (mut tokens, mut chunk, mut text) = (512usize, 256usize, None);
    let mut drafts: Vec<String> = Vec::new();
    let mut rest: Vec<String> = a[..3].to_vec();
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--tokens" => { tokens = a.get(i + 1).context("--tokens N")?.parse()?; i += 1; }
            "--chunk" => { chunk = a.get(i + 1).context("--chunk N")?.parse()?; i += 1; }
            "--text" => { text = Some(a.get(i + 1).context("--text FILE")?.clone()); i += 1; }
            x if !x.starts_with("--") => drafts.push(x.to_string()),
            x => rest.push(x.to_string()),
        }
        i += 1;
    }
    anyhow::ensure!(!drafts.is_empty(), "cube draftcheck <target vault> <draft vault> [<draft vault> ...]");
    let mut ex = Vec::new();
    let (mut o, threads, _) = engine_opts(&rest, 3, &mut ex)?;
    if o.resident_mb == 0.0 {
        o.resident_mb = -1.0;
    }
    let t0 = Instant::now();
    let g = cube_core::gate::GateOpts { tokens, chunk, engine: o, text_file: text };
    let dp: Vec<&std::path::Path> = drafts.iter().map(std::path::Path::new).collect();
    let r = cube_core::gate::agreement(std::path::Path::new(rv), &dp, &g, &|s: &str| eprint!("\r{s}      "))?;
    eprintln!();
    for x in &r {
        let a1 = x.top[0];
        println!(
            "DRAFT {}: target's next token in the draft's top1 {:.1}%  top2 {:.1}%  top3 {:.1}%  top4 {:.1}%  (mean KL {:.3} nats, {} tokens); chain estimate: k=4 {:.2}, k=8 {:.2} tokens per target pass",
            x.name, 100.0 * a1, 100.0 * x.top[1], 100.0 * x.top[2], 100.0 * x.top[3], x.mean_kl, x.tokens,
            cube_core::gate::chain_tokens(a1, 4), cube_core::gate::chain_tokens(a1, 8)
        );
    }
    println!("time {:.1}s, threads {threads}", t0.elapsed().as_secs_f64());
    Ok(())
}

/// `cube kvcheck <vault>`: save_kv / load_kv round trip on the engine's own path.
fn kvcheck(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context(USAGE)?;
    let mut ex = Vec::new();
    let (o, _, _) = engine_opts(a, 3, &mut ex)?;
    let o = cube_engine::Options { ctx: 256, ..o };
    let open = || -> Result<cube_engine::Engine> {
        let mut e = cube_engine::Engine::open(Vault::open(vdir)?, o.clone())?;
        if let Some(d) = attach_offload(a, &mut e)? {
            println!("{d}");
        }
        Ok(e)
    };
    let mut one = open()?;
    let v = one.m.vocab;
    let toks: Vec<u32> = (0..40u32).map(|i| (1000 + 7919 * i) % v as u32).collect();
    one.forward(&toks, 2, false)?;
    let file = std::env::temp_dir().join(format!("cube_kvcheck_{}.ckv", std::process::id()));
    let mut first = open()?;
    first.forward(&toks[..30], 0, false)?;
    Backend::save_kv(&first, &file, &toks[..30])?;
    let mb = std::fs::metadata(&file)?.len() as f64 / 1e6;
    let mut second = open()?;
    Backend::load_kv(&mut second, &file, &toks[..30])?;
    anyhow::ensure!(second.pos == 30, "position after load {}", second.pos);
    second.forward(&toks[30..], 2, false)?;
    let same = (0..10).filter(|&t| one.all_logits[(30 + t) * v..(31 + t) * v].iter().zip(&second.all_logits[t * v..(t + 1) * v]).all(|(x, y)| x.to_bits() == y.to_bits())).count();
    println!("saved 30 tokens ({mb:.1} MB, tag {}), loaded into a new engine, 10 more: {same}/10 positions bit-identical to one 40-token pass", Backend::kv_tag(&second).unwrap_or_default());
    let mut wrong = toks[..30].to_vec();
    wrong[7] ^= 1;
    let refused = Backend::load_kv(&mut open()?, &file, &wrong).is_err();
    println!("other tokens: {}", if refused { "refused" } else { "ACCEPTED (wrong)" });
    let _ = std::fs::remove_file(&file);
    let ok = same == 10 && refused;
    println!("KV CHECK {}", if ok { "PASS" } else { "FAIL" });
    anyhow::ensure!(ok, "kv check failed");
    Ok(())
}

/// `cube offloadcheck <vault>`: the CPU engine vs the same engine with its dense matrix products offloaded (GPU, or the
/// host stand-in with --host-offload): logits over a 24-token prompt (relL2 per position), 24 greedy tokens, pass times.
fn offloadcheck(a: &[String]) -> Result<()> {
    let vdir = a.get(2).context(USAGE)?;
    let mut ex = Vec::new();
    let (o, _, _) = engine_opts(a, 3, &mut ex)?;
    let o = cube_engine::Options { ctx: 512, ..o };
    let mut cpu = cube_engine::Engine::open(Vault::open(vdir)?, o.clone())?;
    let mut off = cube_engine::Engine::open(Vault::open(vdir)?, o)?;
    let mut args = a.to_vec();
    if !args.iter().any(|x| x == "--host-offload") {
        args.push("--gpu-offload".into());
    }
    let what = attach_offload(&args, &mut off)?.unwrap_or_default();
    println!("{what}");
    let v = cpu.m.vocab;
    let prompt: Vec<u32> = (0..24u32).map(|i| (1000 + 7919 * i) % v as u32).collect();
    let mut worst = 0f64;
    let mut times = [0f64; 2];
    for (i, e) in [&mut cpu, &mut off].into_iter().enumerate() {
        let t0 = Instant::now();
        e.forward(&prompt, 2, false)?;
        times[i] = t0.elapsed().as_secs_f64();
    }
    for t in 0..prompt.len() {
        let (x, y) = (&cpu.all_logits[t * v..(t + 1) * v], &off.all_logits[t * v..(t + 1) * v]);
        let d: f64 = x.iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        let n: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        worst = worst.max(d / n.max(1e-30));
    }
    let same_top = (0..prompt.len()).filter(|&t| cube_engine::sample::argmax(&cpu.all_logits[t * v..(t + 1) * v]) == cube_engine::sample::argmax(&off.all_logits[t * v..(t + 1) * v])).count();
    println!("prompt pass (24 tokens): CPU {:.2} s, offload {:.2} s; logits worst relL2 {worst:.2e}; top token same at {same_top}/24 positions", times[0], times[1]);
    let mut outs = Vec::new();
    for e in [&mut cpu, &mut off] {
        cube_engine::Backend::reset(e);
        let t0 = Instant::now();
        let (o, _, st) = cube_engine::backend::generate(e, &prompt, 24, 0.0, 1.0, 1, 1, &[], &mut |_| false)?;
        println!("  greedy 24 tokens in {:.1} s ({:.2} tok/s decode)", t0.elapsed().as_secs_f64(), st.tok_s);
        outs.push(o);
    }
    let same = outs[0].iter().zip(&outs[1]).take_while(|(a, b)| a == b).count();
    println!("greedy tokens identical: {same}/{}", outs[0].len());
    if let Some(d) = off.offload_describe() {
        println!("offload: {d}");
    }
    let host = a.iter().any(|x| x == "--host-offload");
    let mut ok = if host { worst == 0.0 && same == outs[0].len() } else { worst < 1e-4 };
    if a.iter().any(|x| x == "--hold") {
        // held layers: the same offload without them must give the same bits, and the held engine must read less
        let o2 = cube_engine::Options { ctx: 512, ..engine_opts(a, 3, &mut Vec::new())?.0 };
        let mut plain = cube_engine::Engine::open(Vault::open(vdir)?, o2)?;
        let mut a2: Vec<String> = Vec::new();
        let mut it = args.iter();
        while let Some(x) = it.next() {
            if x == "--hold" {
                it.next();
            } else {
                a2.push(x.clone());
            }
        }
        attach_offload(&a2, &mut plain)?;
        cube_engine::Backend::reset(&mut off);
        let mut got = Vec::new();
        let mut read = Vec::new();
        for e in [&mut plain, &mut off] {
            e.forward(&prompt, 2, false)?;
            let pl = e.all_logits[..prompt.len() * v].to_vec();
            cube_engine::Backend::reset(e);
            let (o, _, st) = cube_engine::backend::generate(e, &prompt, 24, 0.0, 1.0, 1, 1, &[], &mut |_| false)?;
            read.push((st.streamed_mb_tok, st.tok_s, e.device_bytes(), e.pinned_bytes()));
            got.push((pl, o));
        }
        let exact = got[0].0 == got[1].0 && got[0].1 == got[1].1;
        for (name, (b, tps, dev, pin)) in ["offload", "offload + held layers"].iter().zip(&read) {
            println!("  {name}: {b:.1} MB read from disk per token, {tps:.2} tok/s; {:.0} MB held on the device, {:.0} MB pinned in RAM", *dev as f64 / 1e6, *pin as f64 / 1e6);
        }
        println!("held layers vs none: prompt logits and greedy tokens {}", if exact { "bit-identical" } else { "DIFFER" });
        if let Some(d) = off.offload_describe() {
            println!("offload: {d}");
        }
        ok = ok && exact && off.device_bytes() > 0 && read[1].0 < read[0].0;
    }
    println!("OFFLOAD CHECK {}", if ok { "PASS" } else { "FAIL" });
    anyhow::ensure!(ok, "offload check failed");
    Ok(())
}

/// `cube treecheck <vault>`: a tree verification pass must give the same logits as plain passes along each branch
/// (bit for bit), and after commit_tree the cache must continue exactly like the plain path.
fn treecheck(a: &[String]) -> Result<()> {
    let vdir = a.get(2).context(USAGE)?;
    let mut ex = Vec::new();
    let (o, _, _) = engine_opts(a, 3, &mut ex)?;
    let o = cube_engine::Options { ctx: 256, ..o };
    let mut e = cube_engine::Engine::open(Vault::open(vdir)?, o)?;
    if let Some(d) = attach_offload(a, &mut e)? {
        println!("{d}");
    }
    let v = e.m.vocab;
    let tk = |i: u32| (1000 + 7919 * i) % v as u32;
    let prompt: Vec<u32> = (0..10).map(tk).collect();
    // tree: 0 root, 1-3 chain, 4 sibling of 1 (depth 1), 5 sibling of 2 (depth 2), 6 child of 5 (depth 3)
    let tok = vec![tk(20), tk(21), tk(22), tk(23), tk(24), tk(25), tk(26)];
    let parent = vec![None, Some(0), Some(1), Some(2), Some(0), Some(1), Some(5)];
    let branches: Vec<Vec<usize>> = vec![vec![0, 1, 2, 3], vec![0, 4], vec![0, 1, 5, 6]];
    e.forward(&prompt, 0, false)?;
    let p0 = e.pos;
    e.forward_tree(&tok, &parent)?;
    anyhow::ensure!(e.pos == p0, "forward_tree moved the position");
    let tl = e.all_logits.clone();
    let mut bad = 0;
    for b in &branches {
        e.set_pos(p0)?;
        let seq: Vec<u32> = b.iter().map(|&i| tok[i]).collect();
        e.forward(&seq, 2, false)?;
        for (j, &i) in b.iter().enumerate() {
            let same = e.all_logits[j * v..(j + 1) * v] == tl[i * v..(i + 1) * v];
            bad += usize::from(!same);
            println!("branch {b:?} node {i}: {}", if same { "identical" } else { "DIFFERENT" });
        }
    }
    // commit branch [0, 1, 5] then one more token; compare with the plain path [0, 1, 5, 6]
    e.set_pos(p0)?;
    e.forward_tree(&tok, &parent)?;
    e.commit_tree(&[0, 1, 5])?;
    e.forward(&[tok[6]], 1, false)?;
    let after = e.logits.clone();
    e.set_pos(p0)?;
    e.forward(&[tok[0], tok[1], tok[5], tok[6]], 1, false)?;
    let same = after == e.logits;
    bad += usize::from(!same);
    println!("commit [0, 1, 5] then token 6: {}", if same { "identical to the plain path" } else { "DIFFERENT" });
    println!("{}", if bad == 0 { "TREE CHECK PASS" } else { "TREE CHECK FAIL" });
    anyhow::ensure!(bad == 0, "tree check failed");
    Ok(())
}
