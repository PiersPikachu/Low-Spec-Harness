//! `cube`: command-line tool for the Rust Cube Harness.

use anyhow::{bail, Context, Result};
use cube_vault::{huff4::Huff4, mxf, rans4::Rans4, stream, Codec, Vault};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const USAGE: &str = "usage:
  cube info <vault>                     model description and streams
  cube pcie [MiB]                       host <-> VRAM copy rates (pinned, pageable, one and two streams) and the PCIe link
  cube foldcheck <vault> --text f.txt [--tokens 128] [--threads 14]
                                        logits with H folded into W_v / b_v / W_o vs the vault's matrices (CPU, f32 KV, KEEL off)
  cube determinism <vault> --text f.txt [--prompt 4096] [--decode 256] [--probe 512] [--modes lm,fast,precise] [--keel 8,3,post;4,3,post] [--cpu] [--kv16] [--slots-mb 0=no cap] [--host-mb 4000] [--lm-chunk 4096] [--vram-mb 5400] [--direct]
                                        rebuild against the engine's own prefill + decode rows: hashes, KEEL code flips, probe KL / top-1
  cube rebuild <vault> [--tokens 4096,32768|none] [--text f.txt] [--check N [--ref f.bin]] [--modes fast,precise] [--repeat] [--kv16] [--kv-dev] [--io-threads 4] [--no-prof]
                                        layer-major prefill of whole prompts on the GPU (gpt-oss), timed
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
  cube chat <vault> [--prompt TEXT] [--tools a,b] [--think|--no-think] [--mode auto|cpu] [--max-new N] [--continues N] [--conv ID] [--fast-reload auto|off] [--ctx N] [--greedy [on|off|auto]] [--seed N] [--draft auto|none|VAULT] [--k N] [--prefill-batch N] [--count] [--tool-rounds N] [--kv-cache-mb N] [--gpu-hold auto|off|N] [--keel auto|off|LK,LV[,S,W][,post]] [--kv-dev auto|on|off] [--route-probe] [--expert-read-threads N] [--no-overlap] [--no-hot] [--expert-use [FILE]]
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
        Some("rebuild") => rebuild_cmd(&a),
        Some("determinism") => determinism_cmd(&a),
        Some("foldcheck") => foldcheck_cmd(&a),
        Some("ledger-check") => ledger_check(&a),
        Some("memory-check") => memory_check(&a),
        Some("pcie") => {
            // host <-> VRAM copy rates with nothing else running: cube pcie [MiB, default 1024]
            let mb = a.get(2).map_or(Ok(1024), |x| x.parse::<usize>())?;
            print!("{}", cube_gpu::pcie_test(mb)?);
            Ok(())
        }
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
        // kept as released (MLX affine, NVFP4, FP8): parsed, never re-encoded
        Some(m) if m == cube_vault::mlxa::MAGIC => "mlxa",
        Some(m) if m == cube_vault::nvf4::MAGIC => "nvf4",
        Some(m) if m == cube_vault::fp8::MAGIC => "fp8",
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
                    "mlxa" => {
                        cube_vault::mlxa::MlxA::parse(b)?;
                    }
                    "nvf4" => {
                        cube_vault::nvf4::Nvf4::parse(b)?.dequant();
                    }
                    "fp8" => {
                        cube_vault::fp8::F8::parse(b)?.dequant();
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
                "quant" | "mlxa" | "nvf4" | "fp8" => b.to_vec(),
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
            "--cpu-head" | "--dev-head-cpu" | "--gpu-offload" | "--host-offload" | "--kv-dev" | "--gpu-lm" => {}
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
            // at least the app's 128 (a larger --batch stands)
            o.batch = o.batch.max(128);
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

/// `cube foldcheck <vault> --text f.txt [--tokens 128] [--threads 14] [--expert-mb 6000]`: logits with H folded into
/// W_v, b_v and W_o (Engine::set_fold_h) against the vault's matrices, on the CPU engine with f32 KV and KEEL off (before
/// any quantization). Per position ||a - b|| / ||a|| over the vocabulary; PASS: max <= 1e-6.
fn foldcheck_cmd(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context(USAGE)?;
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let num = |k: &str, d: usize| -> Result<usize> { Ok(opt(k).map_or(Ok(d), |x| x.parse())?) };
    let (nt, threads) = (num("--tokens", 128)?, num("--threads", 0)?);
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    }
    let v = Vault::open(vdir)?;
    let toks: Vec<u32> = {
        let f = opt("--text").context("--text file needed")?;
        let tk = cube_core::template::Tok::from_vault(&v)?;
        let one = tk.encode(&std::fs::read_to_string(&f).with_context(|| format!("cannot read {f}"))?)?;
        one.iter().copied().cycle().take(nt).collect()
    };
    let o = cube_engine::Options { ctx: nt + 16, kv16: false, resident_mb: 0.0, expert_cache_mb: num("--expert-mb", 6000)? as f64, threads, batch: nt, ..Default::default() };
    let mut e = cube_engine::Engine::open(v, o)?;
    anyhow::ensure!(e.keel.is_none(), "foldcheck: unset CUBE_KEEL (the check is before quantization)");
    let vocab = e.m.vocab;
    // A: the vault's matrices; C: the control (W_v, b_v, W_o as f32 through the folded path's matvec, no H); B: H folded
    let mut run = |e: &mut cube_engine::Engine, mode: u8| -> Result<(Vec<f32>, f64)> {
        Backend::reset(e);
        if mode > 0 {
            println!("{}", e.set_fold(mode)?);
        } else {
            e.set_fold(0)?;
        }
        let t0 = std::time::Instant::now();
        e.forward(&toks, 2, false)?;
        Ok((e.all_logits.clone(), t0.elapsed().as_secs_f64()))
    };
    e.fold_cap = Some(Vec::new());
    let (la, ta) = run(&mut e, 0)?;
    let caps = e.fold_cap.take().unwrap_or_default();
    let (lc, tc) = run(&mut e, 2)?;
    let (lb, tb) = run(&mut e, 1)?;
    // per layer, on the captured inputs of the unfolded run (the last 8 positions)
    let per = e.fold_layer_check(&caps)?;
    let worst = |k: usize| per.iter().enumerate().fold((0usize, 0f64), |b, (l, r)| if r[k] > b.1 { (l, r[k]) } else { b });
    let (fv, fo, cv, co) = (worst(0), worst(1), worst(2), worst(3));
    println!("FOLDCHECK per layer ({} layers, last 8 positions, f64 references): fold V' = W_v' x + b_v' vs H (W_v x + b_v) worst {:.2e} (layer {}) | fold W_o' (H att) vs W_o att worst {:.2e} (layer {}) -> {}", per.len(), fv.1, fv.0, fo.1, fo.0, if fv.1.max(fo.1) <= 1e-6 { "PASS (<= 1e-6)" } else { "FAIL (> 1e-6)" });
    println!("  control (the vault's matrices, same f32 matvec, no H): V worst {:.2e} (layer {}) | O worst {:.2e} (layer {})", cv.1, cv.0, co.1, co.0);
    let cmp = |x: &[f32], y: &[f32]| -> (f64, f64, f64, usize) {
        let (mut worst, mut sum, mut maxabs, mut top) = (0f64, 0f64, 0f64, 0usize);
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        for t in 0..nt {
            let (a, b) = (&x[t * vocab..(t + 1) * vocab], &y[t * vocab..(t + 1) * vocab]);
            let (mut d2, mut n2) = (0f64, 0f64);
            for (p, q) in a.iter().zip(b) {
                let d = (*p as f64) - (*q as f64);
                d2 += d * d;
                n2 += (*p as f64) * (*p as f64);
                maxabs = maxabs.max(d.abs());
            }
            let r = (d2 / n2.max(1e-30)).sqrt();
            worst = worst.max(r);
            sum += r;
            top += (am(a) == am(b)) as usize;
        }
        (worst, sum / nt as f64, maxabs, top)
    };
    let show = |what: &str, r: (f64, f64, f64, usize)| format!("{what}: rel ||a - b|| / ||a|| max {:.2e} mean {:.2e}, max |diff| {:.2e}, top-1 {}/{nt}", r.0, r.1, r.2, r.3);
    let (ac, cb, ab) = (cmp(&la, &lc), cmp(&lc, &lb), cmp(&la, &lb));
    println!("FOLDCHECK {nt} positions, f32 KV, KEEL off (unfolded {ta:.1} s, control {tc:.1} s, folded {tb:.1} s)");
    println!("  {}  (matvec arithmetic alone: the noise floor)", show("vault matrices vs control", ac));
    println!("  {} -> {}", show("control vs H folded (the fold alone)", cb), if cb.0 <= 1e-6 { "PASS (<= 1e-6)" } else { "FAIL (> 1e-6)" });
    println!("  {}", show("vault matrices vs H folded (end to end)", ab));
    Ok(())
}

/// `cube determinism <vault>`: the rebuild against the rows the engine itself wrote. The original cache = a CPU-engine
/// prefill of P prompt tokens + D tokens decoded one at a time (decode-written rows); the ledger = those P + D tokens.
/// Per mode: two rebuilds must hash-match; then the rebuilt rows are compared with the original's (raw, and as KEEL
/// codes under the same frozen means), and K teacher-forced probe tokens are run from both caches (KL, top-1).
fn determinism_cmd(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context(USAGE)?;
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let flag = |k: &str| a.iter().any(|x| x == k);
    let num = |k: &str, d: usize| -> Result<usize> { Ok(opt(k).map_or(Ok(d), |x| x.parse())?) };
    let (np, nd, nk) = (num("--prompt", 4096)?, num("--decode", 256)?, num("--probe", 512)?);
    let threads = num("--threads", 0)?;
    let io_threads = num("--io-threads", 4)?;
    // the original on the device forward (default) or on the CPU engine (--cpu)
    let on_lm = !flag("--cpu");
    let expert_mb = num("--expert-mb", if on_lm { 0 } else { 6000 })?;
    let modes: Vec<String> = match opt("--modes").as_deref() {
        Some("none") => Vec::new(),
        x => x.unwrap_or(if on_lm { "lm,fast" } else { "fast,precise" }).split(',').map(|m| m.trim().to_string()).collect(),
    };
    let specs: Vec<String> = opt("--keel").unwrap_or_else(|| "8,3,post".into()).split(';').map(|x| x.trim().to_string()).collect();
    let cfgs: Vec<cube_engine::keel::KeelCfg> = specs.iter().map(|x| cube_engine::keel::KeelCfg::parse(x).map_err(|e| anyhow::anyhow!("--keel {x}: {e}"))).collect::<Result<_>>()?;
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    }
    let v = Vault::open(vdir)?;
    let text_toks: Vec<u32> = {
        let f = opt("--text").context("--text file needed (prompt and probe tokens)")?;
        let tk = cube_core::template::Tok::from_vault(&v)?;
        let one = tk.encode(&std::fs::read_to_string(&f).with_context(|| format!("cannot read {f}"))?)?;
        anyhow::ensure!(one.len() > 16, "{f}: too few tokens");
        one.iter().copied().cycle().take(np + nk).collect()
    };
    let n = np + nd;
    let ctx = num("--ctx", n + nk + 64)?;
    let o = cube_engine::Options { ctx, kv16: flag("--kv16"), resident_mb: 0.0, expert_cache_mb: expert_mb as f64, threads, batch: np.max(nk), ..Default::default() };
    let mut e = cube_engine::Engine::open(v, o)?;
    let m = e.m.clone();
    let (nl, kvd, vocab) = (m.layers, m.kv_heads * m.head_dim, m.vocab);
    let full: Vec<usize> = (0..nl).filter(|&l| !e.is_sliding_layer(l)).collect();
    print!("{}", cube_gpu::rebuild_kernel_check(&e.vault, 0, 16)?);
    if on_lm {
        // --slots-mb 0 (default): no slot cap - the expert slots fill what is left of --vram-mb (the engine's VRAM budget).
        // With a standalone rebuild mode (fast / precise) in the same process, its own VRAM and pinned buffers come on
        // top of the device forward's: the slots then default to the old 1500 MB cap (17 Dec 2026: 190 slots + the fast
        // rebuild ran out of pinned memory, CUDA_ERROR_OUT_OF_MEMORY on a 408 MB host allocation)
        let standalone = modes.iter().any(|m| m == "fast" || m == "precise");
        let slots_mb = num("--slots-mb", if standalone { 1500 } else { 0 })?;
        if standalone && opt("--slots-mb").is_none() {
            println!("expert slots capped at 1500 MB: the standalone rebuild ({}) shares this process", modes.iter().filter(|m| *m != "lm").cloned().collect::<Vec<_>>().join(", "));
        }
        println!("{}", cube_gpu::attach_lm(&mut e, slots_mb, num("--host-mb", 4000)?, num("--lm-io", 8)?, num("--lm-chunk", 4096)?, num("--vram-mb", 5400)?, flag("--direct"))?);
    }
    let path = if on_lm { "the device forward (GPU, rebuild kernels)" } else { "the CPU engine" };
    let am = |x: &[f32]| x.iter().enumerate().fold(0usize, |b, (i, &y)| if y > x[b] { i } else { b });

    // ---- the original: prefill + decode on the CPU engine
    let t0 = Instant::now();
    e.forward(&text_toks[..np], 1, false)?;
    let tp = t0.elapsed().as_secs_f64();
    if let Some(st) = e.lm_stats() {
        println!("original prefill on the device: {st}");
    }
    if let Some(sc) = e.lm_selfcheck() {
        print!("{sc}");
    }
    let mut ledger: Vec<u32> = text_toks[..np].to_vec();
    let t1 = Instant::now();
    for _ in 0..nd {
        let nx = am(&e.logits) as u32;
        ledger.push(nx);
        e.forward(&[nx], 1, false)?;
    }
    let tdec = t1.elapsed().as_secs_f64();
    if let Some(st) = e.lm_stats() {
        println!("original decode on the device: {st}");
    }
    let orig_last = e.logits.clone();
    let rows_of = |e: &cube_engine::Engine, l: usize| -> (usize, Vec<f32>, Vec<f32>) {
        let lo = n.saturating_sub(e.kv_capacity(l).min(n));
        let (mut k, mut vv) = (vec![0f32; (n - lo) * kvd], vec![0f32; (n - lo) * kvd]);
        e.kv_rows(l, lo, n, &mut k, &mut vv);
        (lo, k, vv)
    };
    let orig_rows: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..nl).map(|l| rows_of(&e, l)).collect();
    // KEEL: rows a "compress after the prompt" would code, [sinks, n - window); means frozen from the original's rows
    let keel_orig: Vec<Vec<(Vec<f32>, Vec<f32>, (Vec<u8>, Vec<u8>))>> = cfgs
        .iter()
        .map(|c| {
            let hi = n.saturating_sub(c.window).max(c.sinks);
            full.iter()
                .map(|&l| {
                    let mu = e.keel_means(l, c.sinks, hi);
                    let codes = e.keel_code_rows(l, c.sinks, hi, c, &mu);
                    (mu.0, mu.1, codes)
                })
                .collect()
        })
        .collect();
    let probe: Vec<u32> = text_toks[np..np + nk].to_vec();
    let t2 = Instant::now();
    e.forward(&probe, 2, false)?;
    let orig_probe = e.all_logits[..nk * vocab].to_vec();
    let tprobe = t2.elapsed().as_secs_f64();
    println!(
        "HARNESS ledger {np} prompt + {nd} decoded = {n} tokens | probe {nk} teacher-forced tokens | original on {path}: prefill {tp:.1} s, decode {tdec:.1} s ({:.3} s/token), probe {tprobe:.1} s",
        tdec / nd.max(1) as f64
    );
    println!("TARGETS bit-identical rebuilds | KEEL adjacent-level code flips <= 0.5% | probe KL <= 1e-4 | probe top-1 >= 99.5%");
    let pf = |ok: bool| if ok { "PASS" } else { "FAIL" };
    let softmax64 = |x: &[f32]| -> Vec<f64> {
        let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let ex: Vec<f64> = x.iter().map(|&a| (a as f64 - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        ex.into_iter().map(|a| a / z).collect()
    };
    let kl = |p: &[f32], q: &[f32]| -> f64 {
        let (a, b) = (softmax64(p), softmax64(q));
        a.iter().zip(&b).map(|(&x, &y)| if x > 0.0 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum::<f64>().max(0.0)
    };
    // rows, KEEL codes and the probe of the cache now in `e` against the original (the probe moves the position)
    let compare = |e: &mut cube_engine::Engine, tag: &str| -> Result<()> {
        // ---- rows against the original: prompt rows (prefill-written) and decoded rows (decode-written)
        let (mut acc_p, mut acc_d) = ([0f64; 4], [0f64; 4]); // K err, K ref, V err, V ref
        let mut worst = (0usize, 0f64);
        for l in 0..nl {
            let (lo, ok_, ov) = &orig_rows[l];
            let (lo2, gk, gv) = rows_of(&e, l);
            anyhow::ensure!(*lo == lo2, "row ranges");
            let mut lay = [0f64; 2];
            for p in *lo..n {
                let acc = if p < np { &mut acc_p } else { &mut acc_d };
                for d in 0..kvd {
                    let i = (p - lo) * kvd + d;
                    let (ek, ev) = ((gk[i] - ok_[i]) as f64, (gv[i] - ov[i]) as f64);
                    acc[0] += ek * ek;
                    acc[1] += (ok_[i] as f64).powi(2);
                    acc[2] += ev * ev;
                    acc[3] += (ov[i] as f64).powi(2);
                    lay[0] += ev * ev;
                    lay[1] += (ov[i] as f64).powi(2);
                }
            }
            let rl = (lay[0] / lay[1].max(1e-30)).sqrt();
            if rl > worst.1 {
                worst = (l, rl);
            }
        }
        let rel = |a: &[f64; 4], i: usize| (a[i] / a[i + 1].max(1e-30)).sqrt();
        println!(
            "ROWS {tag} vs original, all layers: prompt rows K {:.2e} V {:.2e} | decoded rows K {:.2e} V {:.2e} | worst layer V: {} ({:.2e})",
            rel(&acc_p, 0),
            rel(&acc_p, 2),
            rel(&acc_d, 0),
            rel(&acc_d, 2),
            worst.0,
            worst.1
        );
        // ---- KEEL codes under the original's frozen means
        for (ci, c) in cfgs.iter().enumerate() {
            let hi = n.saturating_sub(c.window).max(c.sinks);
            // [same, adjacent, further] for K and V, prompt / decoded rows
            let mut cnt = [[[0u64; 3]; 2]; 2];
            for (fi, &l) in full.iter().enumerate() {
                let (mk, mv, (ok_, ov)) = &keel_orig[ci][fi];
                let (gk, gv) = e.keel_code_rows(l, c.sinks, hi, c, &(mk.clone(), mv.clone()));
                for (w, (g, o0)) in [(&gk, ok_), (&gv, ov)].into_iter().enumerate() {
                    for (i, (&x, &y)) in g.iter().zip(o0.iter()).enumerate() {
                        let seg = usize::from(c.sinks + i / kvd >= np);
                        let dlt = (x as i32 - y as i32).unsigned_abs();
                        cnt[seg][w][dlt.min(2) as usize] += 1;
                    }
                }
            }
            for (seg, name) in [(0usize, "prompt rows"), (1, "decoded rows")] {
                let tot: Vec<u64> = (0..2).map(|w| cnt[seg][w].iter().sum::<u64>().max(1)).collect();
                if cnt[seg][0].iter().sum::<u64>() == 0 {
                    continue;
                }
                let pct = |w: usize, j: usize| 100.0 * cnt[seg][w][j] as f64 / tot[w] as f64;
                let adj = pct(0, 1).max(pct(1, 1));
                println!(
                    "KEEL {} {tag} codes vs original, {name}: K adjacent {:.3}% further {:.4}% | V adjacent {:.3}% further {:.4}% -> adjacent <= 0.5%: {}",
                    specs[ci],
                    pct(0, 1),
                    pct(0, 2),
                    pct(1, 1),
                    pct(1, 2),
                    pf(adj <= 0.5)
                );
            }
        }
        // ---- probe: the same teacher-forced tokens from the rebuilt cache
        let kl_last = kl(&orig_last, &e.logits);
        let top_last = am(&orig_last) == am(&e.logits);
        e.forward(&probe, 2, false)?;
        let mut kls: Vec<f64> = Vec::with_capacity(nk);
        let mut agree = 0usize;
        for i in 0..nk {
            let (po, pr) = (&orig_probe[i * vocab..(i + 1) * vocab], &e.all_logits[i * vocab..(i + 1) * vocab]);
            kls.push(kl(po, pr));
            agree += usize::from(am(po) == am(pr));
        }
        let mean = kls.iter().sum::<f64>() / nk as f64;
        let mut srt = kls.clone();
        srt.sort_by(|a, b| a.total_cmp(b));
        let q = |f: f64| srt[((nk - 1) as f64 * f).round() as usize];
        let top1 = 100.0 * agree as f64 / nk as f64;
        println!(
            "PROBE {tag}: KL mean {mean:.2e} (p50 {:.1e} p90 {:.1e} p99 {:.1e} max {:.1e}) -> <= 1e-4: {} | top-1 {agree}/{nk} = {top1:.2}% -> >= 99.5%: {} | last ledger token: KL {kl_last:.1e}, top-1 {}",
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0),
            pf(mean <= 1e-4),
            pf(top1 >= 99.5),
            if top_last { "same" } else { "different" }
        );
            Ok(())
    };
    // ---- the CPU engine's own floor: the same tokens through other schedules of the same engine
    if !flag("--no-floor") {
        // A: the decoded tokens again, as one batch after the prompt (prompt rows untouched)
        Backend::set_pos(&mut e, np)?;
        let tf = Instant::now();
        e.forward(&ledger[np..], 1, false)?;
        println!("FLOOR A = {path}, the {nd} decoded tokens re-run as one batch over the original prompt rows ({:.1} s):", tf.elapsed().as_secs_f64());
        compare(&mut e, "floorA")?;
        // B: the whole ledger again, in 512-token pieces from position 0 (the engine's usual prefill schedule)
        Backend::reset(&mut e);
        let tf = Instant::now();
        let mut i = 0;
        while i < n {
            let k = (n - i).min(512);
            e.forward(&ledger[i..i + k], u8::from(i + k == n), false)?;
            i += k;
        }
        println!("FLOOR B = {path}, the whole {n}-token ledger re-run in 512-token pieces ({:.1} s):", tf.elapsed().as_secs_f64());
        compare(&mut e, "floorB")?;
    }
    for mode in &modes {
        if mode == "lm" {
            // the ledger rebuilt by the device forward in one call (4,096-row passes), twice
            let mut runs = Vec::new();
            for _ in 0..2 {
                Backend::reset(&mut e);
                let tr = Instant::now();
                e.forward(&ledger, 1, false)?;
                runs.push((tr.elapsed().as_secs_f64(), e.logits.clone(), kv_digest(&e, n)));
            }
            let ldiff = runs[0].1.iter().zip(&runs[1].1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let kv_same = runs[0].2.iter().zip(&runs[1].2).filter(|(x, y)| x == y).count();
            println!(
                "DETERMINISM lm: {} (logits {ldiff} differing, K/V hash {kv_same}/{nl} layers; rebuild {:.1} s and {:.1} s)",
                pf(ldiff == 0 && kv_same == nl),
                runs[0].0,
                runs[1].0
            );
            if let Some(st) = e.lm_stats() {
                println!("  device: {st}");
            }
            compare(&mut e, "lm")?;
            continue;
        }
        let precise = mode == "precise";
        let tag = if precise { "precise" } else { "fast" };
        let ro = cube_gpu::RebuildOpts { prof: false, io_threads, precise, routes: true };
        // ---- determinism: two rebuilds, hashed
        Backend::reset(&mut e);
        let r1 = cube_gpu::rebuild(&mut e, &ledger, &ro)?;
        let (l1, h1) = (e.logits.clone(), kv_digest(&e, n));
        Backend::reset(&mut e);
        let r2 = cube_gpu::rebuild(&mut e, &ledger, &ro)?;
        let (l2, h2) = (e.logits.clone(), kv_digest(&e, n));
        let ldiff = l1.iter().zip(&l2).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let kv_same = h1.iter().zip(&h2).filter(|(x, y)| x == y).count();
        let rt_same = r1.routes.iter().zip(&r2.routes).filter(|(x, y)| x == y).count();
        let det = ldiff == 0 && kv_same == nl && rt_same == nl;
        println!(
            "DETERMINISM {tag}: {} (logits {} differing, K/V hash {kv_same}/{nl} layers, experts {rt_same}/{nl} layers; rebuild {:.1} s)",
            pf(det),
            ldiff,
            r2.ms_total / 1e3
        );
        compare(&mut e, tag)?;
    }
    Ok(())
}

/// `cube memory-check <vault>`: a chat that outgrows a small context folds its oldest batch into the conversation memory,
/// with the summary prompt read from the KV cache, and the reply still completes.
fn memory_check(a: &[String]) -> Result<()> {
    use serde_json::json;
    let vdir = a.get(2).context("cube memory-check <vault>")?;
    let p = cube_core::paths::Paths::discover();
    p.ensure_dirs();
    let mut cfg = cube_core::paths::Config(cube_core::paths::defaults());
    cfg.set("vault", json!(vdir));
    for (k, v) in [("ctx", json!(4096)), ("max_new", json!(32)), ("memory_batch", json!(1200)), ("memory_tokens", json!(256)), ("greedy", json!(true)), ("draft", json!("none")), ("max_continues", json!(0)), ("kv_ledger", json!(false)), ("think", json!(false))] {
        cfg.set(k, v);
    }
    let mut s = cube_core::session::Session::open(&p, &cfg)?;
    let tools = cube_core::tools::Tools::load(&p, "python");
    let mut hist: Vec<serde_json::Value> = Vec::new();
    for i in 0..56 {
        hist.push(json!({"role": "user", "content": format!("message {i}: the quick brown fox jumps over the lazy dog, then counts sheep number {i} twice")}));
        if hist.len() < 111 {
            hist.push(json!({"role": "assistant", "content": format!("reply {i}: noted, sheep {i} counted and the fox is still jumping over the dog")}));
        }
    }
    let mut events = Vec::new();
    // turn 1: the history minus the last exchange fits; turn 2 does not
    let cut = hist.len() / 2;
    let (n1, st1) = s.reply(&p, &hist[..cut], "", &tools, &[], 0, &mut |e| if let cube_core::session::Event::Act(j) = &e { if j["ev"] == "memory" { println!("(turn 1 summarised already)") } }, &|| false)?;
    println!("turn 1: {st1}");
    let mut h2 = hist[..cut].to_vec();
    h2.extend(n1);
    h2.extend_from_slice(&hist[cut + 1..]);
    let (_, st2) = s.reply(&p, &h2, "", &tools, &[], 0, &mut |e| if let cube_core::session::Event::Tool(t) | cube_core::session::Event::Thinking(t) = &e { events.push(t.clone()) } else if let cube_core::session::Event::Act(j) = &e { if j["ev"] == "memory" { events.push(format!("MEMORY dropped {} : {} words", j["dropped"], j["text"].as_str().unwrap_or("").split_whitespace().count())) } }, &|| false)?;
    for e in &events {
        print!("{e}{}", if e.ends_with('\n') { "" } else { "\n" });
    }
    println!("turn 2: {st2}");
    let ok = events.iter().any(|e| e.starts_with("MEMORY dropped")) && s.memory.is_some();
    println!("memory: {}", if ok { "PASS" } else { "FAIL" });
    Ok(())
}

/// `cube ledger-check <vault> [--keel SPEC] [--kv16] [--n N]`: the conversation ledger restores the cache exactly.
/// Continuous run vs save -> reset -> load, then the same next tokens: logits must be bit-identical.
fn ledger_check(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context("cube ledger-check <vault> [--keel SPEC] [--kv16] [--n N]")?;
    let flag = |k: &str| a.iter().any(|x| x == k);
    let val = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let n: usize = val("--n").and_then(|x| x.parse().ok()).unwrap_or(300);
    let keel = val("--keel");
    let mk = || -> Result<cube_engine::Engine> {
        let xmb: f64 = val("--expert-mb").and_then(|x| x.parse().ok()).unwrap_or(0.0);
        let o = cube_engine::model::Options { ctx: 2048, kv16: flag("--kv16"), expert_cache_mb: xmb, ..Default::default() };
        let mut e = cube_engine::Engine::open(Vault::open(vdir)?, o)?;
        // the device expert tier's host stand-in (gpt-oss): the warm-up fills it as it would the VRAM tier
        if let Some(n) = val("--dev-experts-cpu").and_then(|x| x.parse::<usize>().ok()) {
            let d = cube_engine::model::HostExperts::new(&e.m, n)?;
            e.attach_expert_device(Box::new(d));
        }
        if let Some(sp) = &keel {
            let r = e.keel(&["SET", sp]).unwrap_or_default();
            anyhow::ensure!(r.starts_with("OK"), "keel: {r}");
            e.ledger_keep_codes();
        }
        Ok(e)
    };
    let vocab = Vault::open(vdir)?.meta().vocab as u32;
    let mut seed = 12345u64;
    let mut toks: Vec<u32> = (0..n + 40).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as u32) % vocab }).collect();
    let feed = |e: &mut cube_engine::Engine, t: &[u32]| -> Result<()> {
        for c in t.chunks(64) {
            Backend::forward(e, c, 1, false)?;
        }
        Ok(())
    };
    let run_tail = |e: &mut cube_engine::Engine, t: &[u32]| -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for &x in t {
            Backend::forward(e, &[x], 1, false)?;
            out.push(Backend::logits(e).to_vec());
        }
        Ok(out)
    };
    let dir = std::env::temp_dir().join(format!("cube_ledger_check_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // A: one continuous run
    let mut ea = mk()?;
    feed(&mut ea, &toks[..n])?;
    let la = run_tail(&mut ea, &toks[n..n + 40])?;
    // B: same prefix, save, reset, load, same tail
    let mut eb = mk()?;
    feed(&mut eb, &toks[..n])?;
    let rep = Backend::save_ledger(&mut eb, &dir, &toks[..n])?;
    Backend::reset(&mut eb);
    if flag("--corrupt") {
        // negative control: flip one byte near the end of the batch file (a coded row, or the last exact row)
        let f = dir.join("b0000.ckl");
        let mut b = std::fs::read(&f)?;
        let i = b.len() - 100;
        b[i] ^= 0x5a;
        std::fs::write(&f, b)?;
    }
    let saved_freq = eb.expert_freq();
    let mut eb2 = mk()?;
    let r = Backend::load_ledger(&mut eb2, &dir, &toks[..n + 1], 0)?;
    // experts: the caches filled from the frequencies saved with the ledger (the prompt never passed through them)
    let warm = Backend::ledger_warm(&mut eb2, &dir);
    // the background RAM fill: all of it before the placement check and the tail (so the tail compares like for like)
    eb2.warm_wait();
    let placed = eb2.expert_placement();
    let t0 = eb2.expert_tiers();
    let lb = run_tail(&mut eb2, &toks[n..n + 40])?;
    let warm_tiers = eb2.expert_tiers().zip(t0).map(|(a, b)| (a.0 - b.0, a.1 - b.1, a.2 - b.2));
    // the same restore without the warm-up: where the tail's experts come from then
    let cold_tiers = if warm.is_some() {
        let mut e3 = mk()?;
        Backend::load_ledger(&mut e3, &dir, &toks[..n + 1], 0)?;
        let t0 = e3.expert_tiers();
        run_tail(&mut e3, &toks[n..n + 40])?;
        e3.expert_tiers().zip(t0).map(|(a, b)| (a.0 - b.0, a.1 - b.1, a.2 - b.2))
    } else {
        None
    };
    let same = la.iter().zip(&lb).filter(|(x, y)| x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits())).count();
    println!("{rep}");
    println!("restored {r} of {n} positions; next-token logits bit-identical for {same}/40 tokens: {}", if r == n && same == 40 { "PASS" } else { "FAIL" });
    match (warm, saved_freq) {
        (Some(Ok(w)), Some(_)) => {
            let num = |tag: &str| w.split(tag).next().and_then(|x| x.rsplit(' ').next()).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let (into_dev, into_ram) = (num(" into VRAM"), num(" into RAM"));
            println!("{w}: {}", if into_ram + into_dev > 0 { "PASS" } else { "FAIL (nothing warmed)" });
            if let Some(ws) = eb2.warm_status() {
                println!("{ws}");
            }
            if let Some((nd, nr, both, below)) = placed {
                println!("placement: {nd} in VRAM, {nr} in RAM, {both} in both, {below} VRAM experts ranked below a RAM expert: {}", if both == 0 && below == 0 { "PASS" } else { "FAIL" });
            }
            if let (Some(wt), Some(ct)) = (warm_tiers, cold_tiers) {
                // information only: a tiny model's caches fill within a token either way
                println!("tail experts after the restore (RAM / device / disk): warmed {} / {} / {}, not warmed {} / {} / {}", wt.0, wt.1, wt.2, ct.0, ct.1, ct.2);
            }
        }
        (Some(Err(e)), _) => println!("experts not warmed ({e:#}): FAIL"),
        (None, Some(_)) => println!("experts not warmed (no frequencies in the ledger): FAIL"),
        _ => {}
    }
    // C: a prompt that diverges at m: KEEL off restores to m exactly (engines without rings)
    let m = n * 2 / 3;
    toks[m] = (toks[m] + 1) % vocab;
    let mut ec = mk()?;
    let rc = Backend::load_ledger(&mut ec, &dir, &toks[..n + 1], 0)?;
    feed(&mut ec, &toks[rc..n])?;
    let lc = run_tail(&mut ec, &toks[n..n + 8])?;
    let mut ed = mk()?;
    feed(&mut ed, &toks[..n])?;
    let ld = run_tail(&mut ed, &toks[n..n + 8])?;
    let same2 = lc.iter().zip(&ld).filter(|(x, y)| x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits())).count();
    if keel.is_some() || ec.wants_ring_marks() {
        // KEEL codes rows past its hot window and sliding rings keep only their last rows: only a marked position
        // restores exactly, and there is none before m
        println!("diverging prompt: restored {rc} (expect 0: no restore point before position {m}): {}", if rc == 0 { "PASS" } else { "FAIL" });
    } else {
        println!("diverging prompt: restored {rc} (expect {m}); logits bit-identical to a fresh run for {same2}/8 tokens: {}", if rc == m && same2 == 8 { "PASS" } else { "FAIL" });
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// serve `REBUILD`: the GPU layer-major rebuild -> "<ms total> <position> <precise|fast>"
fn rebuild_hook(e: &mut cube_engine::Engine, toks: &[u32], precise: bool) -> Result<String> {
    let r = cube_gpu::rebuild(e, toks, &cube_gpu::RebuildOpts { prof: false, io_threads: 4, precise, routes: false })?;
    if let Some(w) = cube_core::session::warm_after_rebuild(e, &r) {
        eprintln!("{w}");
    }
    Ok(format!("{:.0} {} {}", r.ms_total, e.pos, if precise { "precise" } else { "fast" }))
}

fn serve(a: &[String]) -> Result<()> {
    cube_engine::model::REBUILD_HOOK.set(rebuild_hook).ok();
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
        if a.iter().any(|x| x == "--gpu-lm") {
            // gpt-oss: every forward on the rebuild's row-independent kernels, the cache on the GPU
            eprintln!("{}", cube_gpu::attach_lm(&mut e, 0, 4000, 8, 4096, 5400, false)?);
        } else if a.iter().any(|x| x == "--kv-dev") {
            // before the expert tiers: they take the VRAM that is left
            eprintln!("{}", cube_gpu::attach_kv_dev(&mut e)?);
        }
        if e.lm_attached() {
        } else if let Some(d) = attach_dev_experts(a, &mut e)? {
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
        let rm = if e.has_ring() && !e.lm_attached() { Some(e.opt.kv_margin) } else { None };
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
    let mut conv: Option<String> = None; // --conv ID: keep the KV cache in data/kv_ledger/ID and restore it next time
    let mut use_file: Option<Option<std::path::PathBuf>> = None;
    let mut i = 3;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--prompt" => { prompt = Some(v); i += 1; }
            "--tools" => { cfg.set("enabled_plugins", serde_json::json!(v.split(',').filter(|x| !x.is_empty()).collect::<Vec<_>>())); i += 1; }
            "--think" => cfg.set("think", serde_json::json!(true)),
            "--no-think" => cfg.set("think", serde_json::json!(false)),
            // --greedy [on|off|auto] (bare: on)
            "--greedy" => match v.as_str() {
                "auto" => { cfg.set("greedy", serde_json::json!("auto")); i += 1; }
                "on" | "off" => { cfg.set("greedy", serde_json::json!(v == "on")); i += 1; }
                _ => cfg.set("greedy", serde_json::json!(true)),
            },
            "--max-new" => { cfg.set("max_new", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--continues" => { cfg.set("max_continues", serde_json::json!(v.parse::<i64>()?)); i += 1; }
            "--conv" => { conv = Some(v); i += 1; }
            "--fast-reload" => { cfg.set("fast_reload", serde_json::json!(v)); i += 1; }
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
            "--keel" => { cfg.set("keel", serde_json::json!(v)); i += 1; }
            "--kv-dev" => { cfg.set("kv_dev", serde_json::json!(v)); i += 1; }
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
        s.spec.ledger = conv.as_deref().and_then(|c| cube_core::session::ledger_dir(&p, &cfg, c));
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
    let tools = Tools { list: Vec::new(), extra: Default::default(), artifacts: std::sync::Arc::new(cube_core::tools::artifact::Artifacts::new(p.artifacts())) };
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
/// `cube rebuild <vault>`: layer-major prefill of whole prompts on the GPU (gpt-oss), timed per length, with an optional
/// check against the CPU engine's own prefill (cached in a reference file, so later runs reuse it).
fn rebuild_cmd(a: &[String]) -> Result<()> {
    use cube_engine::Backend;
    let vdir = a.get(2).context(USAGE)?;
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let flag = |k: &str| a.iter().any(|x| x == k);
    let lens: Vec<usize> = match opt("--tokens") {
        Some(x) if x == "none" => Vec::new(),
        Some(x) => x.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?,
        None => vec![4096, 32768],
    };
    let check: usize = opt("--check").map_or(Ok(0), |x| x.parse())?;
    let threads: usize = opt("--threads").map_or(Ok(0), |x| x.parse())?;
    let io_threads: usize = opt("--io-threads").map_or(Ok(4), |x| x.parse())?;
    let modes: Vec<bool> = opt("--modes")
        .unwrap_or_else(|| if flag("--precise") { "precise".into() } else { "fast".into() })
        .split(',')
        .map(|m| match m.trim() {
            "fast" => Ok(false),
            "precise" => Ok(true),
            x => Err(anyhow::anyhow!("--modes: fast or precise, not {x}")),
        })
        .collect::<Result<_>>()?;
    let prof = !flag("--no-prof");
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    }
    let v = Vault::open(vdir)?;
    let maxlen = lens.iter().copied().chain([check]).max().unwrap_or(0);
    let ctx: usize = opt("--ctx").map_or(Ok(maxlen + 64), |x| x.parse())?;
    // no RAM tiers: the page cache keeps what it can of the experts for the rebuild's reads
    let o = cube_engine::Options { ctx, kv16: flag("--kv16"), resident_mb: 0.0, expert_cache_mb: 0.0, threads, batch: check.max(1), ..Default::default() };
    // prompt tokens: the text file repeated, or a fixed pseudo-random sequence
    let toks: Vec<u32> = match opt("--text") {
        Some(f) => {
            let tk = cube_core::template::Tok::from_vault(&v)?;
            let text = std::fs::read_to_string(&f).with_context(|| format!("cannot read {f}"))?;
            let one = tk.encode(&text)?;
            anyhow::ensure!(!one.is_empty(), "{f}: no tokens");
            one.iter().copied().cycle().take(maxlen).collect()
        }
        None => {
            let vs = v.meta().vocab as u64;
            let mut x = 0x2545F4914F6CDD1Du64;
            (0..maxlen)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % vs.min(199_998)) as u32
                })
                .collect()
        }
    };
    let t0 = Instant::now();
    let mut e = cube_engine::Engine::open(v, o)?;
    if flag("--kv-dev") {
        println!("{}", cube_gpu::attach_kv_dev(&mut e)?);
    }
    println!("engine open {:.1}s; GPU kernels:", t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    print!("{}", cube_gpu::rebuild_kernel_check(&e.vault, 0, 16)?);
    println!("(first GPU use incl. NVRTC compile {:.1}s)", t1.elapsed().as_secs_f64());
    let ro = |precise: bool, routes: bool| cube_gpu::RebuildOpts { prof, io_threads, precise, routes };
    if check > 0 {
        let toks_c = &toks[..check];
        let m = e.m.clone();
        let kvd = m.kv_heads * m.head_dim;
        let full: Vec<usize> = (0..m.layers).filter(|&l| !e.is_sliding_layer(l)).collect();
        let slid: Vec<usize> = (0..m.layers).filter(|&l| e.is_sliding_layer(l)).collect();
        let pick: Vec<usize> = [full.first(), full.last(), slid.first(), slid.last()].into_iter().flatten().copied().collect();
        let lo_of = |e: &cube_engine::Engine, l: usize| check.saturating_sub(e.kv_capacity(l).min(check));
        // ---- the reference: CPU engine prefill, or its saved copy
        let rfile = opt("--ref").unwrap_or_else(|| format!("data/logs/rebuild_ref_{check}.bin"));
        let thash = toks_c.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
        let want = format!("RBREF1 {check} {thash:016x} {} {} {} {}", m.vocab, m.layers, kvd, o_kv16_tag(&e));
        let cached = std::fs::read(&rfile).ok().and_then(|b| RefData::parse(&b, &want));
        let rd = match cached {
            Some(r) => {
                println!("reference: {rfile} (CPU prefill of these {check} tokens, saved earlier)");
                r
            }
            None => {
                e.route_log = Some(vec![Vec::new(); m.layers]);
                let tc = Instant::now();
                e.forward(toks_c, 1, false)?;
                let cpu_s = tc.elapsed().as_secs_f64();
                let routes = e.route_log.take().unwrap_or_default();
                let mut kv = Vec::new();
                for &l in &pick {
                    let lo = lo_of(&e, l);
                    let (mut kk, mut vv) = (vec![0f32; (check - lo) * kvd], vec![0f32; (check - lo) * kvd]);
                    for p in lo..check {
                        e.kv_row(l, p, &mut kk[(p - lo) * kvd..(p - lo + 1) * kvd], &mut vv[(p - lo) * kvd..(p - lo + 1) * kvd]);
                    }
                    kv.push((l, lo, kk, vv));
                }
                let r = RefData { cpu_s, logits: e.logits.clone(), kv, routes };
                if let Err(err) = std::fs::write(&rfile, r.bytes(&want)) {
                    println!("(reference not saved to {rfile}: {err})");
                } else {
                    println!("reference: CPU prefill of {check} tokens in {cpu_s:.1}s, saved to {rfile}");
                }
                r
            }
        };
        let kk_ = m.moe.as_ref().map_or(4, |mo| mo.top_k);
        for &precise in &modes {
            Backend::reset(&mut e);
            let r = cube_gpu::rebuild(&mut e, toks_c, &ro(precise, true))?;
            let tag = if precise { "precise" } else { "fast" };
            let lg = &e.logits;
            let am = |x: &[f32]| x.iter().enumerate().fold(0usize, |b, (i, &y)| if y > x[b] { i } else { b });
            let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
            for (x, y) in lg.iter().zip(&rd.logits) {
                num += ((x - y) as f64).powi(2);
                den += (*y as f64).powi(2);
                mx = mx.max((x - y).abs());
            }
            let top = |x: &[f32]| {
                let mut i: Vec<usize> = (0..x.len()).collect();
                i.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
                i.truncate(10);
                i
            };
            let (ta, tb) = (top(lg), top(&rd.logits));
            let overlap = ta.iter().filter(|x| tb.contains(x)).count();
            println!(
                "CHECK {tag} {check} tokens: CPU prefill {:.1}s vs rebuild {:.2}s | logits rel L2 {:.2e}, max |d| {mx:.3}, argmax {} vs {} ({}), top-10 overlap {overlap}/10",
                rd.cpu_s,
                r.ms_total / 1e3,
                (num / den.max(1e-30)).sqrt(),
                am(lg),
                am(&rd.logits),
                if am(lg) == am(&rd.logits) { "same" } else { "DIFFERENT" }
            );
            // routes: tokens whose expert set differs from the CPU's, per layer, and each token's first such layer
            let mut first_flip = vec![usize::MAX; check];
            let mut per_layer = Vec::new();
            if rd.routes.len() == m.layers && r.routes.len() == m.layers {
                for l in 0..m.layers {
                    let (c, g) = (&rd.routes[l], &r.routes[l]);
                    let mut n = 0;
                    for t in 0..check.min(c.len() / kk_).min(g.len() / kk_) {
                        let mut a: Vec<i32> = c[t * kk_..(t + 1) * kk_].iter().map(|&x| x as i32).collect();
                        let mut b: Vec<i32> = g[t * kk_..(t + 1) * kk_].to_vec();
                        a.sort_unstable();
                        b.sort_unstable();
                        if a != b {
                            n += 1;
                            first_flip[t] = first_flip[t].min(l);
                        }
                    }
                    per_layer.push(n);
                }
                println!(
                    "CHECK {tag} routes: tokens with a different expert set than the CPU, per layer: {} | tokens flipped in some layer: {} of {check}",
                    per_layer.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "),
                    first_flip.iter().filter(|&&x| x != usize::MAX).count()
                );
            }
            // K/V: overall, per-row spread, and split by tokens never flipped before this layer
            let (mut rk, mut rv) = (vec![0f32; kvd], vec![0f32; kvd]);
            for (l, lo, kk, vv) in &rd.kv {
                let rows = check - lo;
                let mut errs: [Vec<f64>; 2] = [Vec::with_capacity(rows), Vec::with_capacity(rows)];
                let mut acc = [[0f64; 4]; 2]; // [K|V][clean err, clean ref, flipped err, flipped ref]
                for p in *lo..check {
                    e.kv_row(*l, p, &mut rk, &mut rv);
                    let clean = first_flip[p] >= *l;
                    for (w, (got, refr)) in [(&rk, kk), (&rv, vv)].into_iter().enumerate() {
                        let (mut se, mut sr) = (0f64, 0f64);
                        for d in 0..kvd {
                            let x = refr[(p - lo) * kvd + d] as f64;
                            se += (got[d] as f64 - x).powi(2);
                            sr += x * x;
                        }
                        errs[w].push((se / sr.max(1e-30)).sqrt());
                        let o = if clean { 0 } else { 2 };
                        acc[w][o] += se;
                        acc[w][o + 1] += sr;
                    }
                }
                let q = |v: &mut Vec<f64>, f: f64| {
                    v.sort_by(|a, b| a.total_cmp(b));
                    v[((v.len() - 1) as f64 * f).round() as usize]
                };
                let nflip = (*lo..check).filter(|&p| first_flip[p] < *l).count();
                for (w, name) in [(0usize, "K"), (1, "V")] {
                    let all = ((acc[w][0] + acc[w][2]) / (acc[w][1] + acc[w][3]).max(1e-30)).sqrt();
                    let clean = (acc[w][0] / acc[w][1].max(1e-30)).sqrt();
                    let flip = if nflip > 0 { format!("{:.2e}", (acc[w][2] / acc[w][3].max(1e-30)).sqrt()) } else { "-".into() };
                    let ev = &mut errs[w];
                    let (p50, p90, p99, pmax) = (q(ev, 0.5), q(ev, 0.9), q(ev, 0.99), q(ev, 1.0));
                    let over = ev.iter().filter(|&&x| x > 0.05).count();
                    println!(
                        "CHECK {tag} layer {l} ({}, rows {lo}..{check}) {name}: rel L2 {all:.2e} | per row p50 {p50:.1e} p90 {p90:.1e} p99 {p99:.1e} max {pmax:.1e}, rows > 5%: {over} | tokens routed like the CPU so far: {clean:.2e} ({} rows), others: {flip} ({nflip} rows)",
                        if e.is_sliding_layer(*l) { "sliding" } else { "full" },
                        rows - nflip
                    );
                }
            }
            print!("{}", r.text());
        }
        Backend::reset(&mut e);
    }
    let repeat = flag("--repeat");
    for &precise in &modes {
        for &n in &lens {
            if repeat {
                // determinism: two rebuilds of the same tokens, compared bit for bit (logits, every token's experts,
                // every cached K/V row)
                let tag = if precise { "precise" } else { "fast" };
                let mut runs = Vec::new();
                for _ in 0..2 {
                    let r = cube_gpu::rebuild(&mut e, &toks[..n], &ro(precise, true))?;
                    print!("{}", r.text());
                    let lg = e.logits.clone();
                    let kv = kv_digest(&e, n);
                    runs.push((lg, r.routes, kv));
                    Backend::reset(&mut e);
                }
                let (a0, b0) = (&runs[0], &runs[1]);
                let ldiff = a0.0.iter().zip(&b0.0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let rsame = a0.1.iter().zip(&b0.1).filter(|(x, y)| x == y).count();
                let ksame = a0.2.iter().zip(&b0.2).filter(|(x, y)| x == y).count();
                println!(
                    "DETERMINISM {tag} T={n}: logits {} | expert choices identical in {rsame}/{} layers | K/V rows identical in {ksame}/{} layers",
                    if ldiff == 0 { "bit-identical".to_string() } else { format!("{ldiff} of {} values differ", a0.0.len()) },
                    a0.1.len(),
                    a0.2.len()
                );
                continue;
            }
            let r = cube_gpu::rebuild(&mut e, &toks[..n], &ro(precise, false))?;
            let lg = &e.logits;
            let am = lg.iter().enumerate().fold(0usize, |b, (i, &y)| if y > lg[b] { i } else { b });
            print!("{}", r.text());
            println!("  next-token argmax after the rebuild: {am}; engine position {}", e.pos);
            Backend::reset(&mut e);
        }
    }
    Ok(())
}

/// FNV-1a over the bits of every cached K/V row of each layer (the rows a ring layer still holds), per layer
fn kv_digest(e: &cube_engine::Engine, n: usize) -> Vec<u64> {
    let m = &e.m;
    let kvd = m.kv_heads * m.head_dim;
    (0..m.layers)
        .map(|l| {
            let lo = n.saturating_sub(e.kv_capacity(l).min(n));
            let (mut k, mut v) = (vec![0f32; (n - lo) * kvd], vec![0f32; (n - lo) * kvd]);
            e.kv_rows(l, lo, n, &mut k, &mut v);
            let mut h = 0xcbf29ce484222325u64;
            for r in 0..n - lo {
                for x in k[r * kvd..(r + 1) * kvd].iter().chain(v[r * kvd..(r + 1) * kvd].iter()) {
                    h = (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
            }
            h
        })
        .collect()
}

fn o_kv16_tag(e: &cube_engine::Engine) -> &'static str {
    if e.opt.kv16 {
        "kv16"
    } else {
        "kv32"
    }
}

/// The CPU reference of `cube rebuild --check`: logits of the last token, K/V rows of a few layers, every token's experts.
struct RefData {
    cpu_s: f64,
    logits: Vec<f32>,
    /// (layer, first row, K rows, V rows)
    kv: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
    routes: Vec<Vec<u16>>,
}
impl RefData {
    fn bytes(&self, tag: &str) -> Vec<u8> {
        let mut b = Vec::new();
        let u = |b: &mut Vec<u8>, x: u64| b.extend_from_slice(&x.to_le_bytes());
        let fs = |b: &mut Vec<u8>, v: &[f32]| {
            u(b, v.len() as u64);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        u(&mut b, tag.len() as u64);
        b.extend_from_slice(tag.as_bytes());
        b.extend_from_slice(&self.cpu_s.to_le_bytes());
        fs(&mut b, &self.logits);
        u(&mut b, self.kv.len() as u64);
        for (l, lo, k, v) in &self.kv {
            u(&mut b, *l as u64);
            u(&mut b, *lo as u64);
            fs(&mut b, k);
            fs(&mut b, v);
        }
        u(&mut b, self.routes.len() as u64);
        for r in &self.routes {
            u(&mut b, r.len() as u64);
            for x in r {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        b
    }
    fn parse(b: &[u8], tag: &str) -> Option<RefData> {
        let mut i = 0usize;
        let u = |i: &mut usize| -> Option<u64> {
            let x = u64::from_le_bytes(b.get(*i..*i + 8)?.try_into().ok()?);
            *i += 8;
            Some(x)
        };
        let fs = |i: &mut usize| -> Option<Vec<f32>> {
            let n = u(i)? as usize;
            let s = b.get(*i..*i + 4 * n)?;
            *i += 4 * n;
            Some(s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let n = u(&mut i)? as usize;
        if b.get(i..i + n)? != tag.as_bytes() {
            return None;
        }
        i += n;
        let cpu_s = f64::from_le_bytes(b.get(i..i + 8)?.try_into().ok()?);
        i += 8;
        let logits = fs(&mut i)?;
        let mut kv = Vec::new();
        for _ in 0..u(&mut i)? {
            let l = u(&mut i)? as usize;
            let lo = u(&mut i)? as usize;
            let k = fs(&mut i)?;
            let v = fs(&mut i)?;
            kv.push((l, lo, k, v));
        }
        let mut routes = Vec::new();
        for _ in 0..u(&mut i)? {
            let n = u(&mut i)? as usize;
            let s = b.get(i..i + 2 * n)?;
            i += 2 * n;
            routes.push(s.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
        }
        Some(RefData { cpu_s, logits, kv, routes })
    }
}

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
