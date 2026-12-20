//! Cube vaults: lossless compressed model weights.
//!
//! [`Vault::open`] reads a v8 vault (`vault.cv8` + `vault.bin`) or, when there is no manifest, a v3-v7 vault (`vault.idx` +
//! `vault.bin` + `resident.bin`), which it converts in memory. [`Vault::convert`] writes the v8 manifest next to an existing
//! v3-v7 vault: the weight streams are untouched, so the conversion is instant and lossless. A single-file vault
//! (`flags.EMBEDDED_DATA`) is one `vault.cv8` holding the streams too, in a folder of its own or as a bare `.cv8` file;
//! [`Vault::write_single`] / [`Vault::write_folder`] turn one form into the other with the streams byte-identical.

pub mod arch;
pub mod hash;
pub mod huff4;
pub mod legacy;
pub mod meta;
pub mod mlxa;
pub mod nvf4;
pub mod fp8;
pub mod mxf;
pub mod quant;
pub mod rans4;
pub mod stream;
pub mod v8;

use anyhow::{ensure, Context, Result};
use hash::HashKind;
use meta::{Arch, ModelMeta};
use std::fs::File;
use std::path::{Path, PathBuf};
use stream::StreamEntry;
use v8::{Manifest, Role, StreamInfo, FILE_SECTIONS};

pub use meta::{Codec, Rope};

pub const MANIFEST: &str = "vault.cv8";
pub const DATA: &str = "vault.bin";

pub struct Vault {
    pub dir: PathBuf,
    pub manifest: Manifest,
    /// the v3-v7 version when opened without a manifest
    pub legacy_version: Option<u32>,
    data: File,
    data_path: PathBuf,
    /// file offset of stream offset 0: 0 for `vault.bin`, the `DATA` section offset of a single-file vault
    data_base: u64,
}

/// True for a vault: a folder with `vault.bin` and `vault.cv8` / `vault.idx`, a folder whose `vault.cv8` holds the streams,
/// or such a `.cv8` file itself.
pub fn is_vault(p: &Path) -> bool {
    if p.is_dir() {
        (p.join(DATA).exists() && (p.join(MANIFEST).exists() || p.join("vault.idx").exists())) || is_single_file(&p.join(MANIFEST))
    } else {
        p.extension().map_or(false, |e| e == "cv8") && is_single_file(p)
    }
}

/// A `vault.cv8` with the streams embedded (reads 16 bytes).
pub fn is_single_file(f: &Path) -> bool {
    use std::io::Read;
    let mut h = [0u8; 16];
    std::fs::File::open(f).and_then(|mut x| x.read_exact(&mut h)).is_ok() && &h[0..8] == v8::MAGIC && u32::from_le_bytes(h[12..16].try_into().unwrap()) & v8::FLAG_EMBEDDED_DATA != 0
}

/// A file kept with a vault (`tuned.json`, ...): inside a vault folder, or `x.cv8.<name>` next to a single-file `x.cv8`.
pub fn side_file(vault: &Path, name: &str) -> PathBuf {
    if vault.is_file() {
        let mut s = vault.as_os_str().to_os_string();
        s.push(".");
        s.push(name);
        PathBuf::from(s)
    } else {
        vault.join(name)
    }
}

/// The file holding a vault's streams and its size (`vault.bin`, or the single `.cv8`).
pub fn data_file(p: &Path) -> PathBuf {
    if p.is_file() {
        p.to_path_buf()
    } else if !p.join(DATA).exists() && is_single_file(&p.join(MANIFEST)) {
        p.join(MANIFEST)
    } else {
        p.join(DATA)
    }
}

fn role_of(meta: &ModelMeta, i: usize) -> (Role, u32, u32) {
    if let Some(m) = &meta.moe {
        if i >= m.expert_stream0 {
            let k = i - m.expert_stream0;
            return (Role::Expert, (k / m.experts) as u32, (k % m.experts) as u32);
        }
    }
    if i < meta.layers {
        (Role::Layer, i as u32, u32::MAX)
    } else if i == meta.embed_stream {
        (Role::Embed, u32::MAX, u32::MAX)
    } else if i == meta.lm_head_stream {
        (Role::LmHead, u32::MAX, u32::MAX)
    } else {
        (Role::Extra, u32::MAX, u32::MAX)
    }
}

/// Build a v8 manifest from a v3-v7 vault folder.
pub fn manifest_from_legacy(dir: &Path) -> Result<(Manifest, u32)> {
    let lg = legacy::read_idx(dir)?;
    let mut meta = lg.meta;
    meta.lossy = legacy::read_lossy(dir);
    meta.tensors = legacy::read_tensors(dir);
    let resident = legacy::read_resident(dir, meta.resident_len())?;
    if meta.arch == Arch::Gptoss {
        ensure!(lg.rope_inv.len() == meta.head_dim / 2, "gpt-oss vault.idx: rope_inv has {} values, need {}", lg.rope_inv.len(), meta.head_dim / 2);
    }
    let streams = lg
        .streams
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let (role, layer, expert) = role_of(&meta, i);
            StreamInfo { e: *e, hash_kind: HashKind::Legacy, role, nsub: 0, layer, expert }
        })
        .collect();
    let mut files = Vec::new();
    for (tag, name) in FILE_SECTIONS {
        if let Ok(b) = std::fs::read(dir.join(name)) {
            files.push((**tag, b));
        }
    }
    let m = Manifest { flags: v8::FLAG_CONVERTED, meta, streams, resident, rope_inv: lg.rope_inv, files, data: None };
    Ok((m, lg.version))
}

impl Vault {
    /// Open a vault folder, or a single-file vault (`x.cv8`).
    pub fn open(dir: impl AsRef<Path>) -> Result<Vault> {
        let dir = dir.as_ref().to_path_buf();
        let mpath = if dir.is_file() { dir.clone() } else { dir.join(MANIFEST) };
        let (mut manifest, legacy_version) = if mpath.exists() {
            (Manifest::read(&mpath)?, None)
        } else {
            let (m, v) = manifest_from_legacy(&dir)?;
            (m, Some(v))
        };
        let (data_path, data_base, len) = match manifest.data {
            Some(d) => (mpath.clone(), d.off, d.len),
            None => {
                ensure!(!dir.is_file(), "{}: a manifest without streams (its vault.bin belongs next to it as vault.cv8)", dir.display());
                let p = dir.join(DATA);
                let len = std::fs::metadata(&p).with_context(|| format!("cannot open {}", p.display()))?.len();
                (p, 0, len)
            }
        };
        let data = File::open(&data_path).with_context(|| format!("cannot open {}", data_path.display()))?;
        if let Some(last) = manifest.streams.iter().map(|s| s.e.off + s.e.padded).max() {
            ensure!(last <= len, "{} holds {len} bytes of streams, the stream table needs {last} (incomplete download?)", data_path.display());
        }
        // offsets in memory are file offsets, so readers need not know where the streams live
        for s in &mut manifest.streams {
            s.e.off += data_base;
        }
        let mut v = Vault { dir, manifest, legacy_version, data, data_path, data_base };
        // architecture-file models: each attention layer's K/V width and sliding window, for KV sizing
        if let Some(g) = v.manifest.meta.graph.clone() {
            let layers = v.manifest.meta.layers;
            let lay = (|| -> Result<Vec<(usize, usize)>> {
                let cfg: serde_json::Value = serde_json::from_slice(&v.file("config.json").context("no config.json")?)?;
                arch::Arch::parse(&g.arch)?.attention_layout(&cfg, layers)
            })();
            if let (Ok(a), Some(gm)) = (lay, v.manifest.meta.graph.as_mut()) {
                gm.attn = a;
            }
        }
        Ok(v)
    }

    pub fn single_file(&self) -> bool {
        self.manifest.data.is_some()
    }

    /// The manifest as stored: stream offsets relative to the start of the streams.
    fn stored_manifest(&self) -> Manifest {
        let mut m = self.manifest.clone();
        for s in &mut m.streams {
            s.e.off -= self.data_base;
        }
        m.data = None;
        m
    }

    fn streams_len(&self) -> Result<u64> {
        Ok(match self.manifest.data {
            Some(d) => d.len,
            None => self.data.metadata()?.len(),
        })
    }

    /// Write this vault as one file (`out`, e.g. `vault_x/vault.cv8` or `x.cv8`): manifest + the streams, byte for byte.
    pub fn write_single(&self, out: &Path, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        ensure!(!canon_eq(out, &self.data_path), "{} is this vault's own data file", out.display());
        let len = self.streams_len()?;
        let mut f = File::open(&self.data_path)?;
        f.seek(SeekFrom::Start(self.data_base))?;
        let mut r = f.take(len);
        self.stored_manifest().write_single(out, &mut r, len, &mut |d| progress(d, len))
    }

    /// Write this vault as a folder: `vault.bin` (the streams, byte for byte) + `vault.cv8`.
    pub fn write_folder(&self, out: &Path, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom, Write};
        std::fs::create_dir_all(out)?;
        ensure!(!out.join(DATA).exists() && !out.join(MANIFEST).exists(), "{} already holds a vault", out.display());
        let len = self.streams_len()?;
        let mut f = File::open(&self.data_path)?;
        f.seek(SeekFrom::Start(self.data_base))?;
        let tmp = out.join("vault.bin.tmp");
        let mut w = File::create(&tmp)?;
        let mut buf = vec![0u8; 8 << 20];
        let mut done = 0u64;
        while done < len {
            let n = ((len - done) as usize).min(buf.len());
            f.read_exact(&mut buf[..n])?;
            w.write_all(&buf[..n])?;
            done += n as u64;
            progress(done, len);
        }
        w.sync_all()?;
        drop(w);
        std::fs::rename(&tmp, out.join(DATA))?;
        self.stored_manifest().write(&out.join(MANIFEST))
    }

    /// Single-file vault: check the whole `DATA` section checksum.
    pub fn verify_data(&self) -> Result<()> {
        self.manifest.verify_data(&self.data_path)
    }

    /// Write `vault.cv8` next to a v3-v7 vault. Returns the manifest size in bytes.
    pub fn convert(dir: impl AsRef<Path>) -> Result<u64> {
        let dir = dir.as_ref();
        let (m, _) = manifest_from_legacy(dir)?;
        m.write(&dir.join(MANIFEST))?;
        Ok(std::fs::metadata(dir.join(MANIFEST))?.len())
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.manifest.meta
    }
    pub fn stream(&self, i: usize) -> &StreamEntry {
        &self.manifest.streams[i].e
    }
    pub fn n_streams(&self) -> usize {
        self.manifest.streams.len()
    }
    pub fn resident(&self) -> &[f32] {
        &self.manifest.resident
    }
    /// per-layer resident slice
    pub fn layer_resident(&self, l: usize) -> &[f32] {
        let n = self.meta().layer_resident.len;
        &self.manifest.resident[l * n..(l + 1) * n]
    }
    pub fn final_norm(&self) -> &[f32] {
        let m = self.meta();
        &self.manifest.resident[m.layers * m.layer_resident.len..]
    }
    /// The file the streams are in (`vault.bin`, or the single-file `vault.cv8`); stream offsets are offsets in it.
    pub fn data_path(&self) -> PathBuf {
        self.data_path.clone()
    }

    /// Read bytes of the data file at an absolute offset.
    pub fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<()> {
        read_exact_at(&self.data, off, buf).with_context(|| format!("vault.bin read failed at {off}"))
    }

    /// Read a whole (padded) stream.
    pub fn read_stream(&self, i: usize) -> Result<Vec<u8>> {
        let e = self.stream(i);
        let mut buf = vec![0u8; e.padded as usize];
        self.read_at(e.off, &mut buf)?;
        Ok(buf)
    }

    /// A second handle on the data file that bypasses the OS file cache (Windows FILE_FLAG_NO_BUFFERING, Linux O_DIRECT):
    /// stream reads go from the drive straight into the caller's buffer, which must be 4096-aligned.
    pub fn direct(&self) -> Result<Direct> {
        let mut o = std::fs::OpenOptions::new();
        o.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            o.custom_flags(0x2000_0000);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.custom_flags(0o40000);
        }
        let f = o.open(&self.data_path).with_context(|| format!("cannot open {} unbuffered", self.data_path.display()))?;
        Ok(Direct { f })
    }

    /// Read a stream and check its hash.
    pub fn read_stream_checked(&self, i: usize) -> Result<Vec<u8>> {
        let buf = self.read_stream(i)?;
        let s = &self.manifest.streams[i];
        ensure!(s.hash_kind.of(&buf) == s.e.hash, "stream {i}: checksum mismatch");
        Ok(buf)
    }

    /// Tokenizer or template file: from the manifest, else the loose file in the vault folder.
    pub fn file(&self, name: &str) -> Option<Vec<u8>> {
        FILE_SECTIONS
            .iter()
            .find(|(_, n)| *n == name)
            .and_then(|(t, _)| self.manifest.file(t).map(|b| b.to_vec()))
            .or_else(|| std::fs::read(self.dir.join(name)).ok())
    }
}

fn canon_eq(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

#[cfg(unix)]
fn read_exact_at(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}

#[cfg(windows)]
fn read_exact_at(f: &File, mut off: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, off)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Unbuffered reader of a vault's data file (`Vault::direct`).
pub struct Direct {
    f: File,
}
impl Direct {
    /// Stream `i` of `v` (its padded size) into `dst`: drive -> buffer, no OS cache. Needs a 4096-aligned `dst` at least
    /// that long and a 4096-aligned stream; returns false (nothing read) otherwise.
    pub fn read_stream_into(&self, v: &Vault, i: usize, dst: &mut [u8]) -> Result<bool> {
        let e = v.stream(i);
        let n = e.padded as usize;
        if e.off % 4096 != 0 || n % 4096 != 0 || dst.len() < n || (dst.as_ptr() as usize) % 4096 != 0 {
            return Ok(false);
        }
        read_exact_at(&self.f, e.off, &mut dst[..n]).with_context(|| format!("vault.bin unbuffered read failed at {}", e.off))?;
        Ok(true)
    }
}
