//! NVMe expert file: byte-for-byte copies of the experts a MoE model most often has to read from disk, kept on a fast
//! drive (the repo's `data/hot_experts/<vault>/`) so those reads come from it instead of a slow drive holding the
//! vault. Between the RAM / VRAM tiers and the vault: an expert in it is read from it, every other one from the vault.
//!
//! Files: `hot.bin` (the experts' stream bytes back to back, in vault order, so neighbours still merge into one read)
//! and `hot.json` (for each: stream index, offset and size in the vault, xxh3/stream hash, offset in hot.bin). Each copy
//! is checked against the vault's stream hash when written and read back; at load every record must match the vault's
//! stream table (a re-packed vault makes the file stale: rebuild).
//!
//! Which experts: the most disk reads in recorded runs (`expert_use/<vault>.json`, written by `cube chat
//! --expert-use`), or the most uses. Experts used most often already sit in VRAM / RAM; disk reads count what is left.

use crate::store::Io;
use anyhow::{bail, ensure, Context, Result};
use cube_vault::meta::ModelMeta;
use cube_vault::stream::StreamEntry;
use cube_vault::Vault;
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The expert streams of a MoE vault: first stream index and count.
fn expert_range(m: &ModelMeta) -> Result<(usize, usize)> {
    let mo = m.moe.as_ref().context("not a mixture-of-experts model")?;
    Ok((mo.expert_stream0, mo.n_experts_total(m.layers)))
}

/// Folder of a vault's NVMe expert file under `data`.
pub fn dir_for(data: &Path, vault_dir: &Path) -> PathBuf {
    data.join("hot_experts").join(vault_dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default())
}

/// Use counts of a vault's experts under `data`.
pub fn counts_path(data: &Path, vault_dir: &Path) -> PathBuf {
    data.join("expert_use").join(format!("{}.json", vault_dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()))
}

/// Uses and disk reads per expert (index = expert stream - first expert stream).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    pub uses: Vec<u64>,
    pub reads: Vec<u64>,
}

impl Counts {
    pub fn load(path: &Path, n: usize) -> Result<Counts> {
        let j: J = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read {}", path.display()))?)?;
        let arr = |k: &str| -> Result<Vec<u64>> {
            let v: Vec<u64> = j[k].as_array().with_context(|| format!("{}: no {k}", path.display()))?.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
            ensure!(v.len() == n, "{}: {} experts, the vault has {n}", path.display(), v.len());
            Ok(v)
        };
        Ok(Counts { uses: arr("uses")?, reads: arr("reads")? })
    }

    /// Add `self` to the counts in `path` (created if missing).
    pub fn merge_into(&self, path: &Path, vault: &str) -> Result<Counts> {
        let n = self.uses.len();
        let mut c = if path.exists() { Counts::load(path, n)? } else { Counts { uses: vec![0; n], reads: vec![0; n] } };
        for i in 0..n {
            c.uses[i] += self.uses[i];
            c.reads[i] += self.reads[i];
        }
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&json!({"vault": vault, "uses": c.uses, "reads": c.reads}))?)?;
        std::fs::rename(&tmp, path)?;
        Ok(c)
    }

    /// Expert indices, best first: by `by` ("reads": disk reads, then uses; "uses": uses, then disk reads), then index.
    pub fn ranked(&self, by: &str) -> Vec<usize> {
        let mut ix: Vec<usize> = (0..self.uses.len()).collect();
        let key = |i: usize| if by == "uses" { (self.uses[i], self.reads[i]) } else { (self.reads[i], self.uses[i]) };
        ix.sort_by(|&a, &b| key(b).cmp(&key(a)).then(a.cmp(&b)));
        ix
    }
}

/// The best experts of `rank` (never one with 0 uses) whose padded size fits in `budget` bytes.
pub fn choose(v: &Vault, m: &ModelMeta, c: &Counts, by: &str, budget: u64) -> Result<Vec<usize>> {
    let (s0, _) = expert_range(m)?;
    let mut out = Vec::new();
    let mut used = 0u64;
    for i in c.ranked(by) {
        if c.uses[i] == 0 && c.reads[i] == 0 {
            break;
        }
        let sz = v.stream(s0 + i).padded;
        if used + sz > budget {
            break;
        }
        used += sz;
        out.push(i);
    }
    Ok(out)
}

/// The share of `held_out`'s disk reads that a set `chosen` would serve.
pub fn cover(chosen: &[usize], held_out: &Counts) -> f64 {
    let total: u64 = held_out.reads.iter().sum();
    let hit: u64 = chosen.iter().map(|&i| held_out.reads[i]).sum();
    hit as f64 / total.max(1) as f64
}

/// Write the NVMe expert file for `chosen` into `dir`: copies in vault order, each checked against the vault's stream hash
/// before writing and read back after. `progress(done, total)` after each expert.
pub fn build(v: &Vault, m: &ModelMeta, chosen: &[usize], dir: &Path, mut progress: impl FnMut(usize, usize)) -> Result<u64> {
    let (s0, n) = expert_range(m)?;
    let mut ix: Vec<usize> = chosen.to_vec();
    ix.sort_by_key(|&i| v.stream(s0 + i).off);
    ix.dedup();
    ensure!(ix.iter().all(|&i| i < n), "expert index out of range");
    std::fs::create_dir_all(dir)?;
    let (bin, js) = (dir.join("hot.bin"), dir.join("hot.json"));
    // the index goes first: a half-written file is never taken for a finished one
    let _ = std::fs::remove_file(&js);
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&bin)?);
    let mut recs = Vec::with_capacity(ix.len());
    let mut off = 0u64;
    for (k, &i) in ix.iter().enumerate() {
        let si = s0 + i;
        let buf = v.read_stream_checked(si).with_context(|| format!("expert stream {si}"))?;
        f.write_all(&buf)?;
        let e = v.stream(si);
        recs.push(json!([si, e.off, e.padded, e.hash, off]));
        off += e.padded;
        progress(k + 1, ix.len());
    }
    f.flush()?;
    f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    // read every copy back from the new file and check it again (the OS may serve this from its file cache: what is on
    // the drive is checked on every read in use, `ExpertCache::start_many`)
    let io = Io::open(&bin, 1, 8, false)?;
    for r in &recs {
        let (si, dst, n) = (r[0].as_u64().unwrap() as usize, r[4].as_u64().unwrap(), r[2].as_u64().unwrap());
        let b = io.read(&StreamEntry { off: dst, size: n, padded: n, ..Default::default() }, 1)?;
        let s = &v.manifest.streams[si];
        ensure!(s.hash_kind.of(&b) == s.e.hash, "copy of stream {si} in {} does not match the vault", bin.display());
    }
    std::fs::write(&js, serde_json::to_vec_pretty(&json!({"format": 1, "experts": recs.len(), "bytes": off, "streams": recs}))?)?;
    Ok(off)
}

/// A checked NVMe expert file: expert index -> its entry in hot.bin and the vault's hash of it (checked on every read).
pub struct HotFile {
    pub path: PathBuf,
    pub at: HashMap<usize, (StreamEntry, cube_vault::hash::HashKind, u64)>,
    pub bytes: u64,
}

impl HotFile {
    /// Open `dir`'s file for vault `v`; every record must match the vault's stream table, and hot.bin its size.
    pub fn open(dir: &Path, v: &Vault, m: &ModelMeta) -> Result<HotFile> {
        let (s0, n) = expert_range(m)?;
        let js = dir.join("hot.json");
        let j: J = serde_json::from_slice(&std::fs::read(&js).with_context(|| format!("read {}", js.display()))?)?;
        ensure!(j["format"] == 1, "{}: unknown format", js.display());
        let bin = dir.join("hot.bin");
        let len = std::fs::metadata(&bin).with_context(|| format!("{}", bin.display()))?.len();
        let mut at = HashMap::new();
        let mut bytes = 0u64;
        for r in j["streams"].as_array().context("hot.json: no streams")? {
            let g = |k: usize| r[k].as_u64().context("hot.json: bad record");
            let (si, off, padded, hash, dst) = (g(0)? as usize, g(1)?, g(2)?, g(3)?, g(4)?);
            if si < s0 || si >= s0 + n {
                bail!("hot.json: stream {si} is not an expert of this vault: rebuild the NVMe expert file");
            }
            let e = v.stream(si);
            if (e.off, e.padded, e.hash) != (off, padded, hash) {
                bail!("the NVMe expert file was made from another version of this vault (stream {si} differs): rebuild it");
            }
            ensure!(dst + padded <= len, "{} is shorter than its index: rebuild it", bin.display());
            at.insert(si - s0, (StreamEntry { off: dst, size: padded, padded, ..Default::default() }, v.manifest.streams[si].hash_kind, hash));
            bytes += padded;
        }
        Ok(HotFile { path: bin, at, bytes })
    }

    pub fn describe(&self) -> String {
        format!("NVMe expert file: {} experts ({:.1} GB) in {}", self.at.len(), self.bytes as f64 / 1e9, self.path.parent().map(|p| p.display().to_string()).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_merge_rank_and_cover() {
        let p = std::env::temp_dir().join(format!("cube_hot_counts_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let a = Counts { uses: vec![5, 1, 9, 0], reads: vec![2, 1, 0, 0] };
        a.merge_into(&p, "v").unwrap();
        let all = Counts { uses: vec![1, 1, 1, 0], reads: vec![0, 3, 1, 0] }.merge_into(&p, "v").unwrap();
        assert_eq!(all, Counts { uses: vec![6, 2, 10, 0], reads: vec![2, 4, 1, 0] });
        assert_eq!(Counts::load(&p, 4).unwrap(), all);
        assert!(Counts::load(&p, 5).is_err(), "expert count must match the vault");
        // reads first (then uses), ties by index; uses first (then reads)
        assert_eq!(all.ranked("reads"), vec![1, 0, 2, 3]);
        assert_eq!(all.ranked("uses"), vec![2, 0, 1, 3]);
        let held = Counts { uses: vec![0; 4], reads: vec![1, 3, 0, 4] };
        assert!((cover(&[1, 0], &held) - 0.5).abs() < 1e-12);
        let _ = std::fs::remove_file(&p);
    }
}
