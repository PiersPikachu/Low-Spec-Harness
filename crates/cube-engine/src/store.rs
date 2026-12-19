//! Weight residency: pinned streams, a one-ahead prefetch of the next streamed stream, and the MoE expert cache.

use crate::abuf::{AlignedBuf, ALIGN};
use crate::model::{Blob, Timing};
use anyhow::{Context, Result};
use cube_vault::meta::{ModelMeta, Moe};
use cube_vault::stream::StreamEntry;
use cube_vault::Vault;
use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

#[cfg(unix)]
pub fn pread(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}
#[cfg(windows)]
pub fn pread(f: &File, mut off: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, off)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// How streams are read from the data file: unbuffered ("direct": FILE_FLAG_NO_BUFFERING / O_DIRECT) when the OS
/// allows it, in `chunk`-byte pieces spread over `threads` plain threads (never the compute pool). Direct reads skip
/// the OS file cache: a streamed model is larger than the cache can usefully hold, and the cache's extra copy halved
/// the read speed (measured 1,354 MB/s buffered vs 3,370 MB/s direct, 2 threads, on an NVMe, 2026-11-28).
/// Streams are 4096-aligned and padded (vault format), and buffers are [`AlignedBuf`]s, so every direct read is
/// aligned; a stream that is not, or a direct read that fails, is read through the buffered handle instead.
#[derive(Clone)]
pub struct Io {
    buffered: Arc<File>,
    direct: Option<Arc<File>>,
    pub threads: usize,
    pub chunk: usize,
    /// streams read ahead of the one in use
    pub ahead: usize,
}

impl Io {
    pub fn open(path: &std::path::Path, threads: usize, chunk_mb: usize, direct: bool) -> Result<Io> {
        let buffered = Arc::new(File::open(path).with_context(|| format!("cannot open {}", path.display()))?);
        let direct = if direct { open_direct(path).ok().map(Arc::new) } else { None };
        let chunk = (chunk_mb.max(1) << 20).next_multiple_of(ALIGN);
        Ok(Io { buffered, direct, threads: threads.max(1), chunk, ahead: 2 })
    }
    /// From engine options; `direct` asks for the unbuffered handle (used when the OS allows it).
    pub fn for_vault(v: &Vault, o: &crate::Options, direct: bool) -> Result<Io> {
        let mut io = Io::open(&v.data_path(), o.io_threads, o.io_chunk_mb, direct)?;
        io.ahead = o.io_ahead.max(1);
        Ok(io)
    }
    /// The same reader without the unbuffered handle.
    pub fn buffered_only(&self) -> Io {
        Io { direct: None, ..self.clone() }
    }
    pub fn is_direct(&self) -> bool {
        self.direct.is_some()
    }
    pub fn describe(&self) -> String {
        format!("{} reads, {} threads x {} MB, {} ahead", if self.is_direct() { "direct" } else { "buffered" }, self.threads, self.chunk >> 20, self.ahead)
    }

    /// A whole (padded) stream into a fresh buffer.
    pub fn read(&self, e: &StreamEntry, threads: usize) -> Result<AlignedBuf> {
        let mut b = AlignedBuf::new();
        self.read_into(e, threads, &mut b)?;
        Ok(b)
    }

    /// A whole (padded) stream into `buf` (reused: no page faults once it has grown to the largest stream), on up to
    /// `threads` threads.
    pub fn read_into(&self, e: &StreamEntry, threads: usize, buf: &mut AlignedBuf) -> Result<()> {
        let n = e.padded as usize;
        buf.resize(n);
        let aligned = e.off % ALIGN as u64 == 0 && n % ALIGN == 0;
        if let (Some(d), true) = (self.direct.as_deref(), aligned) {
            if read_pieces(d, e.off, buf, self.chunk, threads).is_ok() {
                return Ok(());
            }
        }
        read_pieces(&self.buffered, e.off, buf, self.chunk, threads).with_context(|| format!("stream read at {} ({} bytes)", e.off, n))
    }
}

/// `buf.len()` bytes at `off`, in `chunk` pieces; piece i goes to thread i % threads (the pattern io_probe measured).
fn read_pieces(f: &File, off: u64, buf: &mut [u8], chunk: usize, threads: usize) -> std::io::Result<()> {
    let n = buf.len();
    let threads = threads.max(1).min(n.div_ceil(chunk).max(1));
    if threads == 1 {
        for (i, c) in buf.chunks_mut(chunk).enumerate() {
            pread(f, off + (i * chunk) as u64, c)?;
        }
        return Ok(());
    }
    let mut lanes: Vec<Vec<(u64, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, c) in buf.chunks_mut(chunk).enumerate() {
        lanes[i % threads].push((off + (i * chunk) as u64, c));
    }
    std::thread::scope(|sc| -> std::io::Result<()> {
        let hs: Vec<_> = lanes
            .into_iter()
            .map(|lane| {
                sc.spawn(move || -> std::io::Result<()> {
                    for (o, c) in lane {
                        pread(f, o, c)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for h in hs {
            h.join().map_err(|_| std::io::Error::other("read thread panicked"))??;
        }
        Ok(())
    })
}

#[cfg(windows)]
fn open_direct(p: &std::path::Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000 /* FILE_FLAG_NO_BUFFERING */).open(p)
}
#[cfg(target_os = "linux")]
fn open_direct(p: &std::path::Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(0o40000 /* O_DIRECT */).open(p)
}
#[cfg(not(any(windows, target_os = "linux")))]
fn open_direct(_p: &std::path::Path) -> std::io::Result<File> {
    Err(std::io::Error::other("direct reads not supported here"))
}

pub struct StreamStore {
    io: Io,
    entries: Vec<StreamEntry>,
    pinned: HashMap<usize, Blob>,
    pinned_bytes: u64,
    /// reads in flight, in the order they will be asked for
    pending: std::collections::VecDeque<(usize, JoinHandle<Result<(AlignedBuf, f64)>>)>,
    /// the last streamed blob handed out; reclaimed for reuse once the caller drops it
    inflight: Vec<Blob>,
    spare: Vec<AlignedBuf>,
    /// streams another device holds (a matrix offload's VRAM-resident layers): never read or pinned here
    device: std::collections::HashSet<usize>,
    device_bytes: u64,
    /// the RAM pin budget (bytes), kept so pins can move to other streams when a device takes some
    budget: f64,
    order: Vec<usize>,
}

impl StreamStore {
    /// Pin streams within `budget` bytes: lm_head first, then layers in van der Corput order (any prefix of the order
    /// is spread evenly through the network), as the C engine does.
    pub fn new(v: &Vault, m: &ModelMeta, budget: f64, _kv_bytes: f64, io: Io) -> Result<StreamStore> {
        let entries: Vec<StreamEntry> = (0..v.n_streams()).map(|i| *v.stream(i)).collect();
        let mut order = vec![m.lm_head_stream];
        let mut nb = 1;
        while (1usize << nb) < m.layers {
            nb += 1;
        }
        for k in 0..(1usize << nb) {
            let mut r = 0;
            for q in 0..nb {
                if k & (1 << q) != 0 {
                    r |= 1 << (nb - 1 - q);
                }
            }
            if r < m.layers {
                order.push(r);
            }
        }
        let mut st = StreamStore {
            io,
            entries,
            pinned: HashMap::new(),
            pinned_bytes: 0,
            pending: std::collections::VecDeque::new(),
            inflight: Vec::new(),
            spare: Vec::new(),
            device: Default::default(),
            device_bytes: 0,
            budget,
            order,
        };
        st.fill_pins()?;
        Ok(st)
    }

    /// pin streams in `order` while they fit the budget (skipping pinned and device-held ones)
    fn fill_pins(&mut self) -> Result<()> {
        if self.budget <= 0.0 {
            return Ok(());
        }
        for &s in &self.order.clone() {
            let e = self.entries[s];
            if self.pinned.contains_key(&s) || self.device.contains(&s) || (self.pinned_bytes + e.padded) as f64 > self.budget {
                continue;
            }
            self.pinned.insert(s, Arc::new(self.io.read(&e, self.io.threads)?));
            self.pinned_bytes += e.padded;
        }
        Ok(())
    }

    /// Streams `held` live on another device (VRAM): they are never read here, their RAM pins are released and the
    /// budget goes to the next streams in the pin order, so RAM and VRAM together hold more of the model.
    pub fn hold_on_device(&mut self, held: &[usize]) -> Result<()> {
        for &s in held {
            if self.device.insert(s) {
                self.device_bytes += self.entries[s].padded;
            }
            self.unpin(s);
        }
        self.fill_pins()
    }
    /// bytes of streams held on another device
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes
    }
    /// how this store reads streams
    pub fn io(&self) -> &Io {
        &self.io
    }

    /// After pinning: stream direct or buffered. Auto streams direct when the bytes a token reads from disk (layers +
    /// lm_head not pinned) exceed the RAM the OS file cache could use (available RAM - 1 GB): then the cache cannot hold
    /// them between tokens and only adds a copy; otherwise buffered reads keep the cache's hits.
    pub fn choose_streaming(&mut self, m: &ModelMeta, mode: crate::model::IoMode) {
        use crate::model::IoMode;
        let mut dense: Vec<usize> = (0..m.layers).collect();
        dense.push(m.lm_head_stream);
        dense.dedup();
        let unpinned: u64 = dense.iter().filter(|s| !self.pinned.contains_key(s) && !self.device.contains(s)).map(|&s| self.entries[s].padded).sum();
        let direct = match mode {
            IoMode::Direct => true,
            IoMode::Buffered => false,
            IoMode::Auto => {
                let mut sys = sysinfo::System::new();
                sys.refresh_memory();
                unpinned as f64 > sys.available_memory() as f64 - 1e9
            }
        };
        if !direct {
            self.io = self.io.buffered_only();
        }
    }
    pub fn unpin(&mut self, s: usize) {
        if let Some(b) = self.pinned.remove(&s) {
            self.pinned_bytes -= b.len() as u64;
        }
    }
    pub fn pinned_blob(&self, s: usize) -> Option<Blob> {
        self.pinned.get(&s).cloned()
    }
    /// pinned in RAM or held on a device: no disk read for it
    pub fn is_pinned(&self, s: usize) -> bool {
        self.pinned.contains_key(&s) || self.device.contains(&s)
    }

    /// Stream `s`, then keep the next `upcoming` streams (those not pinned) reading in the background, up to
    /// `io.ahead` reads in flight: with two, the drive starts the stream after next while the next one's last pieces
    /// finish, instead of idling between streams. Returns the blob, bytes read from disk for it (0 when pinned) and
    /// the ms spent waiting for or reading it.
    pub fn get(&mut self, s: usize, upcoming: &[usize]) -> Result<(Blob, u64, f64)> {
        let mut keep = Vec::new();
        for b in self.inflight.drain(..) {
            match Arc::try_unwrap(b) {
                Ok(v) => self.spare.push(v),
                Err(b) => keep.push(b),
            }
        }
        self.inflight = keep;
        let (blob, bytes, read_ms) = if let Some(b) = self.pinned.get(&s) {
            (b.clone(), 0, 0.0)
        } else if self.device.contains(&s) {
            // the device that holds it computes from its own copy: an empty blob, nothing read
            (Arc::new(AlignedBuf::default()), 0, 0.0)
        } else {
            let mut got = None;
            if self.pending.iter().any(|(p, _)| *p == s) {
                // reads started before `s` that were not used (a misprediction) are joined and their buffers reused
                while let Some((ps, h)) = self.pending.pop_front() {
                    let r = h.join().map_err(|_| anyhow::anyhow!("prefetch thread panicked"))?;
                    if ps == s {
                        got = Some(r?);
                        break;
                    }
                    if let Ok((b, _)) = r {
                        self.spare.push(b);
                    }
                }
            } else {
                // nothing in flight for `s`: drop the reads that are no longer predicted
                let mut still = std::collections::VecDeque::new();
                for (ps, h) in self.pending.drain(..) {
                    if upcoming.contains(&ps) {
                        still.push_back((ps, h));
                    } else if let Ok(Ok((b, _))) = h.join() {
                        self.spare.push(b);
                    }
                }
                self.pending = still;
            }
            let (buf, ms) = match got {
                Some(x) => x,
                None => {
                    let t = Instant::now();
                    let mut b = self.spare.pop().unwrap_or_default();
                    self.io.read_into(&self.entries[s], self.io.threads, &mut b)?;
                    (b, t.elapsed().as_secs_f64() * 1e3)
                }
            };
            let a = Arc::new(buf);
            self.inflight.push(a.clone());
            (a, self.entries[s].padded, ms)
        };
        for &nx in upcoming {
            if self.pending.len() >= self.io.ahead {
                break;
            }
            if nx == s || self.is_pinned(nx) || self.pending.iter().any(|(p, _)| *p == nx) {
                continue;
            }
            let io = self.io.clone();
            let e = self.entries[nx];
            let mut b = self.spare.pop().unwrap_or_default();
            self.pending.push_back((
                nx,
                std::thread::spawn(move || {
                    let t = Instant::now();
                    io.read_into(&e, io.threads, &mut b)?;
                    Ok((b, t.elapsed().as_secs_f64() * 1e3))
                }),
            ));
        }
        Ok((blob, bytes, read_ms))
    }
}

/// A second expert tier on another device (gpt-oss experts in VRAM, computed there). Keys are `layer * experts + expert`.
/// The victim of a full tier: lowest score, then least recently used, never a protected one.
pub fn pick_victim<V>(map: &HashMap<usize, V>, protected: &[usize], clock: impl Fn(&V) -> u64, score: &dyn Fn(usize) -> f32) -> Option<usize> {
    map.iter()
        .filter(|(k, _)| !protected.contains(k))
        .min_by(|a, b| score(*a.0).partial_cmp(&score(*b.0)).unwrap_or(std::cmp::Ordering::Equal).then(clock(a.1).cmp(&clock(b.1))).then(a.0.cmp(b.0)))
        .map(|(k, _)| *k)
}
pub trait ExpertDevice: Send {
    fn contains(&self, key: usize) -> bool;
    /// the experts of the call in progress: mark them most recently used, and never evict them until the next call
    fn protect(&mut self, keys: &[usize]);
    /// keep this expert (the device evicts its least recently used one when full); false when it cannot take it
    fn insert(&mut self, key: usize, blob: &[u8]) -> Result<bool> {
        self.insert_scored(key, blob, &|_| 0.0)
    }
    /// keep this expert, evicting the one with the lowest `score` (then the least recently used) when full - but only
    /// when that one scores no higher than this expert; false when it is not taken
    fn insert_scored(&mut self, key: usize, blob: &[u8], score: &dyn Fn(usize) -> f32) -> Result<bool>;
    /// the expert's output for `m` token rows `xs` (m x hidden) into `out` (m x hidden), biases included
    fn run(&mut self, key: usize, xs: &[f32], m: usize, out: &mut [f32]) -> Result<()>;
    fn capacity(&self) -> usize;
    fn describe(&self) -> String;
}

/// RAM cache of expert streams: keeps the most-used experts (frequency with decay, then the most recent).
pub struct ExpertCache {
    /// experts evicted from RAM move here; a hit here is computed on the device
    pub dev: Option<Box<dyn ExpertDevice>>,
    pub dev_hits: u64,
    io: Io,
    s0: usize,
    ne: usize,
    /// index of each layer among the MoE layers (None: dense layer, no experts)
    slots: Vec<Option<usize>>,
    entries: Vec<StreamEntry>,
    /// RAM for cached experts (bytes) and what they take now: the cache is full by bytes, not by a count sized for
    /// the largest expert (compressed experts differ in size)
    budget: u64,
    used: u64,
    /// the mean stored expert size, for `capacity()` (experts that fit in the budget)
    mean: u64,
    /// how often each expert was used, halved every `half_every` lookups (about 32 tokens): which experts RAM and the
    /// device tier keep. LRU alone keeps nothing once a token needs more experts than there are slots (each token's
    /// experts push out the last token's before any is reused); frequency keeps the often-used ones.
    freq: Vec<f32>,
    calls: u64,
    half_every: u64,
    map: HashMap<usize, (Blob, u64)>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    pub read_ms: f64,
    /// next-layer prefetches in flight: key -> reader thread
    pending: HashMap<usize, std::thread::JoinHandle<Result<AlignedBuf>>>,
    /// prefetches started / used by the layer they were predicted for
    pub pf_issued: u64,
    pub pf_used: u64,
    queued: Option<(usize, Vec<usize>)>,
    /// reads in flight at once for one call's misses, issued in file order (1 = strictly one after another)
    pub read_threads: usize,
    /// misses read as part of a larger read (experts next to each other in the file, read as one)
    pub merged: u64,
    /// per expert since load: uses, and reads from disk (NVMe file or vault): what `cube hot-experts` ranks by
    pub uses: Vec<u64>,
    pub reads: Vec<u64>,
    /// the NVMe expert file: its reader and where each expert it holds is in it
    hot: Option<(Io, HashMap<usize, (StreamEntry, cube_vault::hash::HashKind, u64)>)>,
    /// misses read from the NVMe expert file
    pub hot_hits: u64,
    /// reads from the NVMe expert file whose bytes did not match the vault's hash (read from the vault instead)
    pub hot_bad: u64,
    /// the vault reader `warm` uses: unbuffered where the engine reads its pinned streams that way (one pass over most
    /// of the experts would only fill the OS file cache with a second copy)
    warm_io: Option<Io>,
    /// RAM's share of the last warm-up, still arriving (or finished: its report)
    bg: Option<BgFill>,
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        if let Some(b) = &self.bg {
            b.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The misses of one `start_many` call, being read on a background thread.
pub struct MissRead {
    keys: Vec<usize>,
    stamp: u64,
    handle: Option<std::thread::JoinHandle<Result<(Vec<(usize, AlignedBuf)>, f64, u64, u64)>>>,
}

/// Read the experts `miss` (sorted by file offset): neighbours in the file become one read, split afterwards (the same
/// bytes as one read each); up to `threads` reads in flight, issued in file order. Returns the blobs, the reading time
/// (ms) and how many experts came from a merged read.
#[cfg(test)]
fn read_ordered(io: &Io, ents: &[StreamEntry], miss: &[usize], threads: usize) -> Result<(Vec<(usize, AlignedBuf)>, f64, u64)> {
    let items: Vec<(usize, StreamEntry)> = miss.iter().map(|&k| (k, ents[k])).collect();
    read_items(io, &items, threads)
}

/// `read_ordered` for (key, entry) pairs in file order.
fn read_items(io: &Io, items: &[(usize, StreamEntry)], threads: usize) -> Result<(Vec<(usize, AlignedBuf)>, f64, u64)> {
    let t0 = Instant::now();
    let ent: HashMap<usize, StreamEntry> = items.iter().copied().collect();
    let ents = |k: usize| ent[&k];
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for &(k, _) in items {
        match runs.last_mut() {
            Some(r) if { let p = ents(*r.last().unwrap()); p.off + p.padded == ents(k).off } => r.push(k),
            _ => runs.push(vec![k]),
        }
    }
    let merged: u64 = runs.iter().filter(|r| r.len() > 1).map(|r| r.len() as u64).sum();
    let read_run = |r: &Vec<usize>| -> Result<Vec<(usize, AlignedBuf)>> {
        if r.len() == 1 {
            return Ok(vec![(r[0], io.read(&ents(r[0]), 1)?)]);
        }
        let (a, z) = (ents(r[0]), ents(*r.last().unwrap()));
        let span = StreamEntry { off: a.off, size: z.off + z.padded - a.off, padded: z.off + z.padded - a.off, raw: 0, hash: 0 };
        let all = io.read(&span, 1)?;
        Ok(r.iter()
            .map(|&k| {
                let e = ents(k);
                let o = (e.off - a.off) as usize;
                let mut b = AlignedBuf::new();
                b.resize(e.padded as usize);
                b.copy_from_slice(&all[o..o + e.padded as usize]);
                (k, b)
            })
            .collect())
    };
    let mut out = Vec::with_capacity(items.len());
    if threads <= 1 {
        for r in &runs {
            out.extend(read_run(r)?);
        }
    } else {
        std::thread::scope(|sc| -> Result<()> {
            for grp in runs.chunks(threads) {
                let hs: Vec<_> = grp.iter().map(|r| sc.spawn(move || read_run(r))).collect();
                for h in hs {
                    out.extend(h.join().map_err(|_| anyhow::anyhow!("read thread panicked"))??);
                }
            }
            Ok(())
        })?;
    }
    Ok((out, t0.elapsed().as_secs_f64() * 1e3, merged))
}

/// Read `items` (rank order) on `threads` detached workers into a channel for `ExpertCache::take_bg`.
fn spawn_bg_fill(io: Io, items: Vec<(usize, StreamEntry)>, threads: usize) -> BgFill {
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let left: std::collections::HashSet<usize> = items.iter().map(|x| x.0).collect();
    let total = items.len();
    // bounded: a few reads ahead of what decoding has taken (each is one expert in RAM until taken)
    let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, AlignedBuf)>(4 * threads.max(1));
    let items = Arc::new(items);
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for _ in 0..threads.max(1).min(total.max(1)) {
        let (tx, io, items, next, stop) = (tx.clone(), io.clone(), items.clone(), next.clone(), stop.clone());
        let _ = std::thread::Builder::new().name("warm-ram".into()).spawn(move || loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= items.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let (k, e) = items[i];
            let Ok(b) = io.read(&e, 1) else { break };
            if tx.send((k, b)).is_err() {
                break;
            }
        });
    }
    BgFill { rx, stop, left, total, kept: 0, dropped: 0, bytes: 0, t0: Instant::now(), done_ms: None }
}

/// How `ExpertCache::warm` reads and uploads: env CUBE_WARM="threads=N,pool=0|1,upthread=0|1,bg=0|1" (for A/B runs;
/// default 16 reading threads, reused buffers for the VRAM-bound reads, uploads on their own thread, RAM's share in the
/// background).
#[derive(Clone, Copy, Debug)]
pub struct WarmCfg {
    pub threads: usize,
    pub pool: bool,
    pub upthread: bool,
    /// RAM's share is read in the background while decoding starts (rank order, the most used first); 0: before
    pub bg: bool,
}
impl WarmCfg {
    pub fn from_env() -> WarmCfg {
        let mut c = WarmCfg { threads: 16, pool: true, upthread: true, bg: true };
        if let Ok(v) = std::env::var("CUBE_WARM") {
            for kv in v.split(',') {
                let (k, x) = kv.split_once('=').unwrap_or((kv, ""));
                match k.trim() {
                    "threads" => c.threads = x.trim().parse::<usize>().unwrap_or(16).clamp(1, 64),
                    "pool" => c.pool = x.trim() != "0",
                    "upthread" => c.upthread = x.trim() != "0",
                    "bg" => c.bg = x.trim() != "0",
                    _ => {}
                }
            }
        }
        c
    }
}

/// RAM's share of a warm-up, read in the background (rank order) while decoding runs: `start_many` takes what has
/// arrived before each call.
struct BgFill {
    rx: std::sync::mpsc::Receiver<(usize, AlignedBuf)>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    /// keys still to arrive
    left: std::collections::HashSet<usize>,
    total: usize,
    kept: usize,
    dropped: usize,
    bytes: u64,
    t0: Instant,
    /// when the last one arrived (ms after t0)
    done_ms: Option<f64>,
}

/// What one `ExpertCache::warm` did and where its time went. Thread times are summed over the reading threads.
#[derive(Clone, Debug, Default)]
pub struct WarmStats {
    /// experts into the device tier / RAM, bytes read
    pub nd: usize,
    pub nr: usize,
    pub bytes: u64,
    /// wall time
    pub ms: f64,
    pub direct: bool,
    pub threads: usize,
    pub pool: bool,
    pub upthread: bool,
    /// reading threads: in reads, allocating fresh buffers, blocked (pool buffer or full queue)
    pub read_ms: f64,
    pub alloc_ms: f64,
    pub block_ms: f64,
    /// device inserts (uploads)
    pub up_ms: f64,
    /// RAM experts left to the background fill
    pub queued: usize,
}

impl WarmStats {
    pub fn text(&self) -> String {
        format!(
            "experts warmed: {} into VRAM, {} into RAM{} ({:.1} GB {}, {:.1} GB/s) in {:.1} s [{} threads{}{}: thread time read {:.1} s, alloc {:.1} s, blocked {:.1} s; uploads {:.1} s]",
            self.nd,
            self.nr,
            if self.queued > 0 { format!(", {} for RAM in the background", self.queued) } else { String::new() },
            self.bytes as f64 / 1e9,
            if self.direct { "unbuffered" } else { "buffered" },
            self.bytes as f64 / 1e6 / self.ms.max(1e-3),
            self.ms / 1e3,
            self.threads,
            if self.pool { ", reused VRAM buffers" } else { "" },
            if self.upthread { ", upload thread" } else { "" },
            self.read_ms / 1e3,
            self.alloc_ms / 1e3,
            self.block_ms / 1e3,
            self.up_ms / 1e3
        )
    }
}

impl ExpertCache {
    pub fn new(v: &Vault, mo: &Moe, layers: usize, budget: f64, io: Io) -> ExpertCache {
        let nx = mo.n_experts_total(layers);
        let entries: Vec<StreamEntry> = (0..nx).map(|i| *v.stream(mo.expert_stream0 + i)).collect();
        let xsz = entries.iter().map(|e| e.padded).max().unwrap_or(1).max(1);
        let total: u64 = entries.iter().map(|e| e.padded).sum();
        let mean = (total / entries.len().max(1) as u64).max(1);
        // at least one token's experts (top_k of the largest), at most all of them
        let budget = (budget.max(0.0) as u64).max(mo.top_k as u64 * xsz).min(total.max(mo.top_k as u64 * xsz));
        let moe_layers = (0..layers).filter(|&l| mo.slot(l).is_some()).count().max(1) as u64;
        ExpertCache {
            budget,
            used: 0,
            mean,
            freq: vec![0.0; nx],
            calls: 0,
            half_every: moe_layers * 32,
            dev: None,
            dev_hits: 0,
            io,
            s0: mo.expert_stream0,
            ne: mo.experts,
            slots: (0..layers).map(|l| mo.slot(l)).collect(),
            entries,
            map: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            read_ms: 0.0,
            pending: HashMap::new(),
            pf_issued: 0,
            pf_used: 0,
            queued: None,
            read_threads: 8,
            merged: 0,
            uses: vec![0; nx],
            reads: vec![0; nx],
            hot: None,
            hot_hits: 0,
            hot_bad: 0,
            warm_io: None,
            bg: None,
        }
    }

    /// the reader `warm` uses (e.g. the engine's unbuffered vault reader)
    pub fn with_warm_io(mut self, io: Io) -> Self {
        self.warm_io = Some(io);
        self
    }

    /// Read the experts the NVMe expert file holds from it from now on (same bytes, checked when it was opened).
    pub fn attach_hot(&mut self, h: &crate::hot::HotFile, io: Io) {
        self.hot = Some((io, h.at.clone()));
    }

    /// (experts in the NVMe expert file, misses read from it, of those not matching the vault's hash)
    pub fn hot_stats(&self) -> Option<(usize, u64, u64)> {
        self.hot.as_ref().map(|h| (h.1.len(), self.hot_hits, self.hot_bad))
    }

    /// Read the experts `ids` of layer `l` in the background, starting when the next `get_many` has read its own misses
    /// (so the disk serves this layer first), unless held already (RAM, device or in flight).
    pub fn prefetch(&mut self, l: usize, ids: &[usize]) {
        self.queued = Some((l, ids.to_vec()));
    }

    fn start_prefetch(&mut self, l: usize, ids: &[usize]) {
        for &e in ids {
            let k = self.key(l, e);
            if self.map.contains_key(&k) || self.pending.contains_key(&k) || self.dev.as_ref().map_or(false, |d| d.contains(k)) {
                continue;
            }
            let io = self.io.clone();
            let ent = self.entries[k];
            match std::thread::Builder::new().name("expert-prefetch".into()).spawn(move || io.read(&ent, 1)) {
                Ok(h) => {
                    self.pending.insert(k, h);
                    self.pf_issued += 1;
                }
                Err(_) => return,
            }
        }
    }
    /// reads in flight at once for one call's misses (0 = the default, 8)
    pub fn with_read_threads(mut self, n: usize) -> Self {
        self.read_threads = if n == 0 { 8 } else { n };
        self
    }

    /// Attach the NVMe expert file in `dir` (if set): checked against the vault's stream table first.
    pub fn with_hot(mut self, dir: Option<&std::path::Path>, v: &Vault, m: &ModelMeta) -> Result<Self> {
        if let Some(d) = dir {
            let h = crate::hot::HotFile::open(d, v, m)?;
            let io = Io::open(&h.path, 1, 8, false)?;
            self.attach_hot(&h, io);
        }
        Ok(self)
    }

    /// `bytes` more RAM for the cache
    pub fn grow(&mut self, bytes: u64) {
        self.budget += bytes;
    }

    /// RAM handed over to (`delta` > 0) or taken back from (< 0) the cache, e.g. when an output layer moves to VRAM and
    /// its pin is refilled with layers first. Only before experts are cached: nothing is evicted here.
    pub fn resize(&mut self, delta: i64) {
        self.budget = (self.budget as i64 + delta).max(0) as u64;
    }

    /// experts of the mean stored size that fit in the RAM budget
    pub fn capacity(&self) -> usize {
        ((self.budget / self.mean) as usize).min(self.entries.len())
    }

    /// RAM budget and what the cached experts take (bytes)
    pub fn bytes(&self) -> (u64, u64) {
        (self.budget, self.used)
    }

    /// Evict the least used experts (then the least recently used, then the lowest key: the same choice every run; never
    /// one of the call in progress, `stamp`) into
    /// the device tier until `need` more bytes fit - but not one used more often than the newcomer `key`: then false,
    /// and the newcomer is not kept in RAM.
    fn make_room(&mut self, key: usize, need: u64, stamp: u64) -> Result<bool> {
        while self.used + need > self.budget {
            let freq = &self.freq;
            let victim = self
                .map
                .iter()
                .filter(|(_, v)| v.1 < stamp)
                .min_by(|a, b| freq[*a.0].partial_cmp(&freq[*b.0]).unwrap_or(std::cmp::Ordering::Equal).then(a.1 .1.cmp(&b.1 .1)).then(a.0.cmp(b.0)))
                .map(|(k, _)| *k);
            let Some(vk) = victim else { return Ok(false) };
            if self.freq[vk] > self.freq[key] {
                return Ok(false);
            }
            if let Some((vb, _)) = self.map.remove(&vk) {
                self.used -= vb.len() as u64;
                // RAM evicts into the device tier: together they hold more experts than either alone
                let freq = &self.freq;
                if let Some(d) = self.dev.as_mut() {
                    d.insert_scored(vk, &vb, &|k| freq[k])?;
                }
            }
        }
        Ok(true)
    }

    /// the decayed use frequency of every expert (by key): what RAM and the device tier keep
    pub fn freq(&self) -> &[f32] {
        &self.freq
    }

    /// Fill the device tier, then RAM, with the experts ranked by `score` (by key, highest first; ties: lowest key),
    /// and take `score` as the use frequencies. For a cache whose prompt was not read through it (a ledger restore, a
    /// GPU rebuild): otherwise the first decoded tokens fill RAM with whatever they meet and the device tier only gets
    /// what RAM evicts later. The most used go to the device tier, where they are computed on the GPU (faster than the
    /// CPU computes a RAM expert); RAM takes the next ones until its budget is full and drops the ones that rank lower
    /// or sit in the device tier (RAM is looked up first). Both sets are read in one pass in file order (unbuffered
    /// where the engine has such a reader), on worker threads that run ahead of the uploads. Returns (into the device,
    /// into RAM, bytes read, ms, whether the reads were unbuffered).
    pub fn warm(&mut self, score: &[f32]) -> Result<WarmStats> {
        let t0 = Instant::now();
        let n = self.entries.len();
        anyhow::ensure!(score.len() == n, "warm: {} scores for {n} experts", score.len());
        self.freq.copy_from_slice(score);
        let mut order: Vec<usize> = (0..n).filter(|&k| score[k] > 0.0).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        // the device tier: the top of the ranking, as many as it has slots (those it holds already stay)
        let cap = self.dev.as_ref().map_or(0, |d| d.capacity());
        let dev_set: std::collections::HashSet<usize> = order.iter().copied().take(cap).collect();
        // RAM: the next ones until the budget is full
        let mut fill = 0u64;
        let mut keep: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for &k in &order {
            if dev_set.contains(&k) {
                continue;
            }
            let sz = self.entries[k].padded;
            if fill + sz > self.budget {
                break;
            }
            fill += sz;
            keep.insert(k);
        }
        let lower: Vec<usize> = self.map.keys().copied().filter(|k| !keep.contains(k)).collect();
        for k in lower {
            if let Some((b, _)) = self.map.remove(&k) {
                self.used -= b.len() as u64;
            }
        }
        // one pass over both sets in file order: (key, entry, for the device tier)
        let mut items: Vec<(usize, StreamEntry, bool)> = Vec::new();
        for &k in &order {
            if dev_set.contains(&k) {
                if !self.dev.as_ref().map_or(false, |d| d.contains(k)) {
                    items.push((k, self.entries[k], true));
                }
            } else if keep.contains(&k) && !self.map.contains_key(&k) {
                items.push((k, self.entries[k], false));
            }
        }
        items.sort_by_key(|x| x.1.off);
        let cfg = WarmCfg::from_env();
        // a background fill of an earlier warm-up stops here
        if let Some(b) = self.bg.take() {
            b.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // RAM's share in the background (rank order: the most used arrive first); only the device tier's share now
        let bg_items: Vec<(usize, StreamEntry)> = if cfg.bg {
            let rank: HashMap<usize, usize> = order.iter().enumerate().map(|(i, &k)| (k, i)).collect();
            let mut v: Vec<(usize, StreamEntry)> = items.iter().filter(|x| !x.2).map(|x| (x.0, x.1)).collect();
            v.sort_by_key(|x| rank[&x.0]);
            items.retain(|x| x.2);
            v
        } else {
            Vec::new()
        };
        let io = self.warm_io.clone().unwrap_or_else(|| self.io.clone());
        // unbuffered only where every read can be (Io::read_into falls back to buffered for an unaligned stream)
        let direct = io.is_direct() && items.iter().all(|x| x.1.off % ALIGN as u64 == 0 && x.1.padded as usize % ALIGN == 0);
        let workers = cfg.threads.min(items.len().max(1));
        let stamp = self.tick;
        let maxsz = items.iter().map(|x| x.1.padded as usize).max().unwrap_or(0);
        let mut st = WarmStats { direct, threads: workers, pool: cfg.pool, upthread: cfg.upthread, ..Default::default() };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let stop = std::sync::atomic::AtomicBool::new(false);
        // thread time in ns: reading, allocating fresh buffers, blocked (waiting for a pool buffer or a full queue), uploading
        let (t_read, t_alloc, t_block) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
        let ns = |t: Instant| t.elapsed().as_nanos() as u64;
        let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        let ExpertCache { dev, freq, map, used, budget, .. } = self;
        let budget = *budget;
        let freq: &Vec<f32> = freq;
        enum ToMain {
            /// a read for RAM (items index, its own buffer)
            Ram(usize, AlignedBuf),
            /// a read for the device tier (uploaded here when there is no upload thread)
            Dev(usize, AlignedBuf),
            /// refused by the device tier: RAM keeps it if there is room
            Back(usize, AlignedBuf),
        }
        // reused buffers for the reads that only pass through on their way to VRAM (allocated once, faulted in once)
        let (free_tx, free_rx) = std::sync::mpsc::channel::<AlignedBuf>();
        if cfg.pool {
            for _ in 0..2 * workers {
                let _ = free_tx.send(AlignedBuf::zeroed(maxsz));
            }
        }
        let free_rx = std::sync::Mutex::new(free_rx);
        // the device tier goes to the upload thread, or stays with the main loop
        let (mut dev_up, mut dev_main) = if cfg.upthread { (Some(dev), None) } else { (None, Some(dev)) };
        std::thread::scope(|sc| {
            let (main_tx, main_rx) = std::sync::mpsc::sync_channel::<ToMain>(2 * workers);
            let (dev_tx, dev_rx) = std::sync::mpsc::sync_channel::<(usize, AlignedBuf)>(2 * workers);
            let (items, io, next, stop, t_read, t_alloc, t_block, first_err, free_rx) = (&items, &io, &next, &stop, &t_read, &t_alloc, &t_block, &first_err, &free_rx);
            for _ in 0..workers {
                let (main_tx, dev_tx) = (main_tx.clone(), dev_tx.clone());
                let upthread = cfg.upthread;
                let pool = cfg.pool;
                sc.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= items.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        let (_, e, to_dev) = items[i];
                        let mut buf = if to_dev && pool {
                            let t = Instant::now();
                            let got = free_rx.lock().ok().and_then(|r| r.recv().ok());
                            t_block.fetch_add(ns(t), std::sync::atomic::Ordering::Relaxed);
                            match got {
                                Some(b) => b,
                                None => break,
                            }
                        } else {
                            let t = Instant::now();
                            let mut b = AlignedBuf::new();
                            b.resize(e.padded as usize);
                            t_alloc.fetch_add(ns(t), std::sync::atomic::Ordering::Relaxed);
                            b
                        };
                        let t = Instant::now();
                        if let Err(err) = io.read_into(&e, 1, &mut buf) {
                            first_err.lock().unwrap().get_or_insert(err);
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        t_read.fetch_add(ns(t), std::sync::atomic::Ordering::Relaxed);
                        let t = Instant::now();
                        let sent = if !to_dev {
                            main_tx.send(ToMain::Ram(i, buf)).is_ok()
                        } else if upthread {
                            dev_tx.send((i, buf)).is_ok()
                        } else {
                            main_tx.send(ToMain::Dev(i, buf)).is_ok()
                        };
                        t_block.fetch_add(ns(t), std::sync::atomic::Ordering::Relaxed);
                        if !sent {
                            break;
                        }
                    }
                });
            }
            drop(dev_tx);
            // the upload thread: the device tier's inserts, apart from the reads and RAM's inserts
            let up = cfg.upthread.then(|| {
                let (main_tx, free_tx) = (main_tx.clone(), free_tx.clone());
                let pool = cfg.pool;
                let dev = dev_up.take().expect("device tier for the upload thread");
                sc.spawn(move || -> (usize, u64, u64) {
                    let (mut nd, mut bytes, mut t_up) = (0usize, 0u64, 0u64);
                    for (i, b) in dev_rx.iter() {
                        let k = items[i].0;
                        bytes += b.len() as u64;
                        let t = Instant::now();
                        let took = match dev.as_mut().map(|d| d.insert_scored(k, &b, &|x| freq[x])) {
                            Some(Ok(t)) => t,
                            Some(Err(err)) => {
                                first_err.lock().unwrap().get_or_insert(err);
                                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                            None => false,
                        };
                        t_up += ns(t);
                        if took {
                            nd += 1;
                            if pool {
                                let _ = free_tx.send(b);
                            }
                        } else if pool {
                            // RAM keeps its own copy; the pool buffer goes back
                            let mut own = AlignedBuf::new();
                            own.resize(b.len());
                            own.copy_from_slice(&b);
                            let _ = free_tx.send(b);
                            let _ = main_tx.send(ToMain::Back(i, own));
                        } else {
                            let _ = main_tx.send(ToMain::Back(i, b));
                        }
                    }
                    (nd, bytes, t_up)
                })
            });
            drop(main_tx);
            // RAM's inserts (and the uploads when there is no upload thread)
            {
                let free_tx = free_tx;
                let keep_ram = |i: usize, b: AlignedBuf, map: &mut HashMap<usize, (Blob, u64)>, used: &mut u64| {
                    if *used + b.len() as u64 > budget {
                        return false;
                    }
                    *used += b.len() as u64;
                    map.insert(items[i].0, (Arc::new(b), stamp));
                    true
                };
                for m in main_rx.iter() {
                    match m {
                        ToMain::Ram(i, b) => {
                            st.bytes += b.len() as u64;
                            st.nr += keep_ram(i, b, map, used) as usize;
                        }
                        ToMain::Back(i, b) => {
                            st.nr += keep_ram(i, b, map, used) as usize;
                        }
                        ToMain::Dev(i, b) => {
                            st.bytes += b.len() as u64;
                            let t = Instant::now();
                            let took = match dev_main.as_mut().and_then(|d| d.as_mut()).map(|d| d.insert_scored(items[i].0, &b, &|x| freq[x])) {
                                Some(Ok(t)) => t,
                                Some(Err(err)) => {
                                    first_err.lock().unwrap().get_or_insert(err);
                                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                                None => false,
                            };
                            st.up_ms += t.elapsed().as_secs_f64() * 1e3;
                            if took {
                                st.nd += 1;
                                if cfg.pool {
                                    let _ = free_tx.send(b);
                                }
                            } else if cfg.pool {
                                let mut own = AlignedBuf::new();
                                own.resize(b.len());
                                own.copy_from_slice(&b);
                                let _ = free_tx.send(b);
                                st.nr += keep_ram(i, own, map, used) as usize;
                            } else {
                                st.nr += keep_ram(i, b, map, used) as usize;
                            }
                        }
                    }
                }
                // free_tx dropped here: a worker waiting for a pool buffer wakes up
            }
            if let Some(h) = up {
                if let Ok((nd, bytes, t_up)) = h.join() {
                    st.nd += nd;
                    st.bytes += bytes;
                    st.up_ms += t_up as f64 / 1e6;
                }
            }
        });
        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        if !bg_items.is_empty() {
            st.queued = bg_items.len();
            self.bg = Some(spawn_bg_fill(io, bg_items, cfg.threads));
        }
        st.ms = t0.elapsed().as_secs_f64() * 1e3;
        st.read_ms = t_read.into_inner() as f64 / 1e6;
        st.alloc_ms = t_alloc.into_inner() as f64 / 1e6;
        st.block_ms = t_block.into_inner() as f64 / 1e6;
        self.read_ms += st.ms;
        Ok(st)
    }

    /// Keep what the background fill has read so far (all of it, waiting, when `wait`): into RAM where it still fits
    /// (evicting less used experts, as a read would), dropped when held already or ranked below everything in RAM.
    fn take_bg(&mut self, wait: bool) {
        let Some(mut b) = self.bg.take() else { return };
        if b.done_ms.is_some() {
            self.bg = Some(b);
            return;
        }
        let mut got: Vec<(usize, AlignedBuf)> = Vec::new();
        if wait {
            got.extend(b.rx.iter());
        } else {
            got.extend(b.rx.try_iter());
        }
        let stamp = self.tick;
        for (k, buf) in got {
            b.left.remove(&k);
            b.bytes += buf.len() as u64;
            let held = self.map.contains_key(&k) || self.dev.as_ref().map_or(false, |d| d.contains(k));
            if held || !self.make_room(k, buf.len() as u64, stamp + 1).unwrap_or(false) {
                b.dropped += 1;
                continue;
            }
            self.used += buf.len() as u64;
            self.map.insert(k, (Arc::new(buf), stamp));
            b.kept += 1;
        }
        // finished: every key arrived, or the reader stopped (its channel closed)
        let closed = matches!(b.rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected));
        if b.left.is_empty() || closed {
            b.done_ms = Some(b.t0.elapsed().as_secs_f64() * 1e3);
        }
        self.bg = Some(b);
    }

    /// Wait for the background fill to finish and keep what it read (tests, checks).
    pub fn warm_wait(&mut self) {
        self.take_bg(true);
    }

    /// The background fill: "RAM fill: kept/total ... in X s" (None: no fill since the last warm-up).
    pub fn warm_status(&self) -> Option<String> {
        let b = self.bg.as_ref()?;
        Some(match b.done_ms {
            Some(ms) => format!("background RAM fill: {} of {} experts kept ({} dropped, {:.1} GB) in {:.1} s", b.kept, b.total, b.dropped, b.bytes as f64 / 1e9, ms / 1e3),
            None => format!("background RAM fill: {} of {} experts so far", b.kept, b.total),
        })
    }

    /// After `warm`: (device-held experts, RAM experts, held by both, device experts ranked below a RAM expert)
    pub fn placement(&self) -> (usize, usize, usize, usize) {
        let dev: Vec<usize> = (0..self.entries.len()).filter(|&k| self.dev.as_ref().map_or(false, |d| d.contains(k))).collect();
        let both = self.map.keys().filter(|k| dev.contains(k)).count();
        let top_ram = self.map.keys().map(|&k| self.freq[k]).fold(f32::MIN, f32::max);
        let below = dev.iter().filter(|&&k| self.freq[k] < top_ram).count();
        (dev.len(), self.map.len(), both, below)
    }

    /// expert uses (frequency); every `half_every` calls all counts halve, so the cache follows what is used now
    fn count(&mut self, keys: &[usize]) {
        for &k in keys {
            self.freq[k] += 1.0;
        }
        self.calls += 1;
        if self.calls % self.half_every == 0 {
            self.freq.iter_mut().for_each(|f| *f *= 0.5);
        }
    }
    pub fn first_stream(&self) -> usize {
        self.s0
    }

    /// cache key of expert e of layer l (= its index among the expert streams); l must be a MoE layer
    pub fn key(&self, l: usize, e: usize) -> usize {
        self.slots[l].expect("expert of a dense layer") * self.ne + e
    }

    /// The experts `ids` of layer `l`: `Some(blob)` in RAM (misses are read in parallel), `None` = held by the device tier.
    /// Experts used by this call are never evicted by it.
    pub fn get_many(&mut self, _v: &Vault, l: usize, ids: &[usize], t: &mut Timing) -> Result<Vec<Option<Blob>>> {
        let (now, r) = self.start_many(l, ids);
        let mut fresh = self.finish_many(l, r, t)?;
        Ok(now.into_iter().zip(ids).map(|(x, &e)| x.unwrap_or_else(|| fresh.remove(&self.key(l, e)))).collect())
    }

    /// Start a call: for each of `ids`, `Some(Some(blob))` in RAM, `Some(None)` held by the device tier, `None` a miss,
    /// read in the background (file order) until `finish_many`; compute the others meanwhile. Experts used by this call
    /// are never evicted by it.
    pub fn start_many(&mut self, l: usize, ids: &[usize]) -> (Vec<Option<Option<Blob>>>, MissRead) {
        self.take_bg(false);
        self.tick += 1;
        let stamp = self.tick;
        let keys: Vec<usize> = ids.iter().map(|&e| self.key(l, e)).collect();
        self.count(&keys);
        let on_dev = |k: &usize, s: &Self| !s.map.contains_key(k) && s.dev.as_ref().map_or(false, |d| d.contains(*k));
        if let Some(d) = self.dev.as_mut() {
            d.protect(&keys);
        }
        let ndev = keys.iter().filter(|k| on_dev(k, self)).count();
        self.dev_hits += ndev as u64;
        let miss_all: Vec<usize> = keys.iter().copied().filter(|k| !self.map.contains_key(k) && !on_dev(k, self)).collect();
        self.hits += (keys.len() - miss_all.len()) as u64;
        self.misses += miss_all.len() as u64;
        for &k in &keys {
            self.uses[k] += 1;
        }
        for &k in &miss_all {
            self.reads[k] += 1;
        }
        // in flight from the previous layer's prediction: joined in finish_many instead of read again
        let mut miss: Vec<usize> = miss_all.iter().copied().filter(|k| !self.pending.contains_key(k)).collect();
        miss.sort_by_key(|&k| self.entries[k].off);
        miss.dedup();
        for k in &keys {
            if let Some(x) = self.map.get_mut(k) {
                x.1 = stamp;
            }
        }
        let now: Vec<Option<Option<Blob>>> = keys
            .iter()
            .map(|k| match self.map.get(k) {
                Some(x) => Some(Some(x.0.clone())),
                None if on_dev(k, self) => Some(None),
                None => None,
            })
            .collect();
        // misses the NVMe expert file holds are read from it, at the same time as the rest from the vault
        // check of a copy read from the NVMe file: (vault entry, hash kind, vault hash)
        type Check = HashMap<usize, (StreamEntry, cube_vault::hash::HashKind, u64)>;
        let (hot_items, cold, check): (Vec<(usize, StreamEntry)>, Vec<(usize, StreamEntry)>, Check) = match &self.hot {
            Some((_, at)) => {
                let (h, c): (Vec<usize>, Vec<usize>) = miss.iter().partition(|k| at.contains_key(k));
                let mut hi: Vec<(usize, StreamEntry)> = h.iter().map(|k| (*k, at[k].0)).collect();
                hi.sort_by_key(|x| x.1.off);
                let check: Check = h.iter().map(|k| (*k, (self.entries[*k], at[k].1, at[k].2))).collect();
                (hi, c.into_iter().map(|k| (k, self.entries[k])).collect(), check)
            }
            None => (vec![], miss.iter().map(|&k| (k, self.entries[k])).collect(), HashMap::new()),
        };
        self.hot_hits += hot_items.len() as u64;
        let handle = (!miss.is_empty()).then(|| {
            let (io, th) = (self.io.clone(), self.read_threads);
            let hot_io = self.hot.as_ref().map(|h| h.0.clone());
            std::thread::spawn(move || -> Result<(Vec<(usize, AlignedBuf)>, f64, u64, u64)> {
                if hot_items.is_empty() {
                    let (a, ms, mg) = read_items(&io, &cold, th)?;
                    return Ok((a, ms, mg, 0));
                }
                let hio = hot_io.expect("NVMe items without the file");
                std::thread::scope(|sc| {
                    let h = sc.spawn(|| -> Result<(Vec<(usize, AlignedBuf)>, f64, u64, u64)> {
                        let (mut b, ms, mg) = read_items(&hio, &hot_items, th)?;
                        // every copy against the vault's hash; a mismatch is read from the vault instead
                        let mut bad = 0;
                        for (k, buf) in b.iter_mut() {
                            let (e, kind, hash) = check[k];
                            if kind.of(buf) != hash {
                                bad += 1;
                                *buf = io.read(&e, 1)?;
                            }
                        }
                        Ok((b, ms, mg, bad))
                    });
                    let (mut a, ms, mg) = if cold.is_empty() { (vec![], 0.0, 0) } else { read_items(&io, &cold, th)? };
                    let (b, ms2, mg2, bad) = h.join().map_err(|_| anyhow::anyhow!("read thread panicked"))??;
                    a.extend(b);
                    Ok((a, ms.max(ms2), mg + mg2, bad))
                })
            })
        });
        (now, MissRead { keys, stamp, handle })
    }

    /// Finish a call: wait for its misses (their reading time counts as `read_ms`, the wait for them as `wait_ms`), keep them in RAM
    /// (or the device tier), and return them by key.
    pub fn finish_many(&mut self, l: usize, r: MissRead, t: &mut Timing) -> Result<HashMap<usize, Blob>> {
        let MissRead { keys, stamp, handle } = r;
        let got = match handle {
            Some(h) => {
                // the time compute waits for these reads (less than their reading time when it overlapped)
                let tw = Instant::now();
                let joined = h.join();
                t.wait_ms += tw.elapsed().as_secs_f64() * 1e3;
                let (got, ms, merged, bad) = joined.map_err(|_| anyhow::anyhow!("read thread panicked"))??;
                self.read_ms += ms;
                t.read_ms += ms;
                self.merged += merged;
                self.hot_bad += bad;
                got
            }
            None => vec![],
        };
        if let Some((pl, ids)) = self.queued.take() {
            self.start_prefetch(pl, &ids);
        }
        let mut fresh: HashMap<usize, Blob> = HashMap::new();
        for (k, b) in got {
            t.bytes_read += b.len() as u64;
            fresh.insert(k, Arc::new(b));
        }
        // this layer's prefetches: used ones join the fresh reads, mispredicted ones go into RAM after them (oldest)
        let mine: Vec<usize> = self.pending.keys().copied().filter(|k| Some(k / self.ne) == self.slots[l]).collect();
        let mut extra: Vec<(usize, Blob)> = Vec::new();
        if !mine.is_empty() {
            let tw = Instant::now();
            for k in mine {
                let h = self.pending.remove(&k).unwrap();
                let b = Arc::new(h.join().map_err(|_| anyhow::anyhow!("prefetch thread panicked"))??);
                t.bytes_read += b.len() as u64;
                if keys.contains(&k) {
                    self.pf_used += 1;
                    fresh.insert(k, b);
                } else {
                    extra.push((k, b));
                }
            }
            let w = tw.elapsed().as_secs_f64() * 1e3;
            self.read_ms += w;
            t.read_ms += w;
            t.wait_ms += w;
        }
        // into RAM in the order of the call's keys (as before reads were ordered by file offset)
        let order: Vec<usize> = keys.iter().copied().filter(|k| fresh.contains_key(k)).fold(Vec::new(), |mut v, k| {
            if !v.contains(&k) {
                v.push(k);
            }
            v
        });
        for k in order {
            let b = fresh[&k].clone();
            if !self.make_room(k, b.len() as u64, stamp)? {
                // not kept in RAM (only this call's experts there, or all used more often): the device tier may take it
                let freq = &self.freq;
                if let Some(d) = self.dev.as_mut() {
                    d.insert_scored(k, &b, &|x| freq[x])?;
                }
                continue;
            }
            self.used += b.len() as u64;
            self.map.insert(k, (b, stamp));
        }
        for (k, b) in extra {
            if !self.make_room(k, b.len() as u64, stamp)? {
                continue;
            }
            self.used += b.len() as u64;
            self.map.insert(k, (b, stamp - 1));
        }
        Ok(fresh)
    }
}

#[cfg(test)]
mod io_tests {
    use super::*;
    use std::io::Write;

    fn file_with(len: usize) -> (std::path::PathBuf, Vec<u8>) {
        let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let p = std::env::temp_dir().join(format!("cube_io_test_{}_{len}.bin", std::process::id()));
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        (p, data)
    }

    #[test]
    fn direct_and_buffered_reads_return_the_file_bytes() {
        let (p, data) = file_with(6 << 20);
        let aligned = StreamEntry { off: 4096, padded: (3 << 20) + 8192, ..Default::default() };
        let unaligned = StreamEntry { off: 100, padded: 5000, ..Default::default() };
        for (threads, chunk_mb, direct) in [(4, 1, true), (8, 1, true), (1, 1, true), (3, 2, false)] {
            let io = Io::open(&p, threads, chunk_mb, direct).unwrap();
            if direct && cfg!(target_os = "linux") {
                assert!(io.is_direct(), "O_DIRECT should open on this filesystem");
            }
            let mut b = AlignedBuf::new();
            for e in [aligned, unaligned, aligned] {
                io.read_into(&e, threads, &mut b).unwrap();
                let (o, n) = (e.off as usize, e.padded as usize);
                assert_eq!(b.len(), n);
                assert!(b[..] == data[o..o + n], "threads={threads} chunk={chunk_mb} direct={direct} off={o}");
            }
            assert_eq!(&io.read(&unaligned, 2).unwrap()[..], &data[100..5100]);
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn ordered_expert_reads_merge_neighbours_and_return_each_experts_bytes() {
        let (p, data) = file_with(1 << 20);
        // experts 0,1,2 back to back in the file, 3 apart, 4 right after 3; 5 not asked for
        let ents: Vec<StreamEntry> = [(0u64, 1000u64), (1000, 3000), (4000, 500), (9000, 2048), (11048, 777), (20000, 100)]
            .iter()
            .map(|&(off, n)| StreamEntry { off, size: n, padded: n, ..Default::default() })
            .collect();
        for threads in [1, 2, 8] {
            let io = Io::open(&p, 1, 1, false).unwrap();
            // file order, as start_many sorts them
            let (got, _, merged) = read_ordered(&io, &ents, &[0, 1, 2, 3, 4], threads).unwrap();
            assert_eq!(merged, 5, "runs [0,1,2] and [3,4] are read as two reads");
            assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4], "threads={threads}");
            for (k, b) in &got {
                let (o, n) = (ents[*k].off as usize, ents[*k].padded as usize);
                assert!(b[..] == data[o..o + n], "expert {k} threads={threads}");
            }
            let (got, _, merged) = read_ordered(&io, &ents, &[1, 3, 5], threads).unwrap();
            assert_eq!(merged, 0, "no neighbours");
            assert!(got.iter().all(|(k, b)| b[..] == data[ents[*k].off as usize..(ents[*k].off + ents[*k].padded) as usize]));
        }
        let _ = std::fs::remove_file(&p);
    }
}

#[cfg(test)]
mod ahead_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_ahead_follows_hints_recovers_from_mispredictions_and_returns_the_right_bytes() {
        let n = 64 * 1024;
        let data: Vec<u8> = (0..4 * n).map(|i| (i / n * 37 + i % 251) as u8).collect();
        let p = std::env::temp_dir().join(format!("cube_ahead_test_{}.bin", std::process::id()));
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let entries: Vec<StreamEntry> = (0..4).map(|i| StreamEntry { off: (i * n) as u64, padded: n as u64, ..Default::default() }).collect();
        let mut io = Io::open(&p, 2, 1, true).unwrap();
        io.ahead = 2;
        let mut st = StreamStore { io, entries, pinned: HashMap::new(), pinned_bytes: 0, pending: std::collections::VecDeque::new(), inflight: Vec::new(), spare: Vec::new(), device: Default::default(), device_bytes: 0, budget: 0.0, order: Vec::new() };
        let check = |b: &Blob, s: usize| assert!(b[..] == data[s * n..(s + 1) * n], "stream {s}");
        let pend = |st: &StreamStore| st.pending.iter().map(|x| x.0).collect::<Vec<_>>();
        let (b, by, _) = st.get(0, &[1, 2]).unwrap(); // nothing in flight: read 0 now, start 1 and 2
        check(&b, 0);
        assert_eq!(by, n as u64);
        assert_eq!(pend(&st), vec![1, 2]);
        let (b, _, _) = st.get(2, &[3]).unwrap(); // 1 was not used: joined and recycled; 2 from the prefetch
        check(&b, 2);
        assert_eq!(pend(&st), vec![3]);
        let (b, _, _) = st.get(0, &[1]).unwrap(); // 0 not in flight, 3 no longer predicted: dropped; 0 read now
        check(&b, 0);
        assert_eq!(pend(&st), vec![1]);
        let (b, _, _) = st.get(1, &[1, 2, 3]).unwrap(); // from the prefetch; refill skips the stream in use
        check(&b, 1);
        assert_eq!(pend(&st), vec![2, 3]);
        assert!(st.pending.len() <= st.io.ahead);
        for s in [2, 3] {
            let (b, _, _) = st.get(s, &[]).unwrap();
            check(&b, s);
        }
        assert!(st.pending.is_empty());
        let _ = std::fs::remove_file(&p);
    }
}
