//! `cube pcie [MB]`: host <-> VRAM copy rates on this machine with nothing else running, so a slow upload rate seen
//! inside the device forward can be put down to the link or to contention. Pinned buffers (page-locked, as the
//! expert loader uses), one or two non-blocking streams, GPU-event timing; plus the PCIe link nvidia-smi reports
//! while copies are running (an idle link drops to a lower generation).
use super::rebuild::ce;
use super::*;
use cudarc::driver::sys::{CUevent, CUevent_flags, CUstream};
use std::time::Instant;

struct Bufs {
    h: *mut c_void,
    d: CUdeviceptr,
    s: [CUstream; 2],
    e: [CUevent; 2],
}

impl Drop for Bufs {
    fn drop(&mut self) {
        unsafe {
            for s in self.s {
                let _ = cu::stream::synchronize(s);
                let _ = cu::stream::destroy(s);
            }
            for e in self.e {
                let _ = cu::event::destroy(e);
            }
            if self.d != 0 {
                let _ = cu::free_sync(self.d);
            }
            if !self.h.is_null() {
                let _ = cu::free_host(self.h);
            }
        }
    }
}

/// Copy rates (GB/s, 1e9 bytes) for `mb` MiB transfers; returns the report.
pub fn pcie_test(mb: usize) -> Result<String> {
    let g = gpu().context("no CUDA GPU")?;
    ce(g.ctx.bind_to_thread())?;
    let n = mb.max(64) << 20;
    let mut b = Bufs { h: std::ptr::null_mut(), d: 0, s: [std::ptr::null_mut(); 2], e: [std::ptr::null_mut(); 2] };
    b.h = unsafe { cu::malloc_host(n, 0) }.map_err(|e| anyhow!("pinned RAM ({} MiB): {e:?}", n >> 20))?;
    b.d = unsafe { cu::malloc_sync(n) }.map_err(|e| anyhow!("VRAM ({} MiB): {e:?}", n >> 20))?;
    for s in b.s.iter_mut() {
        *s = ce(cu::stream::create(cu::stream::StreamKind::NonBlocking))?;
    }
    for e in b.e.iter_mut() {
        *e = ce(cu::event::create(CUevent_flags::CU_EVENT_DEFAULT))?;
    }
    let host = unsafe { std::slice::from_raw_parts_mut(b.h as *mut u8, n) };
    for (i, x) in host.iter_mut().enumerate() {
        *x = (i * 131 + 7) as u8;
    }
    let (h, d, s0, s1, e0, e1) = (b.h as usize, b.d, b.s[0], b.s[1], b.e[0], b.e[1]);
    let hs = |off: usize, len: usize| unsafe { std::slice::from_raw_parts((h + off) as *const u8, len) };
    // GPU-timed work on stream 0
    let timed = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        ce(unsafe { cu::event::record(e0, s0) })?;
        f()?;
        ce(unsafe { cu::event::record(e1, s0) })?;
        ce(unsafe { cu::event::synchronize(e1) })?;
        Ok(ce(unsafe { cu::event::elapsed(e0, e1) })? as f64)
    };
    let gbs = |bytes: usize, ms: f64| bytes as f64 / 1e6 / ms;
    let mut out = format!("PCIE copy rates on {} ({} MiB pinned buffer, GB/s = 1e9 bytes/s)\n", g.name, n >> 20);
    // warm-up
    ce(unsafe { cu::memcpy_htod_async(d, hs(0, 64 << 20), s0) })?;
    ce(unsafe { cu::stream::synchronize(s0) })?;

    // 1. one large upload, three times
    let mut r = Vec::new();
    for _ in 0..3 {
        r.push(gbs(n, timed(&|| ce(unsafe { cu::memcpy_htod_async(d, hs(0, n), s0) }))?));
    }
    out += &format!("  pinned RAM -> VRAM, one {} MiB copy, 3 runs: {}\n", n >> 20, r.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(", "));

    // 2. expert-sized pieces (12.7 MB, the measured mean expert upload) back to back on one stream
    let piece = 12_700_000usize;
    let k = n / piece;
    let ms = timed(&|| {
        for i in 0..k {
            ce(unsafe { cu::memcpy_htod_async(d + (i * piece) as u64, hs(i * piece, piece), s0) })?;
        }
        Ok(())
    })?;
    out += &format!("  pinned RAM -> VRAM, {k} expert-sized copies of 12.7 MB on one stream: {:.2}\n", gbs(k * piece, ms));

    // 3. two streams at once, each half the buffer (host clock: both streams finished)
    let half = n / 2;
    let t = Instant::now();
    ce(unsafe { cu::memcpy_htod_async(d, hs(0, half), s0) })?;
    ce(unsafe { cu::memcpy_htod_async(d + half as u64, hs(half, half), s1) })?;
    ce(unsafe { cu::stream::synchronize(s0) })?;
    ce(unsafe { cu::stream::synchronize(s1) })?;
    out += &format!("  pinned RAM -> VRAM, two streams at once ({} MiB each): {:.2} combined\n", half >> 20, gbs(n, t.elapsed().as_secs_f64() * 1e3));

    // 4. download
    let q = n / 4;
    let ms = timed(&|| ce(unsafe { cu::memcpy_dtoh_async(std::slice::from_raw_parts_mut(h as *mut u8, q), d, s0) }))?;
    out += &format!("  VRAM -> pinned RAM, one {} MiB copy: {:.2}\n", q >> 20, gbs(q, ms));

    // 5. upload and download at once (one copy engine each way, or shared)
    let t = Instant::now();
    ce(unsafe { cu::memcpy_htod_async(d, hs(0, q), s0) })?;
    ce(unsafe { cu::memcpy_dtoh_async(std::slice::from_raw_parts_mut((h + half) as *mut u8, q), d + half as u64, s1) })?;
    ce(unsafe { cu::stream::synchronize(s0) })?;
    ce(unsafe { cu::stream::synchronize(s1) })?;
    out += &format!("  upload + download at once ({} MiB each): {:.2} combined\n", q >> 20, gbs(2 * q, t.elapsed().as_secs_f64() * 1e3));

    // 6. pageable source (an ordinary Vec), synchronous
    let v: Vec<u8> = hs(0, q).to_vec();
    let t = Instant::now();
    ce(unsafe { cu::memcpy_htod_sync(d, &v[..]) })?;
    out += &format!("  pageable RAM -> VRAM, one {} MiB copy: {:.2}\n", q >> 20, gbs(q, t.elapsed().as_secs_f64() * 1e3));

    // 7. the link while copies run
    for _ in 0..8 {
        ce(unsafe { cu::memcpy_htod_async(d, hs(0, n), s1) })?;
    }
    std::thread::sleep(std::time::Duration::from_millis(200));
    let smi = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max", "--format=csv,noheader"])
        .output();
    ce(unsafe { cu::stream::synchronize(s1) })?;
    match smi {
        Ok(o) if o.status.success() => {
            let t = String::from_utf8_lossy(&o.stdout);
            let f: Vec<&str> = t.trim().split(',').map(|x| x.trim()).collect();
            if f.len() == 4 {
                out += &format!("  PCIe link during copies (nvidia-smi): gen {} of max {}, width x{} of max x{}\n", f[0], f[1], f[2], f[3]);
            } else {
                out += &format!("  PCIe link during copies (nvidia-smi): {}\n", t.trim());
            }
        }
        Ok(o) => out += &format!("  PCIe link: nvidia-smi failed: {}\n", String::from_utf8_lossy(&o.stderr).trim()),
        Err(e) => out += &format!("  PCIe link: nvidia-smi not run ({e})\n"),
    }
    Ok(out)
}
