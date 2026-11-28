"""io_probe.py -- read-only: how fast can the engine's stream reads go on this drive, and what limits them?
Reads the real layer streams of a vault (offsets/sizes from vault.idx or the v8 STRM table) in several modes,
each mode on its own streams (so no mode reads pages another one just cached):
  engine today   buffered (through the Windows file cache), 2 threads, one big read per half-stream
  buffered xN    buffered, N threads, 8 MB reads
  direct xN      FILE_FLAG_NO_BUFFERING (what the harness's drive test uses), N threads, 8 MB reads
  python vault_dir [--gb-per-mode 2.5]   prints MB/s per mode and the implied seconds per token."""
import argparse, json, mmap, os, struct, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CH = 8 << 20
WIN = os.name == 'nt'

if WIN:
    import ctypes
    import ctypes.wintypes as W
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateFileW.restype = W.HANDLE
    k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, ctypes.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    k32.ReadFile.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD), ctypes.c_void_p]
    k32.CloseHandle.argtypes = [W.HANDLE]

    class OV(ctypes.Structure):
        _fields_ = [('Internal', ctypes.c_void_p), ('InternalHigh', ctypes.c_void_p),
                    ('Offset', W.DWORD), ('OffsetHigh', W.DWORD), ('hEvent', W.HANDLE)]

    def open_(path, direct):
        h = k32.CreateFileW(path, 0x80000000, 1, None, 3, 0x20000000 if direct else 0x80, None)
        if h in (None, W.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), f'CreateFileW {path}')
        return h

    def read_at(h, buf, n, off):
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        done = 0
        while done < n:
            ov = OV(0, 0, (off + done) & 0xFFFFFFFF, (off + done) >> 32, None)
            got = W.DWORD(0)
            k = min(n - done, 1 << 30)
            if not k32.ReadFile(h, addr + done, k, ctypes.byref(got), ctypes.byref(ov)) or got.value == 0:
                raise OSError(ctypes.get_last_error(), f'ReadFile at {off + done}')
            done += got.value

    def close_(h):
        k32.CloseHandle(h)
else:                                                       # for testing the scheduling on Linux
    def open_(path, direct):
        return os.open(path, os.O_RDONLY)

    def read_at(h, buf, n, off):
        done = 0
        while done < n:
            b = os.pread(h, n - done, off + done)
            if not b:
                raise OSError('EOF')
            buf[done:done + len(b)] = b
            done += len(b)

    def close_(h):
        os.close(h)


def layer_streams(v):
    """[(offset, padded)] of the layer streams, from vault.idx (v3-v7) or the STRM section (v8)."""
    idx = os.path.join(v, 'vault.idx')
    if os.path.exists(idx):
        out, layers = {}, None
        for l in open(idx, encoding='utf-8', errors='replace'):
            p = l.split()
            if len(p) == 7 and p[0] == 'stream':
                out[int(p[1])] = (int(p[2]), int(p[4]))
            elif len(p) == 2 and p[0] == 'layers':
                layers = int(p[1])
        return [out[i] for i in range(layers)], os.path.join(v, 'vault.bin')
    cv8 = os.path.join(v, 'vault.cv8')
    with open(cv8, 'rb') as f:
        h = f.read(64)
        tab_off, n = struct.unpack('<QI', h[16:28])
        f.seek(tab_off)
        tab = f.read(32 * n)
        for i in range(n):
            tag, _fl, off, ln, _x = struct.unpack('<4sIQQQ', tab[32 * i:32 * i + 32])
            if tag == b'STRM':
                f.seek(off)
                b = f.read(ln)
                ents = [struct.unpack('<QQQQQBBHII', b[64 * j:64 * j + 52]) for j in range(ln // 64)]
                return [(e[0], e[2]) for e in ents if e[6] == 0], os.path.join(v, 'vault.bin')
    raise ValueError('no stream table')


def run_mode(path, streams, direct, threads, whole_halves):
    """Read every stream fully; return (bytes, seconds)."""
    t0 = time.perf_counter()
    total = 0
    for off, n in streams:
        if whole_halves:                                    # the engine: 2 threads, one big read each
            per = -(-n // threads)
            per = -(-per // CH) * CH
            parts = [(off + i * per, min(per, n - i * per)) for i in range(threads) if i * per < n]
        else:
            parts_all = [(off + o, min(CH, n - o)) for o in range(0, n, CH)]
            parts = [x for x in (parts_all[i::threads] for i in range(threads)) if x]   # small streams: fewer threads
        errs = []

        def work(job):
            try:
                h = open_(path, direct)
                try:
                    jobs = job if isinstance(job, list) else [job]
                    size = max(k for _, k in jobs)
                    buf = mmap.mmap(-1, -(-size // 4096) * 4096)   # page aligned, as direct I/O needs
                    for o, k in jobs:
                        read_at(h, buf, k, o)
                    buf.close()
                finally:
                    close_(h)
            except Exception as e:
                errs.append(e)

        ts = [threading.Thread(target=work, args=(p,)) for p in parts]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if errs:
            raise errs[0]
        total += n
    return total, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vault')
    ap.add_argument('--gb-per-mode', type=float, default=2.5)
    ap.add_argument('--streamed-mb-per-token', type=float, default=None,
                    help='bytes the engine reads per token (bench streamed_MB_tok); default: all layer streams')
    a = ap.parse_args()
    streams, path = layer_streams(a.vault)
    per_tok = a.streamed_mb_per_token or sum(n for _, n in streams) / 1e6
    modes = [('engine today: buffered, 2 threads, 1 read per half', False, 2, True),
             ('buffered, 4 threads, 8 MB reads', False, 4, False),
             ('direct, 1 thread, 8 MB reads (the drive test)', True, 1, False),
             ('direct, 2 threads, 8 MB reads', True, 2, False),
             ('direct, 4 threads, 8 MB reads', True, 4, False),
             ('direct, 8 threads, 8 MB reads', True, 8, False)]
    # buffered modes first, on the first streams: the last full-vault pass cached the END of the file most recently
    i, plan = 0, []
    for m in modes:
        got, mine = 0, []
        while i < len(streams) and got < a.gb_per_mode * 1e9:
            mine.append(streams[i])
            got += streams[i][1]
            i += 1
        plan.append((m, mine))
    print(f'vault {a.vault}: {len(streams)} layer streams, {sum(n for _, n in streams) / 1e9:.2f} GB; '
          f'per token {per_tok:,.0f} MB')
    res = []
    for (name, direct, thr, halves), mine in plan:
        if not mine:
            print(f'  {name:<50} skipped (not enough streams)')
            continue
        n, s = run_mode(path, mine, direct, thr, halves)
        mbps = n / 1e6 / s
        res.append({'mode': name, 'direct': direct, 'threads': thr, 'bytes': n, 'seconds': round(s, 3),
                    'MBps': round(mbps), 's_per_token': round(per_tok / mbps, 2)})
        print(f'  {name:<50} {n / 1e9:5.2f} GB in {s:6.2f} s  {mbps:7.0f} MB/s  -> {per_tok / mbps:6.2f} s/token')
    out = os.path.join(os.environ.get('TEMP', '/tmp'), 'io_probe_result.json')
    json.dump({'vault': a.vault, 'per_token_MB': per_tok, 'modes': res}, open(out, 'w'), indent=1)
    print(f'result -> {out}')


if __name__ == '__main__':
    main()
