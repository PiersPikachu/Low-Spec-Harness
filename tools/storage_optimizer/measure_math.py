"""Measurements behind README.md. Read-only on the live cubes folder.
Rebuilds the ORIGINAL (S0) cubes in a temp folder from the manifest backups, then measures:
  1. folder anatomy (S5 live vs S0 rebuilt)
  2. per-depth layer sizes in the S0 files (why packing is not compression)
  3. where the S5 bytes go (order-0 entropy, per-file lzma vs one shared lzma stream)
  4. Hermes load: time and peak Python heap, S0 file vs S5 stub (cold and warm bundle cache)
Prints one JSON object; also writes measure_math_report.json to the state folder."""
import collections, gc, json, lzma, math, os, shutil, statistics, sys, tempfile, time, tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
sys.path.insert(0, env.HERMES_CCS_DIR)
import cube_context_store as ccs
import make_fixture

LZ = dict(format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)   # same settings as cube_bundle.py


def h0(b):
    c, n = collections.Counter(b), len(b)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def load_text(path):
    s = ccs.CubeContextStore.load_skill(path)
    layers = s.decompress_all()          # every layer; base layer first
    return layers[0]['original_text'], all(x['hash_valid'] for x in layers)


def timed(path, cold):
    if cold:
        ccs._BUNDLES.clear()
    gc.collect()
    t = time.perf_counter()
    text, ok = load_text(path)
    return time.perf_counter() - t, text, ok


def peak(path, cold):
    if cold:
        ccs._BUNDLES.clear()
    gc.collect()
    tracemalloc.start()
    load_text(path)
    p = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return p


def main():
    cubes = env.CUBES_DIR
    live = {f: os.path.getsize(os.path.join(cubes, f)) for f in os.listdir(cubes)
            if os.path.isfile(os.path.join(cubes, f))}
    stubs = []
    for f in sorted(live):
        if f.endswith('.skill'):
            try:
                if json.load(open(os.path.join(cubes, f), encoding='utf-8')).get('skill_type') == 'cube_bundle_ref':
                    stubs.append(f)
            except Exception:
                pass
    bpath = os.path.join(cubes, '_bundle.cvb')
    with open(bpath, 'rb') as fh:
        hlen = int.from_bytes(fh.read(12)[8:12], 'little')
    header, stream = ccs._read_bundle(bpath)
    mem = header['members']
    texts = {k: stream[m['off']:m['off'] + m['len']] for k, m in mem.items()}

    tmp = tempfile.mkdtemp(prefix='measure_math_')
    try:
        fix = os.path.join(tmp, 'cubes')
        if make_fixture.make(fix) == 0:
            raise SystemExit('make_fixture found no original cubes')
        orig = {}
        for dp, _, fs in os.walk(fix):
            for f in fs:
                orig.setdefault(f, os.path.join(dp, f))
        missing = [s for s in stubs if s not in orig]
        if missing:
            raise SystemExit(f'originals missing for {len(missing)} stubs')

        # 2. per-depth layer bytes in S0 (indent-free JSON of each stored layer)
        per_depth = collections.defaultdict(lambda: {'cells': 0, 'json_bytes': 0, 'files': 0})
        s0_bytes = 0
        for s in stubs:
            s0_bytes += os.path.getsize(orig[s])
            d = json.load(open(orig[s], encoding='utf-8'))
            seen = set()
            for snap in d['snapshots']:
                k = snap['depth']
                if k in seen:
                    continue
                seen.add(k)
                per_depth[k]['cells'] += len(snap['flat_data'])
                per_depth[k]['json_bytes'] += len(json.dumps(snap['flat_data'], separators=(',', ':')))
                per_depth[k]['files'] += 1
        n_snap_total = sum(len(json.load(open(orig[s], encoding='utf-8'))['snapshots']) for s in stubs)

        # 3. entropy and lzma
        allt = b''.join(texts[s] for s in stubs)
        per_file_lzma = sum(len(lzma.compress(texts[s], **LZ)) for s in stubs)
        shared_lzma = len(lzma.compress(allt, **LZ))
        empty_xz = len(lzma.compress(b'', **LZ))

        # 4. Hermes load, S0 vs S5, identical text required
        same = 0
        t0, t5c, t5w, m0, m5c, m5w = [], [], [], [], [], []
        for s in stubs:
            a, ta, oka = timed(orig[s], cold=True)
            b, tb, okb = timed(os.path.join(cubes, s), cold=True)
            c, tc, okc = timed(os.path.join(cubes, s), cold=False)
            # Hermes' base text drops code point 0 (padding cells), so compare without NULs
            same += int(ta == tb == tc and oka and okb and okc
                        and tb.encode('utf-8', 'surrogatepass') == texts[s].replace(b'\x00', b''))
            t0.append(a); t5c.append(b); t5w.append(c)
            m0.append(peak(orig[s], True))
            m5c.append(peak(os.path.join(cubes, s), True))
            m5w.append(peak(os.path.join(cubes, s), False))
        ccs._BUNDLES.clear()
        gc.collect()
        t = time.perf_counter()
        ccs._read_bundle(bpath)
        bundle_decode_s = time.perf_counter() - t

        # 5. xz decoder memory = dictionary size. Same stream, dictionary sized to the stream.
        payload = open(bpath, 'rb').read()[12 + hlen:]
        dict_small = max(4096, 1 << (len(stream) - 1).bit_length())
        small = lzma.compress(stream, format=lzma.FORMAT_XZ, filters=[
            {'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME, 'dict_size': dict_small}])

        def dec_peak(p):
            gc.collect()
            tracemalloc.start()
            t = time.perf_counter()
            out = lzma.decompress(p)
            dt = time.perf_counter() - t
            pk = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert out == stream
            return pk, dt
        pk_now, dt_now = dec_peak(payload)
        pk_small, dt_small = dec_peak(small)
        xz_dict = {'stream_len': len(stream),
                   'now': {'dict_bytes': header.get('xz_dict', 64 << 20), 'payload_bytes': len(payload),
                           'decode_peak_kb': round(pk_now / 1024, 1), 'decode_ms': round(dt_now * 1e3, 2)},
                   'sized': {'dict_bytes': dict_small, 'payload_bytes': len(small),
                             'decode_peak_kb': round(pk_small / 1024, 1), 'decode_ms': round(dt_small * 1e3, 2)}}

        med = lambda x: statistics.median(x)
        rep = {
            'folder': {
                'live_files': len(live), 'live_bytes': sum(live.values()),
                'bundle_bytes': live.get('_bundle.cvb'), 'bundle_header_bytes': 12 + hlen,
                'bundle_payload_bytes': live['_bundle.cvb'] - 12 - hlen,
                'stubs': len(stubs), 'stub_bytes': sum(live[s] for s in stubs),
                'other': {f: n for f, n in live.items() if f not in stubs and f != '_bundle.cvb'},
                'members_s0_bytes': s0_bytes,
            },
            'stream': {
                'stream_len': len(stream), 'text_bytes': len(allt),
                'skeleton_bytes': sum(mem[s]['skel_len'] for s in stubs),
                'h0_bits_per_byte': round(h0(allt), 4),
                'order0_bound_bytes': round(h0(allt) * len(allt) / 8),
                'per_file_lzma_bytes': per_file_lzma, 'shared_lzma_text_bytes': shared_lzma,
                'xz_empty_container_bytes': empty_xz,
            },
            'layers_s0': {str(k): v for k, v in sorted(per_depth.items())},
            'snapshots_stored_s0': n_snap_total,
            'hermes_load': {
                'members': len(stubs), 'identical_text': same,
                'median_ms': {'s0': round(med(t0) * 1e3, 2), 's5_cold': round(med(t5c) * 1e3, 2),
                              's5_warm': round(med(t5w) * 1e3, 2)},
                'total_ms': {'s0': round(sum(t0) * 1e3, 1), 's5_first_then_warm':
                             round((t5c[0] + sum(t5w[1:])) * 1e3, 1)},
                'median_peak_heap_kb': {'s0': round(med(m0) / 1024, 1), 's5_cold': round(med(m5c) / 1024, 1),
                                        's5_warm': round(med(m5w) / 1024, 1)},
                'max_peak_heap_kb': {'s0': round(max(m0) / 1024, 1), 's5_cold': round(max(m5c) / 1024, 1),
                                     's5_warm': round(max(m5w) / 1024, 1)},
                'bundle_decode_ms': round(bundle_decode_s * 1e3, 2),
            },
            'xz_dictionary': xz_dict,
            'python': sys.version.split()[0],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = json.dumps(rep, indent=1)
    print(out)
    with open(os.path.join(env.STATE, 'measure_math_report.json'), 'w', encoding='utf-8') as f:
        f.write(out)


if __name__ == '__main__':
    main()
