"""vault_planner.py -- Phase 6b (read-only): candidate storage steps for weight vaults, with predicted effect.
Reads vault_inventory.json (run vault_inventory.py first, or pass --refresh), then per vault:
  bytes per token  from the stream table (v8 STRM section / v3-v7 vault.idx), never from the weights
  I/O floor        T_io = max(0, bytes_per_token - pinned) / drive_MBps     (dense, or MoE with a cold cache)
  bound            measured 1/tok_s (tuned.json) vs T_io: >= 0.6 -> disk-bound, else compute-bound
  steps            MOVE (to the faster drive, only if it fits and the vault is disk-bound),
                   CONVERT (v3-v7 -> v8 manifest, streams untouched), DUPLICATE (same streams twice),
                   CHECKPOINT (a Hugging Face folder next to a lossless vault of it: reclaimable only with an
                   export edge, which does not exist -> KEEP)
Each step names the check that must confirm it. Nothing is written except vault_plan.json in the state folder.
  python vault_planner.py [--refresh] [--margin-gb 10]"""
import argparse, json, os, re, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
import vault_inventory as vi

ROLE = {0: 'layer', 1: 'embed', 2: 'lm_head', 3: 'expert', 4: 'extra'}


# -- stream tables (headers only) ---------------------------------------------

def streams_v8(cv8):
    """[(role, layer, expert, padded_size, hash, hash_kind)] from the STRM section of vault.cv8."""
    with open(cv8, 'rb') as f:
        h = f.read(64)
        if h[8:12] != struct.pack('<I', 8):
            raise ValueError('not a v8 manifest')
        tab_off, n = struct.unpack('<QI', h[16:28])
        f.seek(tab_off)
        tab = f.read(32 * n)
        for i in range(n):
            tag, _fl, off, ln, _x = struct.unpack('<4sIQQQ', tab[32 * i:32 * i + 32])
            if tag == b'STRM':
                f.seek(off)
                b = f.read(ln)
                out = []
                for j in range(ln // 64):
                    o, size, padded, raw, hsh, hk, role, nsub, layer, expert = struct.unpack(
                        '<QQQQQBBHII', b[64 * j:64 * j + 52])
                    out.append((ROLE.get(role, str(role)), layer, expert, padded, hsh, hk))
                return out
    raise ValueError('no STRM section')


def streams_legacy(d, info):
    """Same tuples from a v3-v7 vault.idx: streams 0..L-1 layers, then embed (+ lm_head), then experts."""
    sizes = {}
    for line in open(os.path.join(d, 'vault.idx'), encoding='utf-8', errors='replace'):
        p = line.split()
        if len(p) == 7 and p[0] == 'stream':
            sizes[int(p[1])] = (int(p[4]), int(p[6], 16))     # padded bytes (as read from disk), hash64
    L = info['layers']
    moe = info.get('moe') or {}
    e0, E = moe.get('expert_stream0'), moe.get('experts')
    out = []
    for i in sorted(sizes):
        size, h = sizes[i]
        if i < L:
            out.append(('layer', i, 0, size, h, 2))
        elif e0 is not None and i >= e0:
            k = i - e0
            out.append(('expert', k // E, k % E, size, h, 2))
        elif i == info.get('embed_stream', L):
            out.append(('embed', 0, 0, size, h, 2))
        else:
            out.append(('lm_head', 0, 0, size, h, 2))
    return out


def stream_table(v, info, container):
    if container.startswith('v3-v7'):
        return streams_legacy(v, info)
    return streams_v8(v if os.path.isfile(v) else os.path.join(v, 'vault.cv8'))


def per_token(streams, info):
    """Bytes the engine must have for one decoded token (embedding counted as one row)."""
    layer = sum(x[3] for x in streams if x[0] == 'layer')
    head = sum(x[3] for x in streams if x[0] == 'lm_head')
    embed = sum(x[3] for x in streams if x[0] == 'embed')
    if not head and info.get('tie_embeddings'):
        head = embed                                          # tied: the lm_head IS the embedding stream
    exp = [x[3] for x in streams if x[0] == 'expert']
    moe = info.get('moe') or {}
    if exp and moe.get('top_k'):
        L = info['layers'] - len(moe.get('dense_layers') or [])   # MoE layers only (mixed models have dense ones)
        active = moe['top_k'] * (sum(exp) / len(exp)) * L     # top_k mean-size experts per MoE layer
    else:
        active = 0
    return {'layer_bytes': layer, 'lm_head_bytes': head, 'embed_bytes': embed, 'expert_bytes': sum(exp),
            'dense_per_token_bytes': layer + head,
            'n_experts_streams': len(exp), 'active_expert_bytes': round(active),
            'per_token_bytes': round(layer + head + active)}


# -- helpers -------------------------------------------------------------------

def kv_bytes(cube, v):
    """KV cache at the recommended context, from `cube recommend` (bytes), or 0."""
    try:
        code, out = vi.run([cube, 'recommend', v], 60)
        ctx = re.search(r'Context ([\d,]+) tokens', out)
        per = re.search(r'([\d.]+) (KB|MB) per token', out)
        if ctx and per:
            return int(ctx.group(1).replace(',', '')) * float(per.group(1)) * (1024 if per.group(2) == 'KB' else 1 << 20)
    except Exception:
        pass
    return 0


def pinned_budget(ram_free, kv):
    """The harness's auto resident budget: (free_MB - 1500 - kv_MB) * 0.8."""
    return max(0.0, (ram_free / 1e6 - 1500 - kv / 1e6) * 0.8) * 1e6


def tuned_tok_s(t):
    for k in ('tok_s', 'tok_per_s', 'best_tok_s'):
        if isinstance(t, dict) and isinstance(t.get(k), (int, float)):
            return float(t[k])
    return None


def checkpoint_dirs(roots):
    """Hugging Face checkpoints: folders with config.json + *.safetensors (one level under each root)."""
    out = {}
    for r in roots:
        if not os.path.isdir(r):
            continue
        for n in os.listdir(r):
            p = os.path.join(r, n)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, 'config.json')):
                files = [f for f in os.listdir(p) if os.path.isfile(os.path.join(p, f))]
                st = [f for f in files if f.endswith('.safetensors')]
                if st or 'model.safetensors.index.json' in files:     # index without weights = weights deleted
                    out[p] = (sum(os.path.getsize(os.path.join(p, f)) for f in files), len(st))
    return out


def norm(s):
    return re.sub(r'[^a-z0-9]', '', (s or '').lower().split('/')[-1])


# -- planner -------------------------------------------------------------------

CALIB = 'drive_read_MBps.json'


def calibrate(inv, gb=1.0):
    """Per drive: direct reads (4 threads x 8 MB, as the engine since 6d) of ~gb of the largest vault's layer
    streams there, from the middle of the file. -> {drive: {MBps, vault, bytes, time}}; saved to the state folder."""
    import io_probe
    out = {}
    by_drive = {}
    for v in inv['vaults']:
        if v.get('info') and os.path.isdir(v['path']):
            by_drive.setdefault(v['drive'], []).append(v)
    for d, vs in by_drive.items():
        v = max(vs, key=lambda x: x['bytes'])
        try:
            streams, path = io_probe.layer_streams(v['path'])
        except Exception as e:
            out[d] = {'error': f'{type(e).__name__}: {e}', 'vault': v['path']}
            continue
        mid, pick, got = len(streams) // 2, [], 0
        for st in streams[mid:] + streams[:mid]:
            if got >= gb * 1e9:
                break
            pick.append(st)
            got += st[1]
        n, sec = io_probe.run_mode(path, pick, True, 4, False)
        out[d] = {'MBps': round(n / 1e6 / sec), 'vault': v['path'], 'bytes': n, 'mode': 'direct, 4 threads x 8 MB',
                  'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        print(f"calibrate {d}: {n / 1e9:.2f} GB of {v['name']} in {sec:.2f} s -> {n / 1e6 / sec:,.0f} MB/s (direct)")
    with open(env.state_path(CALIB), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    return out


def drive_speeds(m):
    """Bytes/s per drive: the calibrated direct-read speed when there is one, else the harness's hw_profile figure.
    -> (speeds, sources)"""
    bw = {k.rstrip(':').upper() + ':': v * 1e6 for k, v in (m.get('disk_MBps') or {}).items()}
    src = {k: 'hw_profile (1 thread)' for k in bw}
    p = env.state_path(CALIB)
    if os.path.exists(p):
        for d, c in json.load(open(p, encoding='utf-8')).items():
            if c.get('MBps'):
                bw[d] = c['MBps'] * 1e6
                src[d] = f"calibrated {c['time']} ({c['mode']})"
    return bw, src


def plan(inv, margin):
    m = inv['machine']
    bw, bw_src = drive_speeds(m)
    free = {k.upper(): v for k, v in (m.get('disk_free') or {}).items()}
    fastest = max(bw, key=bw.get) if bw else None
    cube = vi.DEFAULT_CUBE
    recs = []
    for v in inv['vaults']:
        info, rec = v.get('info'), {'name': v['name'], 'path': v['path'], 'drive': v['drive'], 'bytes': v['bytes'],
                                    'container': v['container'], 'steps': [], 'notes': []}
        recs.append(rec)
        if not info:
            rec['status'] = 'UNREADABLE'
            rec['notes'].append(f"cube info failed: {v.get('info_note')}")
            continue
        rec.update(arch=info.get('arch'), codec=info.get('codec'), layers=info.get('layers'), lossy=info.get('lossy'),
                   source_repo=info.get('source_repo'))
        try:
            st = stream_table(v['path'], info, v['container'])
            pt = per_token(st, info)
        except Exception as e:
            rec['status'] = 'UNREADABLE'
            rec['notes'].append(f'stream table: {type(e).__name__}: {e}')
            continue
        rec.update(pt)
        rec['stream_hash_sig'] = len(st)
        kv = kv_bytes(cube, v['path'])
        R = pinned_budget(m.get('ram_free', 0), kv)
        rec['kv_bytes'], rec['pinned_budget'] = round(kv), round(R)
        # dense part (layers + lm_head) can be pinned; MoE experts change per token -> cold-cache floor reads all
        streamed = max(0.0, pt['dense_per_token_bytes'] - R) + pt['active_expert_bytes']
        rec['streamed_per_token'] = round(streamed)
        here = bw.get(v['drive'])
        rec['t_io_here_s'] = round(streamed / here, 4) if here else None
        tok = tuned_tok_s(v.get('tuned'))
        rec['tuned_tok_s'] = tok
        rec['measured_s'] = round(1 / tok, 4) if tok else None
        if tok and rec['t_io_here_s'] is not None:
            ratio = rec['t_io_here_s'] / (1 / tok)
            rec['io_share'] = round(ratio, 3)
            # > 1: the cold-cache floor exceeds the measured time, so RAM/VRAM caches serve part of the reads
            rec['bound'] = 'cached' if ratio > 1.0 else 'disk' if ratio >= 0.6 else 'compute'
        else:
            rec['bound'] = 'unmeasured'
        fits_ram = v['bytes'] <= R                          # the whole vault stays in RAM after the first load
        rec['fits_ram'] = fits_ram
        rec['status'] = 'OK'

        # MOVE: only to a faster drive with room to spare, only if disk-bound (or unmeasured and not RAM-resident)
        if fastest and v['drive'] != fastest and here:
            room = free.get(fastest, 0) - margin
            t_new = streamed / bw[fastest]
            step = {'step': 'MOVE', 'to': fastest, 'bytes': v['bytes'],
                    't_io_now_s': rec['t_io_here_s'], 't_io_after_s': round(t_new, 4)}
            if fits_ram:
                step.update(verdict='NO_GAIN', why='whole vault fits in the pinned RAM budget: after the first load '
                                                   'the drive is not read per token')
            elif v['bytes'] > room:
                step.update(verdict='NO_ROOM', why=f"{v['bytes'] / 1e9:.1f} GB > {fastest} free "
                                                   f"{free.get(fastest, 0) / 1e9:.1f} GB - {margin / 1e9:.0f} GB margin")
            elif rec['bound'] == 'compute':
                step.update(verdict='NO_GAIN', why=f"compute-bound: disk floor is {rec['io_share']:.0%} of the measured "
                                                   f"time per token")
            elif rec['bound'] in ('cached', 'unmeasured'):
                step.update(verdict='MEASURE', predicted_tok_s=None,
                            why=('caches serve part of the reads (cold floor > measured time); the disk share is '
                                 'unknown' if rec['bound'] == 'cached' else 'no tuned speed recorded'),
                            check=f"cube bench <vault> --tokens 8 on {v['drive']}, copy to {fastest} (sha256 every "
                                  f"file), cube check --decode, bench again; keep the move only if faster")
            else:
                compute = max(0.0, rec['measured_s'] - rec['t_io_here_s']) if rec['measured_s'] else 0.0
                pred = 1 / max(t_new + compute, 1e-9) if rec['measured_s'] else None
                step.update(verdict='CANDIDATE', predicted_tok_s=round(pred, 3) if pred else None,
                            why=f"disk-bound: disk floor is {rec['io_share']:.0%} of the measured time per token",
                            check=f"cube bench <vault> --tokens 8 on {v['drive']} and on {fastest}; "
                                  f"sha256 of every file equal after the copy; cube check --decode on the copy")
            rec['steps'].append(step)

        # CONVERT: v3-v7 -> v8 manifest (streams byte-identical; reversible: remove vault.cv8)
        if v['container'].startswith('v3-v7'):
            rec['steps'].append({'step': 'CONVERT', 'verdict': 'CANDIDATE' if v['container'] == 'v3-v7' else 'BROKEN',
                                 'why': 'v8 manifest: checksummed sections, one metadata file; streams untouched, '
                                        'no speed change expected',
                                 'check': 'cube convert <vault>; cube check <vault> --decode; serve-protocol parity '
                                          '(LOGITS/GEN) old vs new'})

        rec['_layout'] = (info.get('arch'), info.get('layers'), info.get('vocab'), tuple(x[3] for x in st))
        rec['_hashes'] = tuple((x[4], x[5]) for x in st)

    # DUPLICATE / SAME_LAYOUT: one keeper per group (fastest drive, then v8, then not an archive folder)
    groups = {}
    for r in recs:
        if r.get('_layout'):
            groups.setdefault(r['_layout'], []).append(r)
    for g in groups.values():
        if len(g) < 2:
            continue
        keep = max(g, key=lambda r: (bw.get(r['drive'], 0), not r['container'].startswith('v3-v7'),
                                     'archive' not in r['path'].lower()))
        for r in g:
            if r is keep:
                continue
            same = r['_hashes'] == keep['_hashes']
            r['steps'].append({'step': 'DUPLICATE' if same else 'SAME_LAYOUT', 'of': keep['path'], 'bytes': r['bytes'],
                               'verdict': 'REPORT',
                               'why': ('every stream hash equal to the copy kept' if same else
                                       'same stream sizes; hashes are of different kinds (v3-v7 vs new pack)') +
                                      f" ({keep['drive']}, {keep['container']})",
                               'check': 'sha256 of every stream equal; then a delete only you can do (none built)'})
    for r in recs:
        r.pop('_layout', None)
        r.pop('_hashes', None)

    # CHECKPOINT: HF folders whose name matches a lossless vault's source repo
    roots = sorted({os.path.dirname(os.path.abspath(v['path'])) for v in inv['vaults']} |
                   {os.path.abspath(r) for r in inv.get('roots', [])})
    cks = checkpoint_dirs(roots)
    for p, (size, n_weights) in sorted(cks.items(), key=lambda x: -x[1][0]):
        match = [r for r in recs if r.get('source_repo') and norm(r['source_repo']) == norm(os.path.basename(p))]
        if not n_weights:
            recs.append({'name': os.path.basename(p), 'path': p, 'drive': os.path.splitdrive(p)[0].upper(), 'bytes': size,
                         'container': 'checkpoint', 'status': 'CHECKPOINT', 'notes': [],
                         'steps': [{'step': 'CHECKPOINT', 'bytes': 0, 'vaults': [r['path'] for r in match],
                                    'verdict': 'INFO', 'why': 'weights missing (metadata only): a vault of this '
                                    'model is the only copy of its weights; nothing to verify it against',
                                    'check': '-'}]})
            continue
        recs.append({'name': os.path.basename(p), 'path': p, 'drive': os.path.splitdrive(p)[0].upper(), 'bytes': size,
                     'container': 'checkpoint', 'status': 'CHECKPOINT', 'notes': [],
                     'steps': [{'step': 'CHECKPOINT', 'bytes': size,
                                'vaults': [r['path'] for r in match],
                                'lossless_vault': any(r.get('lossy') is False for r in match),
                                'verdict': 'KEEP',
                                'why': ('a lossless vault of it exists, but no vault -> safetensors export edge; '
                                        'deleting would be irreversible') if match else
                                       'no vault records this folder as its source (v3-v7 vaults record none)',
                                'check': 'cube verify-source <vault> <this folder> (proves equality) + an export '
                                         'edge (not built) before any delete'}]})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true', help='run vault_inventory first')
    ap.add_argument('--margin-gb', type=float, default=10.0, help='free space to keep on the target drive')
    ap.add_argument('--calibrate', action='store_true', help='measure each drive with direct reads first (read-only)')
    a = ap.parse_args()
    ip = env.state_path('vault_inventory.json')
    if a.refresh or not os.path.exists(ip):
        code = subprocess.call([sys.executable, os.path.join(HERE, 'vault_inventory.py')], creationflags=vi.NOFLAGS)
        if code:
            env.refuse('vault_inventory.py failed')
    inv = json.load(open(ip, encoding='utf-8'))
    if a.calibrate:
        calibrate(inv)
    _, src = drive_speeds(inv['machine'])
    for d, s in sorted(src.items()):
        print(f"drive {d}: {drive_speeds(inv['machine'])[0][d] / 1e6:,.0f} MB/s  [{s}]")
    recs = plan(inv, a.margin_gb * 1e9)
    print(f"{'vault':<30} {'drv':<3} {'GB':>6} {'tok/B':>8} {'pinned':>7} {'T_io s':>7} {'meas s':>7} "
          f"{'bound':<10} steps")
    for r in recs:
        steps = '; '.join(f"{s['step']} {s.get('to', '')} {s['verdict']}".replace('  ', ' ') for s in r['steps']) or '-'
        if r['status'] == 'CHECKPOINT':
            print(f"{r['name'][:30]:<30} {r['drive']:<3} {r['bytes'] / 1e9:>6.2f} {'':>8} {'':>7} {'':>7} {'':>7} "
                  f"{'checkpoint':<10} {steps}")
            continue
        if r['status'] != 'OK':
            print(f"{r['name'][:30]:<30} {r['drive']:<3} {r['bytes'] / 1e9:>6.2f}  {r['status']}: {'; '.join(r['notes'])}")
            continue
        f = lambda x: '-' if x is None else f'{x:.3f}'
        print(f"{r['name'][:30]:<30} {r['drive']:<3} {r['bytes'] / 1e9:>6.2f} {r['per_token_bytes'] / 1e9:>7.3f}G "
              f"{r['pinned_budget'] / 1e9:>6.2f}G {f(r['t_io_here_s']):>7} {f(r['measured_s']):>7} "
              f"{r['bound']:<10} {steps}")
    cand = [(r, s) for r in recs for s in r['steps'] if s['verdict'] in ('CANDIDATE', 'MEASURE')]
    print(f"\ncandidates: {len(cand)}")
    for r, s in cand:
        extra = f" -> predicted {s['predicted_tok_s']} tok/s (now {r.get('tuned_tok_s')})" if s.get('predicted_tok_s') else ''
        print(f"  {s['step']:<8} {s['verdict']:<9} {r['name']}: {s['why']}{extra}\n           check: {s['check']}")
    rep = [(r, s) for r in recs for s in r['steps'] if s['verdict'] in ('REPORT', 'KEEP')]
    tot = sum(s['bytes'] for _, s in rep)
    print(f"reported only (no delete step exists): {len(rep)} items, {tot / 1e9:.1f} GB")
    out = env.state_path('vault_plan.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump({'version': 1, 'margin_bytes': a.margin_gb * 1e9, 'machine': inv['machine'], 'vaults': recs}, fh, indent=1)
    print(f'\nvault plan -> {out}')


if __name__ == '__main__':
    env.run(main)
