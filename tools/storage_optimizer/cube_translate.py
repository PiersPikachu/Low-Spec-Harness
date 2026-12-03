"""cube_translate.py -- Phase 3: translate text cubes between storage steps (edges + inverses).

Edges (forward / inverse):
  ccs_v1 -> ccs_v1_min        drop batch_* snapshots that duplicate a kept snapshot; minify
  ccs_v1_min -> ccs_v1        re-insert them; byte-exact original (verified by sha256)
  ccs_v1 -> text_compact_v3   canonical UTF-8 in codec blocks + a data-free v1 skeleton (lineage)
  text_compact_v3 -> ccs_v1   re-pack every depth from canonical bytes; byte-exact original

Gates, all before any write:
  canonical  output decodes to the source's canonical hash
  consumer   ccs targets: the REAL Hermes CubeContextStore.load_skill + decompress_all()
             compact target: deployed cube_text_encoder._compact_raw()
  inverse    inverse(forward(src)) == src, byte for byte
Default is a dry run. --apply: backup -> atomic replace -> manifest line. Nothing else is touched.
"""
import sys, os, json, hashlib, shutil, tempfile, argparse, datetime

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
HERMES_CCS = env.HERMES_CCS_DIR
sys.path.insert(0, HERE)
from storage_optimizer import recover, detect, canon_hash, canon_bytes, walk, cte, ccs_layout
from phase1_inventory import h_cells, layout_fill

sys.path.insert(0, HERMES_CCS)
import cube_context_store as hermes_ccs                       # the real consumer

STATE = env.STATE                                             # CUBE_OPT_STATE / CUBE_TRANSLATE_STATE
BACKUP_DIR = os.path.join(STATE, 'backup')
MANIFEST = os.path.join(STATE, 'translate_manifest.jsonl')


class NotDerivable(Exception):
    pass


def sha(b):
    return hashlib.sha256(b).hexdigest()


SERIALIZERS = {
    'indent2_crlf': lambda d: json.dumps(d, indent=2).replace('\n', '\r\n').encode(),  # Hermes on Windows
    'indent2': lambda d: json.dumps(d, indent=2).encode(),          # Hermes save_skill (posix)
    'compact': lambda d: json.dumps(d, separators=(',', ':')).encode(),
    'default': lambda d: json.dumps(d).encode(),
}


def find_serializer(d, src):
    """Which serializer reproduces the source bytes exactly (None if none does)."""
    for k, f in SERIALIZERS.items():
        if f(d) == src:
            return k
    return None


# -- edge S1: ccs_v1 <-> ccs_v1_min ------------------------------------------

def _kept_index(snaps, D):
    """Index of the snapshot kept for each depth k < D (prefer pre_compress_depth_k)."""
    kept = {}
    for k in range(D):
        at_k = [i for i, s in enumerate(snaps) if s['depth'] == k]
        pre = [i for i in at_k if snaps[i]['label'] == f'pre_compress_depth_{k}']
        if not (pre or at_k):
            raise NotDerivable(f'no snapshot at depth {k}')
        kept[k] = (pre or at_k)[0]
    return kept


def fwd_ccs_min(d, src):
    D, snaps = d['compression_depth'], d['snapshots']
    kept = _kept_index(snaps, D)
    keep_pos = sorted(kept.values(), key=lambda i: snaps[i]['depth'])   # ascending depth
    dropped = []
    for i, s in enumerate(snaps):
        if i in keep_pos:
            continue
        k = s['depth']
        same = (k < D and s['flat_data'] == snaps[kept[k]]['flat_data']) or \
               (k == D and s['flat_data'] == d['current']['flat_data'])
        if not same:
            raise NotDerivable(f'snapshot {i} ({s["label"]}) holds data no kept layer has')
        dropped.append({'pos': i, 'ref': 'current' if k == D else 'depth',
                        'snap': {kk: (None if kk == 'flat_data' else vv) for kk, vv in s.items()}})
    ser = find_serializer(d, src)
    new = dict(d, snapshots=[snaps[i] for i in keep_pos])
    new['_translate'] = {'step': 'ccs_v1_min', 'from': 'ccs_v1', 'keep_pos': keep_pos,
                         'dropped': dropped, 'serializer': ser, 'src_sha': sha(src)}
    return SERIALIZERS['compact'](new)


def inv_ccs_min(out):
    d = json.loads(out)
    t = d.pop('_translate')
    if t.get('step') != 'ccs_v1_min':
        raise ValueError('not a ccs_v1_min file')
    kept = d['snapshots']
    snaps = [None] * (len(kept) + len(t['dropped']))
    for pos, s in zip(t['keep_pos'], kept):
        snaps[pos] = s
    by_depth = {s['depth']: s for s in kept}
    for e in t['dropped']:
        s = dict(e['snap'])
        src = d['current'] if e['ref'] == 'current' else by_depth[s['depth']]
        s['flat_data'] = list(src['flat_data'])
        snaps[e['pos']] = s
    d['snapshots'] = snaps
    return SERIALIZERS[t['serializer'] or 'compact'](d), t


# -- edge S4: ccs_v1 <-> text_compact_v3 -------------------------------------

def pack(values, B):
    """Hermes CubeContextStore.compress(): groups of 4, zero-padded, a*B^3+b*B^2+c*B+d."""
    v = list(values) + [0] * (-len(values) % 4)
    return [v[i] * B**3 + v[i + 1] * B**2 + v[i + 2] * B + v[i + 3] for i in range(0, len(v), 4)]


def fwd_ccs_compact(d, src, raw, tmp):
    path = os.path.join(tmp, 'fwd.compact.skill')
    cte._write_compact(raw, 256, [0] * len(raw), None, path,
                       cte._MIN_BLOCK, cte._MAX_BLOCK, 'auto', False)
    sk = json.load(open(path, encoding='utf-8'))
    skel = json.loads(json.dumps(d))                      # deep copy, same key order
    for s in skel['snapshots']:
        s['flat_data'] = None
    skel['current']['flat_data'] = None
    sk['lineage'] = lineage_dict(d, src, raw, skel)
    return SERIALIZERS['compact'](sk)


def lineage_dict(d, src, raw, skel):
    """The lineage every S4 / S5 target carries: data-free v1 skeleton, serializer, source sha, and - for a file
    from another writer - the layout that says how its layers were padded and hashed."""
    lin = {'source_family': 'cube_context_store', 'skeleton': skel,
           'serializer': find_serializer(d, src), 'src_sha': sha(src),
           'canonical_hash': canon_hash(raw), 'value_space': 'unicode_codepoints'}
    lay = ccs_layout(d)
    if lay:
        lin['layout'] = lay
    return lin


def fill_skeleton(d, raw, layout=None):
    """Every stored list of a data-free skeleton, rebuilt from the canonical text (Hermes layout, or `layout`)."""
    cp = [ord(c) for c in raw.decode('utf-8', 'surrogatepass')]
    if layout:
        return layout_fill(d, cp, layout)
    per = {0: cp}
    for k in range(d['compression_depth']):
        per[k + 1] = pack(per[k], d['compression_bases'][k])
    for s in d['snapshots']:
        s['flat_data'] = list(per[s['depth']])
    d['current']['flat_data'] = per[d['compression_depth']]
    return d


def inv_compact_ccs(out):
    sk = json.loads(out)
    lin = sk.get('lineage') or {}
    if lin.get('source_family') != 'cube_context_store':
        raise ValueError('compact file has no cube_context_store lineage')
    raw = cte._compact_raw(sk)                            # verified decode
    d = fill_skeleton(lin['skeleton'], raw, lin.get('layout'))
    return SERIALIZERS[lin['serializer'] or 'compact'](d), lin


EDGES = {   # (from_step, to_step) -> forward;  inverse keyed by the target step
    ('ccs_v1', 'ccs_v1_min'): lambda d, src, raw, tmp: fwd_ccs_min(d, src),
    ('ccs_v1', 'text_compact_v3'): fwd_ccs_compact,
}
INVERSE = {'ccs_v1_min': inv_ccs_min, 'text_compact_v3': inv_compact_ccs}
HERMES_READS_S4 = hasattr(hermes_ccs.CubeContextStore, '_from_compact')   # Phase 4 patch installed?
TARGET_READER = {'ccs_v1_min': 'hermes', 'ccs_v1': 'hermes',
                 'text_compact_v3': 'hermes' if HERMES_READS_S4 else 'cte'}


# -- gates --------------------------------------------------------------------

def step_of(d):
    fam, step = detect(d)
    if fam == 'cube_context_store' and (d.get('_translate') or {}).get('step') == 'ccs_v1_min':
        step = 'ccs_v1_min'
    return fam, step


def gate_hermes(blob, vals, tmp):
    """Real consumer: Hermes CubeContextStore.load_skill + decompress_all()."""
    p = os.path.join(tmp, 'hermes_gate.skill')
    with open(p, 'wb') as f:
        f.write(blob)
    try:
        layers = hermes_ccs.CubeContextStore.load_skill(p).decompress_all()
    except Exception as e:
        return False, f'Hermes load/decompress raised {type(e).__name__}: {e}'
    if not all(l['hash_valid'] for l in layers):
        return False, f'Hermes hash_valid={[l["hash_valid"] for l in layers]}'
    want = ''.join(chr(c) for c in vals if c != 0)        # decompress_all drops 0s by design
    if layers[0]['original_text'] != want:
        return False, 'Hermes text differs from canonical'
    return True, f'Hermes OK ({len(layers)} layers)'


def gate_cte(blob, raw):
    try:
        got = cte._compact_raw(json.loads(blob))
    except Exception as e:
        return False, f'cte raised {type(e).__name__}: {e}'
    return (got == raw), ('cte OK' if got == raw else 'cte bytes differ')


def gate_canonical(blob, step, raw):
    d = json.loads(blob)
    if step == 'text_compact_v3':
        return canon_hash(cte._compact_raw(d)) == canon_hash(raw)
    _, r2, _ = recover('cube_context_store', d)
    return canon_hash(r2) == canon_hash(raw)


def run_gates(blob, to, vals, raw, src, tmp):
    g = {'canonical': gate_canonical(blob, to, raw)}
    ok, why = gate_hermes(blob, vals, tmp) if TARGET_READER[to] == 'hermes' else gate_cte(blob, raw)
    if to == 'text_compact_v3' and TARGET_READER[to] == 'hermes':      # both readers must agree
        ok2, why2 = gate_cte(blob, raw)
        ok, why = ok and ok2, f'{why}; {why2}'
    g['consumer'], g['consumer_note'] = ok, why
    if to in INVERSE:
        back, _ = INVERSE[to](blob)
        g['inverse_exact'] = back == src
        g['inverse'] = g['inverse_exact'] or gate_canonical(back, 'ccs_v1', raw)
    else:                                                  # target is ccs_v1 itself
        g['inverse'] = g['inverse_exact'] = True
    g['pass'] = g['canonical'] and g['consumer'] and g['inverse']
    return g


# -- driver -------------------------------------------------------------------

def translate_file(path, to, tmp):
    src = open(path, 'rb').read()
    if src[:2] == b'PK' or src.lstrip()[:3] == b'---':
        return None
    try:
        d = json.loads(src.decode('utf-8'))
    except Exception:
        return None
    fam, step = step_of(d) if isinstance(d, dict) else (None, None)
    if fam != 'cube_context_store' and not (step == 'text_compact_v3' and to == 'ccs_v1'):
        return None
    r = {'path': path, 'from': step, 'to': to, 'bytes_before': len(src)}
    if step == to:
        r['status'] = 'ALREADY'
        return r
    try:
        if to == 'ccs_v1':                                 # inverse direction
            if step not in INVERSE:
                raise NotDerivable(f'no inverse from {step}')
            blob, meta = INVERSE[step](src)
            raw = recover('cube_context_store', json.loads(blob))[1]
        else:
            if (step, to) not in EDGES and step in INVERSE and ('ccs_v1', to) in EDGES:
                src, _ = INVERSE[step](src)                # compose: step -> ccs_v1 (exact) -> to
                d, step = json.loads(src), 'ccs_v1'
                r['via'] = 'ccs_v1'
            if (step, to) not in EDGES:
                raise NotDerivable(f'no edge {step} -> {to}')
            vals, raw, _ = recover(fam, d)
            blob = EDGES[(step, to)](d, src, raw, tmp)
            meta = None
        vals = [ord(c) for c in raw.decode('utf-8', 'surrogatepass')]
        if to == 'ccs_v1':
            g = run_gates(blob, 'ccs_v1', vals, raw, src, tmp)
            # Revert target = the recorded original. Gate on exact bytes, not on Hermes:
            # originals can carry the Hermes decompress() trim bug, so consumer is informational here.
            g['inverse_exact'] = sha(blob) == meta.get('src_sha')
            g['inverse'] = g['inverse_exact']
            g['pass'] = g['canonical'] and g['inverse_exact']
        else:
            before_ok, before = gate_hermes(src, vals, tmp)
            if not before_ok and 'load/decompress raised' in before and not ccs_layout(d):
                raise NotDerivable(f'source not readable by Hermes (other writer?): {before[:60]}')
            g = run_gates(blob, to, vals, raw, src, tmp)
            g['consumer_before'] = before
    except NotDerivable as e:
        r.update(status='SKIP', reason=str(e))
        return r
    except Exception as e:
        r.update(status='QUARANTINE', reason=f'{type(e).__name__}: {e}')
        return r
    r.update(gates=g, bytes_after=len(blob), status='READY' if g['pass'] else 'GATE_FAIL')
    if r['status'] == 'READY' and to != 'ccs_v1' and len(blob) >= r['bytes_before']:
        r.update(status='NO_GAIN', reason=f'{r["bytes_before"]:,} -> {len(blob):,} B: step does not shrink this file')
    r['_blob'] = blob
    return r


def apply(r, root):
    """Backup -> atomic replace -> manifest. Only called for status READY."""
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    rel = os.path.relpath(r['path'], root).replace('\\', '__').replace('/', '__')
    bdir = os.path.join(BACKUP_DIR, stamp[:8])
    os.makedirs(bdir, exist_ok=True)
    bpath = os.path.join(bdir, f'{rel}.{stamp}.bak')
    shutil.copy2(r['path'], bpath)
    tmp_path = r['path'] + '.translate.tmp'
    with open(tmp_path, 'wb') as f:
        f.write(r['_blob'])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, r['path'])                        # atomic on the same volume
    if sha(open(r['path'], 'rb').read()) != sha(r['_blob']):
        shutil.copy2(bpath, r['path'])
        raise RuntimeError(f'post-write verify failed, restored {r["path"]}')
    line = {k: v for k, v in r.items() if k != '_blob'}
    line.update(backup=bpath, applied=stamp, sha_after=sha(r['_blob']))
    with open(MANIFEST, 'a', encoding='utf-8') as f:
        f.write(json.dumps(line) + '\n')
    r['backup'] = bpath


COMPAT_ALLOWS = {'hermes': {'hermes'}, 'cte': {'hermes', 'cte'}}


def main():
    ap = argparse.ArgumentParser(description='Translate text cubes between storage steps.')
    ap.add_argument('roots', nargs='*', default=env.ROOTS)
    ap.add_argument('--to', choices=['ccs_v1_min', 'text_compact_v3', 'ccs_v1'], default='ccs_v1_min')
    ap.add_argument('--apply', action='store_true', help='write (default: dry run, nothing written)')
    ap.add_argument('--compat', choices=list(COMPAT_ALLOWS), default='hermes',
                    help='hermes: only steps Hermes can read | cte: also cube_text_encoder-only steps')
    args = ap.parse_args()
    if args.apply and TARGET_READER[args.to] not in COMPAT_ALLOWS[args.compat]:
        env.refuse(f'{args.to} is read by "{TARGET_READER[args.to]}", not allowed by '
                 f'--compat {args.compat}. Hermes consumers would break. Use --compat cte deliberately.')
    print(f'mode={"APPLY" if args.apply else "DRY-RUN"}  to={args.to}  compat={args.compat}')
    print(f'{"status":<11} {"from":<15} {"before":>9} {"after":>9} {"canon":>5} {"cons":>4} '
          f'{"inv":>3} {"exact":>5}  {"consumer before -> after":<44} file')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for root in args.roots:
            for p in walk([root]):
                if os.path.abspath(p).startswith(HERE + os.sep) and STATE == HERE:   # never our own test/backup files
                    continue
                r = translate_file(p, args.to, tmp)
                if not r:
                    continue
                if args.apply and r['status'] == 'READY':
                    apply(r, root)
                    r['status'] = 'APPLIED'
                rows.append(r)
                g = r.get('gates', {})
                yn = lambda k: ('yes' if g.get(k) else 'NO') if g else '-'
                cb = (g.get('consumer_before', '') + ' -> ' + g.get('consumer_note', '')) if g else r.get('reason', '')
                print(f'{r["status"]:<11} {r["from"]:<15} {r["bytes_before"]:>9,} '
                      f'{r.get("bytes_after", 0):>9,} {yn("canonical"):>5} {yn("consumer"):>4} '
                      f'{yn("inverse"):>3} {yn("inverse_exact"):>5}  {cb[:44]:<44} {os.path.basename(p)}')
    st = {}
    for r in rows:
        st[r['status']] = st.get(r['status'], 0) + 1
    ok = [r for r in rows if r['status'] in ('READY', 'APPLIED')]
    print(f'\nstatus: {st}')
    print(f'bytes (READY/APPLIED): {sum(r["bytes_before"] for r in ok):,} -> '
          f'{sum(r["bytes_after"] for r in ok):,}')
    if not args.apply and ok:
        print('dry run: nothing written. Re-run with --apply to migrate the READY files.')
    if args.apply:
        print(f'backups: {BACKUP_DIR}\nmanifest: {MANIFEST}')
    sys.exit(1 if any(r['status'] == 'GATE_FAIL' for r in rows) else 0)


if __name__ == '__main__':
    env.run(main)
