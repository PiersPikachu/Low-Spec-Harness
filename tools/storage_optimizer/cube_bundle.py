"""cube_bundle.py -- Phase 4b: S5 collection step. One lzma bundle per folder + a stub at every path.

Bundle  <dir>/_bundle.cvb : b'CUBEBND1' | u32 header_len | header JSON | lzma(stream)
  stream = every member's canonical UTF-8 text, then every member's v1 skeleton JSON
  header = {version, codec, stream_len, stream_hash, payload_hash,
            members: {id: {off, len, raw_hash, skel_off, skel_len}}}
Stub    <dir>/<id>  (JSON, replaces the cube file so every Hermes path stays valid)
  {"skill_type": "cube_bundle_ref", "version": 1, "bundle": "_bundle.cvb", "member": id,
   "canonical_hash": ..., "src_sha": ...}
Inverse: stub -> the exact original v1 bytes (sha256 == src_sha).
Hermes reads stubs through the patched CubeContextStore.load_skill.

  python cube_bundle.py <dir>                 dry run: build in a temp copy, run every gate
  python cube_bundle.py <dir> --apply         write bundle + stubs (backup, atomic, manifest)
  python cube_bundle.py <dir> --revert        stubs -> original v1 files; bundle moved to backup
Rebundle (Phase 4c): a folder that already has a bundle + new cube files gets a new bundle holding
every member; existing stubs stay byte-identical (they carry no offsets), only new files get stubs.
Phase 5e: the xz dictionary is sized to the stream (header 'xz_dict'); a gate checks liblzma decodes
the payload within xz_dict + 1 MiB. A bundle whose fresh build differs (older codec settings) is
rebundled the same way. Readers are unchanged: it is still one standard xz stream.
"""
import sys, os, json, struct, lzma, hashlib, shutil, tempfile, argparse, datetime

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
import cube_translate as ct                     # edges, inverses, serializers, real Hermes module
from cube_translate import sha, canon_hash, recover

MAGIC = b'CUBEBND1'
BUNDLE_NAME = '_bundle.cvb'
XZ_DICT_MAX = 64 << 20          # preset 9's dictionary; never go above it
XZ_MEM_SLACK = 1 << 20          # decoder state beyond the dictionary (gate limit = dict + this)


def xz_dict(n):
    """Dictionary = the stream rounded up to a power of two (>= 4 KiB, <= 64 MiB).
    LZMA2 cannot reference more data than the stream holds, so a larger dictionary gains no bytes,
    but the decoder allocates all of it (preset 9: 64 MiB for a 164 KB stream)."""
    return min(XZ_DICT_MAX, max(4096, 1 << max(0, n - 1).bit_length()))


def xz_compress(stream):
    return lzma.compress(stream, format=lzma.FORMAT_XZ, filters=[
        {'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME, 'dict_size': xz_dict(len(stream))}])


def decodes_within(payload, stream, limit):
    """True if liblzma decodes payload to stream under a hard memory limit (bytes)."""
    try:
        return lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=limit).decompress(payload) == stream
    except lzma.LZMAError:
        return False


def original_v1(path):
    """Exact original v1 bytes of a cube at any supported step, or None if not a member candidate."""
    src = open(path, 'rb').read()
    if src[:2] == b'PK' or src.lstrip()[:3] == b'---':
        return None
    try:
        d = json.loads(src.decode('utf-8'))
    except Exception:
        return None
    fam, step = ct.step_of(d) if isinstance(d, dict) else (None, None)
    if step == 'ccs_v1':
        return src
    if step in ('ccs_v1_min', 'text_compact_v3') and \
            (fam == 'cube_context_store' or (d.get('lineage') or {}).get('source_family') == 'cube_context_store'):
        return ct.INVERSE[step](src)[0]
    return None


def member_v1(path, cache):
    """Exact original v1 bytes of a member: unbundled for a stub, edge-inverted for a file."""
    if is_stub(path):
        bpath = os.path.join(os.path.dirname(path), json.load(open(path, encoding='utf-8'))['bundle'])
        if bpath not in cache:
            cache[bpath] = read_bundle(bpath)
        return unbundle_v1(path, cache)
    return original_v1(path)


def lineage_of(v1):
    """Same lineage dict as the S4 edge writes: data-free v1 skeleton + how to re-serialize it."""
    d = json.loads(v1)
    raw = recover('cube_context_store', d)[1]
    skel = json.loads(json.dumps(d))
    for s in skel['snapshots']:
        s['flat_data'] = None
    skel['current']['flat_data'] = None
    return raw, ct.lineage_dict(d, v1, raw, skel)


def build(folder):
    """-> (bundle_bytes, {path: stub_bytes}, skipped). Reads only."""
    texts, skels, members, stubs, skipped = [], [], {}, {}, []
    cache = {}
    for fn in sorted(os.listdir(folder)):
        p = os.path.join(folder, fn)
        if not (fn.endswith('.skill') and os.path.isfile(p)):
            continue
        try:
            v1 = member_v1(p, cache)
            if v1 is None:
                skipped.append((fn, 'not a cube_context_store member'))
                continue
            raw, lin = lineage_of(v1)
        except Exception as e:
            skipped.append((fn, f'{type(e).__name__}: {e}'))
            continue
        texts.append((fn, raw))
        skels.append((fn, json.dumps(lin, separators=(',', ':')).encode()))
    pos = 0
    for fn, raw in texts:
        members[fn] = {'off': pos, 'len': len(raw), 'raw_hash': canon_hash(raw)}
        pos += len(raw)
    for fn, sk in skels:
        members[fn].update(skel_off=pos, skel_len=len(sk))
        pos += len(sk)
    stream = b''.join(r for _, r in texts) + b''.join(s for _, s in skels)
    payload = xz_compress(stream)
    header = json.dumps({'version': 1, 'codec': 'lzma', 'xz_dict': xz_dict(len(stream)), 'stream_len': len(stream),
                         'stream_hash': canon_hash(stream), 'payload_hash': canon_hash(payload),
                         'members': members}, separators=(',', ':')).encode()
    bundle = MAGIC + struct.pack('<I', len(header)) + header + payload
    for fn, m in members.items():
        lin = json.loads(stream[m['skel_off']:m['skel_off'] + m['skel_len']])
        stubs[os.path.join(folder, fn)] = json.dumps(
            {'skill_type': 'cube_bundle_ref', 'version': 1, 'bundle': BUNDLE_NAME, 'member': fn,
             'canonical_hash': m['raw_hash'], 'src_sha': lin['src_sha']},
            separators=(',', ':')).encode()
    return bundle, stubs, skipped


def header_of(b):
    """bundle bytes -> (header dict, xz payload). No decode, no hash checks."""
    if b[:8] != MAGIC:
        raise ValueError('not a cube bundle')
    n = struct.unpack('<I', b[8:12])[0]
    return json.loads(b[12:12 + n]), b[12 + n:]


def read_bundle(path):
    b = open(path, 'rb').read()
    if b[:8] != MAGIC:
        raise ValueError(f'{path}: not a cube bundle')
    header, payload = header_of(b)
    if canon_hash(payload) != header['payload_hash']:
        raise ValueError('bundle payload hash mismatch')
    stream = lzma.decompress(payload)
    if len(stream) != header['stream_len'] or canon_hash(stream) != header['stream_hash']:
        raise ValueError('bundle stream hash mismatch')
    return header, stream


def bundle_diff(bpath, fresh):
    """Why an existing bundle differs from a fresh build (read-only): codec settings, sizes, and which members'
    text or lineage bytes changed. -> dict"""
    oh, ost = read_bundle(bpath)
    nh, npay = header_of(fresh)
    nst = lzma.decompress(npay)

    def parts(h, st):
        return {fn: (st[m['off']:m['off'] + m['len']], st[m['skel_off']:m['skel_off'] + m['skel_len']])
                for fn, m in h['members'].items()}
    op, np_ = parts(oh, ost), parts(nh, nst)
    return {'same_stream': ost == nst, 'old_dict': oh.get('xz_dict') or XZ_DICT_MAX, 'new_dict': nh['xz_dict'],
            'old_bytes': os.path.getsize(bpath), 'new_bytes': len(fresh),
            'added': sorted(set(np_) - set(op)), 'removed': sorted(set(op) - set(np_)),
            'text_changed': sorted(f for f in op.keys() & np_.keys() if op[f][0] != np_[f][0]),
            'lineage_changed': sorted(f for f in op.keys() & np_.keys() if op[f][1] != np_[f][1]),
            'order_changed': [f for f in op if f in np_] != [f for f in np_ if f in op]}


def describe_diff(x):
    why = []
    if x['old_dict'] != x['new_dict']:
        why.append(f"xz dictionary {x['old_dict']:,} -> {x['new_dict']:,} B (decoder RAM)")
    for k in ('added', 'removed', 'text_changed', 'lineage_changed'):
        if x[k]:
            why.append(f"{k.replace('_', ' ')}: {len(x[k])} ({', '.join(x[k][:3])}{', ...' if len(x[k]) > 3 else ''})")
    if x['order_changed']:
        why.append('member order changed')
    if x['same_stream']:
        why.append('member data identical')
    return '; '.join(why) + f"; bundle {x['old_bytes']:,} -> {x['new_bytes']:,} B"


def unbundle_v1(stub_path, bundle_cache=None):
    """Stub -> exact original v1 bytes (verified against src_sha)."""
    stub = json.load(open(stub_path, encoding='utf-8'))
    bpath = os.path.join(os.path.dirname(stub_path), stub['bundle'])
    header, stream = (bundle_cache or {}).get(bpath) or read_bundle(bpath)
    m = header['members'][stub['member']]
    raw = stream[m['off']:m['off'] + m['len']]
    if canon_hash(raw) != m['raw_hash'] or m['raw_hash'] != stub['canonical_hash']:
        raise ValueError(f'{stub["member"]}: member hash mismatch')
    lin = json.loads(stream[m['skel_off']:m['skel_off'] + m['skel_len']])
    d = ct.fill_skeleton(lin['skeleton'], raw, lin.get('layout'))
    v1 = ct.SERIALIZERS[lin['serializer'] or 'compact'](d)
    if sha(v1) != lin['src_sha'] or sha(v1) != stub['src_sha']:
        raise ValueError(f'{stub["member"]}: rebuilt v1 is not the original')
    return v1


def state(store):
    return (store.compression_depth, store.compression_bases, store.current_flat_data, store.current_side,
            [(s.depth, s.label, s.side, s.char_count, s.hash, s.flat_data) for s in store.snapshots])


def gate(folder, bundle, stubs, hermes):
    """Per member, in a temp copy: real Hermes stub load == original v1 load, decompress_all lossless,
    exact inverse. -> {member: (ok, note)}"""
    out = {}
    header, payload = header_of(bundle)
    limit = header.get('xz_dict', XZ_DICT_MAX) + XZ_MEM_SLACK
    stream = lzma.decompress(payload)
    if not decodes_within(payload, stream, limit):             # decoder RAM bound, enforced by liblzma
        return {p: (False, f'bundle needs more than {limit:,} B to decode') for p in stubs}
    with tempfile.TemporaryDirectory() as tmp:
        sdir, vdir = os.path.join(tmp, 's'), os.path.join(tmp, 'v')
        os.makedirs(sdir)
        os.makedirs(vdir)
        open(os.path.join(sdir, BUNDLE_NAME), 'wb').write(bundle)
        cache = {os.path.join(sdir, BUNDLE_NAME): read_bundle(os.path.join(sdir, BUNDLE_NAME))}
        real_cache = {}
        for path, stub in stubs.items():
            fn = os.path.basename(path)
            sp, vp = os.path.join(sdir, fn), os.path.join(vdir, fn)
            open(sp, 'wb').write(stub)
            v1 = member_v1(path, real_cache)
            open(vp, 'wb').write(v1)
            try:
                if unbundle_v1(sp, cache) != v1:
                    raise ValueError('inverse differs')
                a = hermes.CubeContextStore.load_skill(sp)
                raw, lin = lineage_of(v1)
                if lin.get('layout'):
                    # another writer's file: Hermes reads its original only in that writer's terms, so compare the
                    # stub with the same lineage rebuilt directly (the exact inverse above covers the bytes)
                    b = hermes.CubeContextStore._from_lineage(lin, raw, 'cube_bundle')
                else:
                    b = hermes.CubeContextStore.load_skill(vp)
                if state(a) != state(b):
                    raise ValueError('Hermes state from stub != from original')
                L = a.decompress_all()
                want = ''.join(chr(c) for c in recover('cube_context_store', json.loads(v1))[0] if c != 0)
                if not all(l['hash_valid'] for l in L) or L[0]['original_text'] != want:
                    raise ValueError('Hermes decompress_all not lossless')
                out[path] = (True, 'ok')
            except Exception as e:
                out[path] = (False, f'{type(e).__name__}: {e}')
    return out


def write_atomic(path, blob):
    tmp = path + '.bundle.tmp'
    with open(tmp, 'wb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if sha(open(path, 'rb').read()) != sha(blob):
        raise RuntimeError(f'post-write verify failed: {path}')


def is_stub(path):
    try:
        return json.load(open(path, encoding='utf-8')).get('skill_type') == 'cube_bundle_ref'
    except Exception:
        return False


def do_apply(folder, bundle, stubs, results):
    bpath = os.path.join(folder, BUNDLE_NAME)
    if os.path.exists(bpath):                                   # rebundle: keep the old one
        dest = os.path.join(ct.BACKUP_DIR, datetime.datetime.now().strftime('%Y%m%d'),
                            f'{os.path.basename(folder)}__{BUNDLE_NAME}.{datetime.datetime.now():%H%M%S%f}.bak')
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(bpath, dest)
    write_atomic(bpath, bundle)
    read_bundle(bpath)                                          # verify what landed on disk
    unchanged = 0
    for path, stub in stubs.items():
        if open(path, 'rb').read() == stub:                     # existing stub, still valid
            unchanged += 1
            continue
        r = {'path': path, 'from': 'member', 'to': 'bundle_s5', 'bundle': bpath,
             'bytes_before': os.path.getsize(path), 'bytes_after': len(stub),
             'gates': {'pass': results[path][0]}, 'status': 'READY', '_blob': stub}
        ct.apply(r, folder)
    return unchanged


def do_revert(folder):
    bpath = os.path.join(folder, BUNDLE_NAME)
    cache = {bpath: read_bundle(bpath)}
    stubs = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
             if f.endswith('.skill') and is_stub(os.path.join(folder, f))]
    for p in stubs:
        v1 = unbundle_v1(p, cache)
        ct.apply({'path': p, 'from': 'bundle_s5', 'to': 'ccs_v1', 'bytes_before': os.path.getsize(p),
                  'bytes_after': len(v1), 'gates': {'pass': True}, 'status': 'READY', '_blob': v1}, folder)
    if not any(is_stub(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith('.skill')):
        dest = os.path.join(ct.BACKUP_DIR, datetime.datetime.now().strftime('%Y%m%d'),
                            f'{os.path.basename(folder)}__{BUNDLE_NAME}.{datetime.datetime.now():%H%M%S}.bak')
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(bpath, dest)
        print(f'bundle moved to {dest}')
    return len(stubs)


def main():
    ap = argparse.ArgumentParser(description='S5: one bundle per folder + a stub at every cube path.')
    ap.add_argument('folder')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--revert', action='store_true')
    args = ap.parse_args()
    folder = os.path.abspath(args.folder)
    hermes = ct.hermes_ccs
    print(f'folder={folder}  mode={"APPLY" if args.apply else "REVERT" if args.revert else "DRY-RUN"}')

    if args.revert:
        n = do_revert(folder)
        print(f'reverted {n} stubs to their original v1 bytes (sha256-checked). '
              f'Run migrate.bat apply to return them to S1.')
        return
    has_bundle = os.path.exists(os.path.join(folder, BUNDLE_NAME))
    has_stubs = any(is_stub(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith('.skill'))
    if has_stubs and not has_bundle:
        env.refuse(f'stubs present but {BUNDLE_NAME} is missing.')
    if args.apply and not hasattr(hermes.CubeContextStore, '_from_bundle_ref'):
        env.refuse('the installed Hermes cube_context_store cannot read bundle stubs '
                 '(install the Phase 4b patch first). Hermes would break.')

    bundle, stubs, skipped = build(folder)
    new = [q for q in stubs if not is_stub(q)]
    if not stubs:
        for fn, why in skipped:
            print(f'  skip {fn}: {why}')
        env.refuse(f'no cube file in {folder} can be bundled ({len(skipped)} skipped): an empty bundle saves nothing')
    if has_bundle:
        bpath = os.path.join(folder, BUNDLE_NAME)
        print(f'rebundle: {len(stubs) - len(new)} existing members + {len(new)} new files')
        if not new and open(bpath, 'rb').read() == bundle:
            print('nothing to rebundle.')
            return
        if not new:
            print(f'bundle format changed: a fresh build differs from {BUNDLE_NAME}: '
                  f'{describe_diff(bundle_diff(bpath, bundle))}')
    before = sum(os.path.getsize(p) for p in stubs) + \
        (os.path.getsize(os.path.join(folder, BUNDLE_NAME)) if has_bundle else 0)
    after = len(bundle) + sum(len(s) for s in stubs.values())
    gate_mod = hermes if hasattr(hermes.CubeContextStore, '_from_bundle_ref') else None
    results = gate(folder, bundle, stubs, gate_mod) if gate_mod else \
        {p: (False, 'installed Hermes cannot read stubs yet') for p in stubs}
    ok = sum(v[0] for v in results.values())
    for p, (good, note) in results.items():
        if not good:
            print(f'  GATE_FAIL {os.path.basename(p)}: {note}')
    for fn, why in skipped:
        print(f'  skip {fn}: {why}')
    print(f'members: {len(stubs)}   gates pass: {ok}/{len(stubs)}   skipped: {len(skipped)}')
    print(f'bytes: {before:,} -> {after:,}  (bundle {len(bundle):,} + stubs {after - len(bundle):,})')
    if after >= before and not has_bundle:
        env.refuse(f'a bundle would not save bytes here ({before:,} -> {after:,} B)')
    if args.apply:
        if ok != len(stubs):
            print('GATE_FAIL: not every member passed its gates (all-or-nothing for a bundle).')
            sys.exit(env.EXIT_GATE)
        unchanged = do_apply(folder, bundle, stubs, results)
        print(f'APPLIED: {BUNDLE_NAME} ({len(stubs)} members); {len(stubs) - unchanged} stubs written, '
              f'{unchanged} existing stubs unchanged. backups: {ct.BACKUP_DIR}')
    elif ok == len(stubs):
        print('dry run: nothing written. Re-run with --apply.')


if __name__ == '__main__':
    env.run(main)
