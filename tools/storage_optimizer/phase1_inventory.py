"""phase1_inventory.py -- READ-ONLY inventory of cube files for the storage optimizer.

For every data cube under the given roots:
  - identifies family + schema (cube_context_store v1, knowledge_pack v1, text_cube v1/v2/v3)
  - cube_context_store: decodes current -> depth 0 with correct per-depth lengths,
    checks every snapshot hash, and replays the original writer's decompress()
    to test the snapshots[-1] trim bug
  - measures bytes at each candidate storage step
Never writes to a cube. Writes only phase1_report.json next to this script.
ASCII-only console output (cp1252 safe).
"""
import sys, os, json, hashlib, zlib, lzma, base64

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

SKIP_DIRS = {'venv', 'node_modules', 'site-packages', '.git', '__pycache__'}
DATA_TYPES = {'cube_context_store', 'knowledge_pack', 'text_cube', 'text_cube_compact',
              'scc_cube_compress'}


def h_cells(cells):
    return 'sha256:' + hashlib.sha256(
        json.dumps(cells, separators=(',', ':')).encode()).hexdigest()


def jbytes(obj):
    return len(json.dumps(obj, separators=(',', ':')).encode())


def unpack(cells, B):
    out = []
    for v in cells:
        out.extend(((v // B**3) % B, (v // B**2) % B, (v // B) % B, v % B))
    return out


def depth_lengths(d):
    """Exact value count at each depth k < D, taken from snapshots.
    Prefers 'pre_compress_depth_k' labels; reports conflicts."""
    lens, conflicts = {}, []
    for s in d['snapshots']:
        k, n = s['depth'], s['char_count']
        if k in lens and lens[k] != n:
            conflicts.append((k, lens[k], n))
        if s['label'].startswith('pre_compress_depth_') or k not in lens:
            lens[k] = n
    return lens, conflicts


def ccs_decode(d):
    """Correct reverse: current -> depth 0, trimming each layer to its true length."""
    D, bases = d['compression_depth'], d['compression_bases']
    cur = d['current']['flat_data']
    lens, conflicts = depth_lengths(d)
    per_depth = {D: cur}
    for k in range(D - 1, -1, -1):
        if k not in lens:
            raise ValueError(f'no length recorded for depth {k}')
        cur = unpack(cur, bases[k])[:lens[k]]
        per_depth[k] = cur
    return per_depth, conflicts


def pack(values, B):
    """Hermes CubeContextStore.compress(): groups of 4, zero-padded, a*B^3+b*B^2+c*B+d."""
    v = list(values) + [0] * (-len(values) % 4)
    return [v[i] * B**3 + v[i + 1] * B**2 + v[i + 2] * B + v[i + 3] for i in range(0, len(v), 4)]


def ccs_layout_decode(d):
    """Other cube_context_store writers (not Hermes): layers zero-padded to fill a cube (side^3 cells; the
    polykv writer) or carrying their own lengths and a small base (the cube-local-agent writer). Their rule:
    every stored layer is the packing of the stored layer below it, followed only by zeros; each snapshot's
    hash covers its whole stored list; the current layer's hash covers the whole list or just the packed
    cells (before the cube padding); depth 0 is the text followed by zero padding.
    -> (text code points, layout). Raises ValueError where any of that does not hold exactly."""
    D, bases = d['compression_depth'], [int(b) for b in d['compression_bases']]
    snaps, cur = d['snapshots'], d['current']['flat_data']
    if len(bases) < D:
        raise ValueError(f'{len(bases)} bases for depth {D}')
    by_depth = {}
    for s in snaps:
        if h_cells(s['flat_data']) != s['hash']:
            raise ValueError(f'snapshot {s["label"]!r}: hash does not cover its stored cells')
        if s['depth'] in by_depth and s['flat_data'] != by_depth[s['depth']]:
            raise ValueError(f'two different layers stored at depth {s["depth"]}')
        by_depth.setdefault(s['depth'], s['flat_data'])
    if 0 not in by_depth:
        raise ValueError('no depth-0 layer stored')
    L = {0: by_depth[0]}
    hl = None
    for k in range(D):
        p = pack(L[k], bases[k])
        stored = cur if k + 1 == D else by_depth.get(k + 1)
        if stored is None:
            raise ValueError(f'no layer stored at depth {k + 1}')
        if stored[:len(p)] != p or any(stored[len(p):]):
            raise ValueError(f'depth {k + 1} is not the packing of depth {k} followed by zeros')
        L[k + 1] = stored
        if k + 1 == D:
            hl = len(stored) if h_cells(stored) == d['current'].get('hash') else \
                len(p) if h_cells(stored[:len(p)]) == d['current'].get('hash') else None
    if D == 0:
        hl = len(cur) if h_cells(cur) == d['current'].get('hash') else None
    if hl is None:
        raise ValueError('current hash covers neither the whole layer nor its packed cells')
    s0 = next(s for s in snaps if s['depth'] == 0)
    T = s0.get('char_count')
    if not isinstance(T, int) or T > len(L[0]):
        T = d.get('char_count') if isinstance(d.get('char_count'), int) else len(L[0])
    if T > len(L[0]) or any(L[0][T:]):
        raise ValueError(f'text length {T} leaves non-zero cells after the text')
    layout = {'writer': 'padded_layers', 'text_len': T, 'layer_len': [len(L[k]) for k in range(D)],
              'stored_len': {'current': len(cur), 'snapshots': [len(s['flat_data']) for s in snaps]},
              'current_hash_len': hl}
    return L[0][:T], layout


def layout_layers(text_cp, bases, D, layout):
    """Inverse of ccs_layout_decode: every layer, as that writer stored it, from the text alone."""
    L = {0: list(text_cp) + [0] * (layout['layer_len'][0] - len(text_cp))} if D else {0: list(text_cp)}
    for k in range(D):
        p = pack(L[k], int(bases[k]))
        n = layout['layer_len'][k + 1] if k + 1 < D else len(p)
        L[k + 1] = p + [0] * (n - len(p))
    return L


def layout_fill(skel, text_cp, layout):
    """Put every stored list back into a data-free skeleton (flat_data None), padded as the writer stored it."""
    D = skel['compression_depth']
    L = layout_layers(text_cp, skel['compression_bases'], D, layout)
    if D == 0:
        L[0] = list(text_cp) + [0] * (layout['stored_len']['current'] - len(text_cp))
    for s, n in zip(skel['snapshots'], layout['stored_len']['snapshots']):
        s['flat_data'] = L[s['depth']] + [0] * (n - len(L[s['depth']]))
    top = L[D]
    skel['current']['flat_data'] = top + [0] * (layout['stored_len']['current'] - len(top))
    return skel


def ccs_writer_replay(d):
    """Replays CubeContextStore.decompress(): trims to snapshots.pop().char_count."""
    D, bases = d['compression_depth'], d['compression_bases']
    cur = list(d['current']['flat_data'])
    snaps = list(d['snapshots'])
    oks = []
    for k in range(D - 1, -1, -1):
        cur = unpack(cur, bases[k])
        if snaps:
            s = snaps.pop()
            cur = cur[:s['char_count']]
            oks.append(h_cells(cur) == s['hash'])
    return cur, oks


def step_sizes(text_bytes, header_bytes=400):
    """Bytes at the text-side candidate steps (raw, zlib, lzma, v3-compact estimate)."""
    z = len(zlib.compress(text_bytes, 9))
    x = len(lzma.compress(text_bytes, format=lzma.FORMAT_ALONE,
                          preset=9 | lzma.PRESET_EXTREME))
    best = min(len(text_bytes), z, x)
    return {'raw_utf8': len(text_bytes), 'zlib9': z, 'lzma9e': x,
            'v3_est': -(-best * 4 // 3) + header_bytes}


def analyse_ccs(d, disk):
    r = {'family': 'cube_context_store', 'depth': d['compression_depth'],
         'n_snapshots': len(d['snapshots']), 'disk': disk, 'json_min': jbytes(d)}
    cur = d['current']['flat_data']
    r['current_hash_ok'] = h_cells(cur) == d['current'].get('hash')
    per_depth, conflicts = ccs_decode(d)
    r['length_conflicts'] = conflicts
    bad = [(s['depth'], s['label']) for s in d['snapshots']
           if h_cells(per_depth[s['depth']]) != s['hash']]
    r['snapshot_hash_fail'] = bad
    base = per_depth[0]
    r['n_values_d0'] = len(base)
    r['canonical_hash'] = h_cells(base)          # == depth-0 snapshot hash format
    wr, oks = ccs_writer_replay(d)
    r['writer_replay_hash_ok'] = oks
    r['writer_replay_lossless'] = (wr == base)
    snapless = {k: v for k, v in d.items() if k != 'snapshots'}
    snapless['depth_lengths'] = [len(per_depth[k]) for k in range(r['depth'])]
    r['S1_snapless'] = jbytes(snapless)
    try:
        tb = ''.join(chr(c) for c in base).encode('utf-8', 'surrogatepass')
        r.update(step_sizes(tb))
        r['zero_values'] = sum(1 for c in base if c == 0)
    except (ValueError, OverflowError) as e:
        r['text_error'] = str(e)
    return r


def shape(v, depth=0):
    """Short structural description of a JSON value (for unknown schemas)."""
    if isinstance(v, dict):
        if depth >= 2:
            return '{%d keys}' % len(v)
        return '{' + ', '.join(f'{k}:{shape(x, depth + 1)}' for k, x in list(v.items())[:12]) + '}'
    if isinstance(v, list):
        return f'list[{len(v)}]' + (f'<{shape(v[0], depth + 1)}>' if v else '')
    if isinstance(v, str):
        return f'str{len(v)}'
    return type(v).__name__


def analyse(path):
    raw = open(path, 'rb').read()
    if raw[:2] == b'PK' or raw.lstrip()[:3] == b'---':
        return None                                  # skill package / SKILL.md, not data
    try:
        d = json.loads(raw.decode('utf-8'))
    except Exception:
        return None
    if not isinstance(d, dict) or d.get('skill_type') not in DATA_TYPES:
        return None
    t = d['skill_type']
    try:
        if t == 'cube_context_store':
            r = analyse_ccs(d, len(raw))
        else:
            r = {'family': t, 'disk': len(raw), 'json_min': jbytes(d)}
            if t == 'knowledge_pack':
                r['shape'] = shape(d)
    except Exception as e:
        r = {'family': t, 'disk': len(raw), 'error': f'{type(e).__name__}: {e}'}
    r['version'] = d.get('version')
    r['file_sha'] = hashlib.sha256(raw).hexdigest()[:16]
    return r


def main(roots):
    rows = []
    for root in roots:
        for dp, dns, fns in os.walk(root):
            dns[:] = [x for x in dns if x not in SKIP_DIRS]
            for fn in fns:
                if fn.endswith('.skill') or (fn.startswith('cube') and fn.endswith('.json')):
                    p = os.path.join(dp, fn)
                    r = analyse(p)
                    if r:
                        r['path'] = p
                        rows.append(r)
    seen, uniq = set(), []
    for r in rows:
        r['duplicate'] = r['file_sha'] in seen
        seen.add(r['file_sha'])
        if not r['duplicate']:
            uniq.append(r)

    print(f'{"family":<22}{"v":>2} {"disk":>9} {"S1 snap":>9} {"v3 est":>8} '
          f'{"snaps":>5} {"snapOK":>6} {"wrOK":>5} {"dup":>4}  file')
    for r in rows:
        ccs = r['family'] == 'cube_context_store' and 'error' not in r
        print(f'{r["family"]:<22}{str(r.get("version")):>2} {r["disk"]:>9,} '
              f'{(r.get("S1_snapless") or 0):>9,} {(r.get("v3_est") or 0):>8,} '
              f'{(r.get("n_snapshots") if ccs else "-"):>5} '
              f'{("yes" if ccs and not r["snapshot_hash_fail"] else "NO" if ccs else "-"):>6} '
              f'{("yes" if ccs and r["writer_replay_lossless"] else "NO" if ccs else "-"):>5} '
              f'{("dup" if r["duplicate"] else ""):>4}  {os.path.basename(r["path"])}'
              + (f'  ERROR {r["error"]}' if 'error' in r else ''))
    return rows, uniq


def summarise(rows, uniq):
    def tot(rs, k):
        return sum(r.get(k) or 0 for r in rs)
    ccs = [r for r in uniq if r['family'] == 'cube_context_store' and 'error' not in r]
    print('\n=== SUMMARY (unique files only) ===')
    print(f'files scanned: {len(rows)}   unique: {len(uniq)}   duplicates: {len(rows) - len(uniq)}')
    fams = {}
    for r in uniq:
        fams.setdefault(r['family'], []).append(r)
    for f, rs in fams.items():
        print(f'  {f:<22} n={len(rs):<3} disk={tot(rs, "disk"):>10,} B')
    if ccs:
        print(f'cube_context_store steps (sum over {len(ccs)} unique files):')
        for k, label in (('disk', 'S0  on disk (indented JSON)'),
                         ('json_min', 'S0m minified JSON'),
                         ('S1_snapless', 'S1  drop derivable snapshots'),
                         ('raw_utf8', 'S3  raw UTF-8 text'),
                         ('v3_est', 'S4  v3 compact (best codec, base64)')):
            print(f'  {label:<38} {tot(ccs, k):>10,} B')
        print(f'  snapshot hash failures : {sum(1 for r in ccs if r["snapshot_hash_fail"])}')
        print(f'  current hash failures  : {sum(1 for r in ccs if not r["current_hash_ok"])}')
        print(f'  length conflicts       : {sum(1 for r in ccs if r["length_conflicts"])}')
        print(f'  writer replay lossy    : {sum(1 for r in ccs if not r["writer_replay_lossless"])}'
              f' of {len(ccs)} (depth>=2 files: {sum(1 for r in ccs if r["depth"] >= 2)})')
        print(f'  files with 0-valued code points: {sum(1 for r in ccs if r.get("zero_values"))}')
    errs = [r for r in rows if 'error' in r]
    for r in errs:
        print(f'  ERROR {r["path"]}: {r["error"]}')
    for r in uniq:
        if r['family'] == 'knowledge_pack':
            print(f'knowledge_pack shape ({os.path.basename(r["path"])}): {r["shape"][:400]}')


if __name__ == '__main__':
    import optimizer_env as env
    roots = sys.argv[1:] or env.ROOTS
    rows, uniq = main(roots)
    summarise(rows, uniq)
    out = env.state_path('phase1_report.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1)
    print(f'\nreport -> {out}')
