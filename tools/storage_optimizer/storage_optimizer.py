"""storage_optimizer.py -- Phase 2: dimensional-step calculator + cost model (READ-ONLY).

For each data cube it:
  1. detects family + current step and recovers the canonical content (STEP_SPEC.md)
  2. trial-encodes every candidate next step (real bytes, deployed encoder for v3)
  3. verifies each trial round-trips to the canonical hash (and for ccs_v1_min,
     that the ORIGINAL Hermes decompress() becomes lossless)
  4. picks next_step (first rung that pays >= --min-gain) and best_step (smallest
     verified rung allowed by --compat), and emits the edge chain
Writes optimizer_plan.json. Never modifies a cube.

Ladder (text families):
  ccs_v1          S0  as written by Hermes CubeContextStore
  ccs_v1_min      S1  same schema, minified, batch_* duplicate snapshots dropped
                      -> Hermes readers unchanged, decompress() trim bug fixed
  ccs_v2_lean     S2  no snapshots; depth_lengths + canonical_hash (needs new reader)
  text_compact_v3 S4  canonical UTF-8 in codec blocks + lineage (cube_text_encoder reads it)
  text_cube_v1/v2     -> text_compact_v3 via deployed compact_from_cube semantics
"""
import sys, os, json, hashlib, time, tempfile, argparse

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
SCRIPTS = env.CTE_DIR
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)
try:
    import cube_text_encoder as cte                               # deployed v2/v3 encoder (vendor_cte.py copies it)
except ImportError:
    class _NoEncoder:
        """No cube_text_encoder.py (a fresh install): every use is an AttributeError, so hasattr() is False and the
        steps that need it (S4 compact, text_cube files) are reported as not possible instead of crashing."""
        def __getattr__(self, name):
            raise AttributeError(f'cube_text_encoder.py is not available ({SCRIPTS}): {name}')
    cte = _NoEncoder()
from phase1_inventory import ccs_decode, ccs_writer_replay, h_cells, unpack, SKIP_DIRS, ccs_layout_decode

LADDER = {
    'cube_context_store': ['ccs_v1', 'ccs_v1_min', 'ccs_v2_lean', 'text_compact_v3'],
    'text_cube':          ['text_cube_v1', 'text_cube_v2', 'text_compact_v3'],
    'text_cube_compact':  ['text_compact_v3'],
}
COMPAT = {'ccs_v1': 'hermes', 'ccs_v1_min': 'hermes', 'ccs_v2_lean': 'new_reader',
          'text_cube_v1': 'cte', 'text_cube_v2': 'cte', 'text_compact_v3': 'cte'}
POLICY = {'hermes': {'hermes'}, 'cte': {'hermes', 'cte'},
          'any': {'hermes', 'cte', 'new_reader'}}


# -- canonical content -------------------------------------------------------

def canon_bytes(values):
    """Code points -> UTF-8 (surrogatepass). Injective, so lossless."""
    return ''.join(chr(v) for v in values).encode('utf-8', 'surrogatepass')


def canon_hash(b):
    return 'sha256:' + hashlib.sha256(b).hexdigest()


def jdump(obj):
    return json.dumps(obj, separators=(',', ':'))


def detect(d):
    """-> (family, step) or (None, None) for non-cube JSON."""
    t, v = d.get('skill_type'), d.get('version')
    if t == 'cube_context_store':
        return t, ('ccs_v2_lean' if v == 2 else 'ccs_v1')
    if t == 'text_cube':
        return t, f'text_cube_v{v}'
    if t == 'text_cube_compact':
        return t, 'text_compact_v3'
    if t == 'cube_bundle_ref':
        return t, 'bundle_s5'
    return None, None


def ccs_hermes_values(d):
    """Hermes' own layout: stored lists are exact layers, char_count = layer length. -> depth-0 values."""
    if h_cells(d['current']['flat_data']) != d['current'].get('hash'):
        raise ValueError('current hash mismatch (QUARANTINE)')
    per, conflicts = ccs_decode(d)
    if conflicts:
        raise ValueError(f'snapshot length conflicts {conflicts} (QUARANTINE)')
    bad = [s['label'] for s in d['snapshots'] if h_cells(per[s['depth']]) != s['hash']]
    if bad:
        raise ValueError(f'snapshot hash mismatch {bad} (QUARANTINE)')
    return per[0]


def ccs_layout(d):
    """None for a file in Hermes' own layout; the padded-layer layout (lineage 'layout') for another writer's."""
    try:
        ccs_hermes_values(d)
        return None
    except Exception:
        return ccs_layout_decode(d)[1]


def _other_writer(d):
    try:
        return ccs_layout(d) is not None
    except Exception:
        return False


def recover(family, d):
    """Verified canonical recovery. -> (values|None, raw bytes, notes). Raises on integrity failure."""
    notes = []
    if family == 'cube_context_store':
        try:
            vals = ccs_hermes_values(d)
        except Exception as e:
            try:                                      # another writer's layout, verified by its own rules
                vals, layout = ccs_layout_decode(d)
            except Exception as e2:
                raise ValueError(f'{e}; not the padded-layer writer either: {e2}') from None
            notes.append(f'writer variant: padded layers ({layout["text_len"]} code points, layers '
                         f'{layout["layer_len"]} + current {layout["stored_len"]["current"]}); exact via lineage layout')
        if any(0xD800 <= v <= 0xDFFF for v in vals):
            notes.append('lone surrogates: v3 decode_text() strict UTF-8 will fail; bytes still lossless')
        return vals, canon_bytes(vals), notes
    if family == 'text_cube':
        dec = cte._decode_all(d)                      # verifies stored + decoded hashes
        return None, bytes(dec['r']), notes
    if family == 'text_cube_compact':
        return None, cte._compact_raw(d), notes        # verifies block + full hashes
    raise ValueError(f'unknown family {family}')


# -- trial encoders (each returns measured bytes + verification) -------------

def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def ccs_min_snapshots(d):
    """One snapshot per depth (prefer pre_compress_depth_k), ascending, so that
    snapshots.pop() in Hermes decompress() always returns the right layer."""
    D, keep = d['compression_depth'], []
    for k in range(D):
        at_k = [s for s in d['snapshots'] if s['depth'] == k]
        pre = [s for s in at_k if s['label'] == f'pre_compress_depth_{k}']
        if not (pre or at_k):
            raise ValueError(f'no snapshot for depth {k}')
        keep.append((pre or at_k)[0])
    return keep


def trial_ccs_v1_min(d, vals):
    new = dict(d, snapshots=ccs_min_snapshots(d))
    text = jdump(new)
    t0 = time.perf_counter()
    back = json.loads(text)
    wr, oks = ccs_writer_replay(back)            # the ORIGINAL Hermes trim logic
    ok = wr == vals and all(oks) and len(oks) == d['compression_depth']
    return {'bytes': len(text.encode()), 'ok': ok, 'decode_ms': _ms(t0),
            'note': 'Hermes decompress() lossless' if ok else
            'n/a: another writer\'s layout (Hermes would re-pad it)' if _other_writer(d) else 'Hermes replay FAILED'}


def depth_meta(d):
    lay = ccs_layout(d)
    if lay:
        return lay['layer_len'], [None] * d['compression_depth']
    per, _ = ccs_decode(d)
    D = d['compression_depth']
    sides = {s['depth']: s['side'] for s in d['snapshots']}
    return ([len(per[k]) for k in range(D)], [sides.get(k) for k in range(D)])


def lean_decode(s):
    cur = s['current']['flat_data']
    for k in range(s['compression_depth'] - 1, -1, -1):
        cur = unpack(cur, s['compression_bases'][k])[:s['depth_lengths'][k]]
    return cur


def trial_ccs_v2_lean(d, raw):
    lens, _ = depth_meta(d)
    new = {'skill_type': 'cube_context_store', 'version': 2, 'label': d['label'],
           'compression_depth': d['compression_depth'],
           'compression_bases': d['compression_bases'], 'depth_lengths': lens,
           'canonical_hash': canon_hash(raw), 'current': d['current']}
    text = jdump(new)
    t0 = time.perf_counter()
    back = json.loads(text)
    ok = canon_hash(canon_bytes(lean_decode(back))) == back['canonical_hash']
    return {'bytes': len(text.encode()), 'ok': ok, 'decode_ms': _ms(t0),
            'note': 'needs ccs_v2 reader (Phase 4)'}


def ccs_lineage(d, raw):
    lens, sides = depth_meta(d)
    return {'source_family': 'cube_context_store', 'source_version': d.get('version', 1),
            'label': d['label'], 'compression_depth': d['compression_depth'],
            'compression_bases': [str(b) for b in d['compression_bases']],
            'depth_lengths': lens, 'depth_sides': sides,
            'current_side': d['current'].get('side'),
            'snapshot_labels': [s['label'] for s in ccs_min_snapshots(d)],
            'canonical_hash': canon_hash(raw), 'value_space': 'unicode_codepoints'}


def trial_compact(raw, lineage, src_path, family, tmpdir):
    """S4. ccs: _write_compact on canonical bytes + lineage key.
    text_cube: the deployed compact_from_cube() edge (keeps t_ranges)."""
    out = os.path.join(tmpdir, 'trial.compact.skill')
    if family == 'text_cube':
        cte.compact_from_cube(src_path, out, verbose=False)
    else:
        cte._write_compact(raw, 256, [0] * len(raw), None, out,
                           cte._MIN_BLOCK, cte._MAX_BLOCK, 'auto', False)
    sk = json.load(open(out, encoding='utf-8'))
    if lineage:
        sk['lineage'] = lineage
        with open(out, 'w', encoding='utf-8') as f:
            f.write(jdump(sk))
    size = os.path.getsize(out)
    t0 = time.perf_counter()
    back = json.load(open(out, encoding='utf-8'))
    got = cte._compact_raw(back)                 # block + raw_hash + g_hist verified
    ok = got == raw and back['raw_hash'] == canon_hash(raw)
    codecs = sorted({b['codec'] for b in back['blocks']})
    return {'bytes': size, 'ok': ok, 'decode_ms': _ms(t0),
            'note': f'codecs={codecs} blocks={len(back["blocks"])}'}


TRIALS = {
    'ccs_v1_min':      lambda ctx: trial_ccs_v1_min(ctx['d'], ctx['vals']),
    'ccs_v2_lean':     lambda ctx: trial_ccs_v2_lean(ctx['d'], ctx['raw']),
    'text_compact_v3': lambda ctx: trial_compact(
        ctx['raw'], ctx['lineage'], ctx['path'], ctx['family'], ctx['tmp']),
}


# -- planner -----------------------------------------------------------------

def plan_file(path, args, tmp):
    raw_file = open(path, 'rb').read()
    if raw_file[:2] == b'PK' or raw_file.lstrip()[:3] == b'---':
        return None
    try:
        d = json.loads(raw_file.decode('utf-8'))
    except Exception:
        return None
    family, step = detect(d) if isinstance(d, dict) else (None, None)
    if not family:
        return None
    rec = {'path': path, 'family': family, 'step': step, 'disk': len(raw_file),
           'file_sha': hashlib.sha256(raw_file).hexdigest()}
    if family == 'cube_bundle_ref':
        import cube_bundle as cb                       # lazy: cube_bundle imports this module
        try:
            v1 = cb.unbundle_v1(path)                  # member + bundle + exact-v1 verified
            raw = recover('cube_context_store', json.loads(v1))[1]
            rec.update(status='BUNDLED', canonical_hash=canon_hash(raw), canonical_bytes=len(raw),
                       best_bytes=len(raw_file), bundle=os.path.join(os.path.dirname(path), d['bundle']),
                       src_sha=d['src_sha'])               # sha of the exact v1 the bundle rebuilds
        except Exception as e:
            rec.update(status='QUARANTINE', reason=f'stub: {type(e).__name__}: {e}')
        return rec
    try:
        vals, raw, notes = recover(family, d)
    except Exception as e:
        rec.update(status='QUARANTINE', reason=f'{type(e).__name__}: {e}')
        return rec
    rec.update(canonical_hash=canon_hash(raw), canonical_bytes=len(raw), notes=notes)
    ctx = {'d': d, 'vals': vals, 'raw': raw, 'path': path, 'family': family, 'tmp': tmp,
           'lineage': ccs_lineage(d, raw) if family == 'cube_context_store' else None}
    ladder = LADDER[family]
    cands = {}
    for rung in ladder[ladder.index(step) + 1:]:
        if rung in TRIALS:
            try:
                cands[rung] = TRIALS[rung](ctx)
            except Exception as e:
                cands[rung] = {'ok': False, 'note': f'{type(e).__name__}: {e}'}
            cands[rung]['compat'] = COMPAT[rung]
            if cands[rung].get('bytes'):
                cands[rung]['gain'] = round(1 - cands[rung]['bytes'] / rec['disk'], 4)
    rec['candidates'] = cands
    allowed = POLICY[args.compat]
    good = [r for r in ladder if r in cands and cands[r]['ok']
            and COMPAT[r] in allowed and cands[r].get('gain', 0) >= args.min_gain]
    rec['next_step'] = good[0] if good else None
    rec['best_step'] = min(good, key=lambda r: cands[r]['bytes']) if good else None
    if rec['best_step']:
        i, j = ladder.index(step), ladder.index(rec['best_step'])
        rec['rung_path'] = ladder[i:j + 1]
        rec['edge'] = f"{step} -> {rec['best_step']}"
        rec['best_bytes'] = cands[rec['best_step']]['bytes']
        rec['status'] = 'PLAN'
    else:
        rec['status'] = 'AT_FLOOR'
        rec['best_bytes'] = rec['disk']
    return rec


def best_under(rec, policy, min_gain, deletes=False):
    """Bytes the file would occupy at its best verified rung under a policy.
    deletes=False: lossless translation steps only (every file stays). deletes=True: DUPLICATE and
    DERIVABLE files count as 0 B -- that needs a delete step, which the optimizer does not have."""
    if rec['status'] in ('BUNDLED', 'QUARANTINE'):
        return rec['disk']                               # stub (bundle counted per folder) / untouched
    if rec['status'] in ('DUPLICATE', 'DERIVABLE') and deletes:
        return 0
    ok = [c['bytes'] for r, c in rec.get('candidates', {}).items()
          if c['ok'] and COMPAT[r] in POLICY[policy] and c.get('gain', 0) >= min_gain]
    return min(ok + [rec['disk']])


def cross_file(recs):
    """Copies of bundled members, byte-identical duplicates, then same-canonical-content files."""
    by_src = {r['src_sha']: r['path'] for r in recs if r['status'] == 'BUNDLED' and r.get('src_sha')}
    by_canon = {r['canonical_hash']: r['path'] for r in recs if r['status'] == 'BUNDLED'}
    for r in recs:                                       # the bundle already holds these exactly
        if r['status'] not in ('PLAN', 'AT_FLOOR'):
            continue
        if r['file_sha'] in by_src:
            r.update(status='DUPLICATE', of=by_src[r['file_sha']],
                     note='byte-identical to a bundled member; the bundle rebuilds it exactly')
        elif r.get('canonical_hash') in by_canon:
            r.update(status='DERIVABLE', of=by_canon[r['canonical_hash']],
                     note='same canonical content as a bundled member')
    first = {}
    for r in recs:
        if r['file_sha'] in first and r['status'] not in ('QUARANTINE', 'BUNDLED', 'DUPLICATE', 'DERIVABLE'):
            r.update(status='DUPLICATE', of=first[r['file_sha']])
        else:
            first.setdefault(r['file_sha'], r['path'])
    groups = {}
    for r in recs:
        if r['status'] in ('PLAN', 'AT_FLOOR'):
            groups.setdefault(r['canonical_hash'], []).append(r)
    for g in groups.values():
        if len(g) > 1:
            keep = min(g, key=lambda r: r['best_bytes'])
            for r in g:
                if r is not keep:
                    r.update(status='DERIVABLE', of=keep['path'],
                             note='same canonical content; regenerate via inverse edge')


def _under(path, d):
    path, d = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(d))
    return path == d or path.startswith(d.rstrip(os.sep) + os.sep)


def walk(roots, skip=()):
    """Cube files under the roots. Never the optimizer's own state folder (plans, backups) or `skip` (a trial
    temp dir): those can sit inside a scanned root (the harness lives under Hermes) and would show up as
    duplicates. A root that is itself inside one of them is still walked (tests run on temp copies)."""
    for root in roots:
        cut = [d for d in (env.STATE, *skip) if d and not _under(root, d)]
        for dp, dns, fns in os.walk(root):
            dns[:] = [x for x in dns if x not in SKIP_DIRS and not any(_under(os.path.join(dp, x), d) for d in cut)]
            for fn in fns:
                if fn.endswith('.skill') or (fn.startswith('cube') and fn.endswith('.json')):
                    yield os.path.join(dp, fn)


def _reader_note(rs):
    """Another writer's file can only become a stub if the Hermes reader the gates use rebuilds its layout."""
    import cube_translate as ct
    if hasattr(ct.hermes_ccs.CubeContextStore, '_from_layout'):
        return ''
    other = [r for r in rs if r.get('family') == 'cube_context_store' and
             any('writer variant' in n for n in r.get('notes', []))]
    return (f'; GATE WILL REFUSE: {len(other)} from another writer and this Hermes reader has no layout support '
            f'(install hermes_patch\\staging first)') if other else ''


def collection_pass(recs):
    """Per folder: BUNDLED folders (bundle counted once; new v1 files -> 'rebundle') and S5
    candidates (>= 2 Hermes-readable cube_context_store files, measured by a real in-memory build)."""
    import cube_bundle as cb
    out = {}
    folders = sorted({os.path.dirname(r['path']) for r in recs})
    for folder in folders:
        rs = [r for r in recs if os.path.dirname(r['path']) == folder]
        bpath = os.path.join(folder, cb.BUNDLE_NAME)
        stubs = [r for r in rs if r['status'] == 'BUNDLED']
        loose = [r for r in rs if r['family'] == 'cube_context_store' and r['status'] in ('PLAN', 'AT_FLOOR')]
        if not os.path.exists(bpath) and len(loose) < 2:
            continue
        try:
            bundle, new_stubs, _ = cb.build(folder)          # in memory, nothing written
            s5 = len(bundle) + sum(len(x) for x in new_stubs.values())
        except Exception as e:
            out[folder] = {'state': 'ERROR', 'members': 0, 'now_bytes': 0, 's5_bytes': 0,
                           'bundle_bytes': 0, 'action': f'{type(e).__name__}: {e}'}
            continue
        if os.path.exists(bpath):
            try:
                diff = cb.bundle_diff(bpath, bundle)
            except Exception as e:
                diff = {'added': [], 'error': f'{type(e).__name__}: {e}'}
            # a file a fresh build would add is a new member whatever its own status (e.g. the DUPLICATE copy of
            # a file that was quarantined before): count its bytes now, its stub after
            loose += [r for r in rs if os.path.basename(r['path']) in diff['added'] and r not in loose]
        now = sum(r['disk'] for r in stubs + loose)
        if os.path.exists(bpath):
            bsize = os.path.getsize(bpath)
            for r in loose:
                r.update(next_step='rebundle', best_step='rebundle', edge=f"{r['step']} -> bundle_s5")
            stale = not loose and open(bpath, 'rb').read() != bundle     # older codec settings or lineage
            if loose:
                action = f'{len(loose)} new files ({", ".join(os.path.basename(r["path"]) for r in loose[:3])}' + \
                    (', ...' if len(loose) > 3 else '') + ') -> bundle.bat apply (rebundle)' + _reader_note(loose)
            elif stale:
                why = diff.get('error') or cb.describe_diff(diff)
                action = f'differs from a fresh build ({why}) -> bundle.bat apply (rebundle)'
            else:
                action = 'up to date'
            out[folder] = {'state': 'BUNDLED', 'members': len(stubs) + len(loose), 'now_bytes': now + bsize,
                           's5_bytes': s5, 'bundle_bytes': bsize, 'action': action}
        else:
            out[folder] = {'state': 'CANDIDATE', 'members': len(loose), 'now_bytes': now, 's5_bytes': s5,
                           'bundle_bytes': 0, 'action': 'bundle.bat apply "<folder>"' + _reader_note(loose)}
    return out


def main():
    ap = argparse.ArgumentParser(description='Plan the next dimensional storage step (read-only).')
    ap.add_argument('roots', nargs='*', default=env.ROOTS)
    ap.add_argument('--compat', choices=list(POLICY), default='cte',
                    help='hermes: Hermes readers only | cte: + cube_text_encoder | any: + new readers')
    ap.add_argument('--min-gain', type=float, default=0.10, help='minimum fractional saving per step')
    args = ap.parse_args()
    import cube_translate as ct                       # lazy: it imports this module
    if ct.HERMES_READS_S4:
        COMPAT['text_compact_v3'] = 'hermes'          # patched Hermes reads S4 (Phase 4)

    recs = []
    with tempfile.TemporaryDirectory() as tmp:
        for p in walk(args.roots, skip=[tmp]):
            r = plan_file(p, args, tmp)
            if r:
                recs.append(r)
    cross_file(recs)
    collection = collection_pass(recs)

    print(f'{"status":<10} {"step":<16} {"disk":>9} {"next":<16} {"best":<16} {"best B":>8} {"gain":>6}  '
          f'{"folder":<20} file')
    for r in recs:
        gain = 1 - r['best_bytes'] / r['disk'] if r.get('best_bytes') is not None else 0
        extra = f'  [{r["reason"]}]' if 'reason' in r else \
            f'  [= {os.path.basename(os.path.dirname(r["of"]))}\\{os.path.basename(r["of"])}]' if 'of' in r else ''
        print(f'{r["status"]:<10} {r["step"]:<16} {r["disk"]:>9,} {str(r.get("next_step") or "-"):<16} '
              f'{str(r.get("best_step") or "-"):<16} {r.get("best_bytes") or 0:>8,} {gain:>6.1%}  '
              f'{os.path.basename(os.path.dirname(r["path"]))[:20]:<20} {os.path.basename(r["path"])}{extra}')

    bad = [(os.path.basename(r['path']), rung, c['note']) for r in recs
           for rung, c in r.get('candidates', {}).items() if not c['ok'] and not c['note'].startswith('n/a')]
    n_na = sum(not c['ok'] and c['note'].startswith('n/a') for r in recs for c in r.get('candidates', {}).values())
    bundles_disk = sum(c['bundle_bytes'] for c in collection.values())
    disk = sum(r['disk'] for r in recs) + bundles_disk
    print('\n=== TOTALS (all scanned files, min_gain=%.0f%%) ===' % (args.min_gain * 100))
    print(f'  on disk now                       {disk:>11,} B')
    totals = {}
    for pol in POLICY:
        tot = sum(best_under(r, pol, args.min_gain) for r in recs) + bundles_disk
        totals[pol] = tot
        print(f'  lossless steps, --compat {pol:<7} {tot:>11,} B   ({disk / max(tot, 1):5.1f}x smaller)')
    dele = sum(best_under(r, args.compat, args.min_gain, deletes=True) for r in recs) + bundles_disk
    n_del = sum(r['status'] in ('DUPLICATE', 'DERIVABLE') for r in recs)
    print(f'  + delete {n_del} DUPLICATE/DERIVABLE {dele:>11,} B   ({disk / max(dele, 1):5.1f}x smaller)'
          f'  [needs a delete step; not built]')
    st = {}
    for r in recs:
        st[r['status']] = st.get(r['status'], 0) + 1
    print(f'  status counts: {st}')
    print(f'  failed trials: {len(bad)}' + (f'  (+{n_na} not applicable: S1 on other writers\' files)' if n_na else ''))
    for b in bad[:10]:
        print(f'    {b}')
    print('  collection (S5) per folder:')
    for folder, c in collection.items():
        print(f"    {c['state']:<11} {c['members']:>3} members  {c['now_bytes']:>10,} -> "
              f"{c['s5_bytes']:>9,} B  {c.get('action', '')}  {folder}")
    notes = sorted({n for r in recs for n in r.get('notes', [])})
    for n in notes:
        print(f'  note: {n}')

    out = env.state_path('optimizer_plan.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'policy': args.compat, 'min_gain': args.min_gain, 'files': recs,
                   'collection': collection,
                   'totals': {'disk': disk, 'lossless': totals[args.compat], 'with_deletes': dele}}, f, indent=1)
    print(f'\nplan -> {out}')


if __name__ == '__main__':
    env.run(main)
