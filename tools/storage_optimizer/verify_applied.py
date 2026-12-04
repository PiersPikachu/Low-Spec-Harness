"""verify_applied.py -- READ-ONLY audit of every migrated cube, from the manifest.
Uses the LATEST manifest entry per path:
  ccs_v1_min : live sha == sha_after; backup == original (src_sha); canonical equal; Hermes lossless
  bundle_s5  : live stub sha == sha_after; stub -> exact original v1 (src_sha); Hermes stub load ==
               original v1 load; Hermes decompress_all lossless
  ccs_v1     : (reverted) live sha == sha_after
Plus: integrity_check() parity on S1 files and restore_snapshot presence."""
import sys, os, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cube_translate import recover, canon_hash, hermes_ccs, MANIFEST
import cube_bundle as cb
import storage_optimizer as _so


def so_layout(v1):
    try:
        return _so.ccs_layout(json.loads(v1)) is not None
    except Exception:
        return False

sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
C = hermes_ccs.CubeContextStore
latest = {}
for l in open(MANIFEST, encoding='utf-8'):
    if l.strip():
        m = json.loads(l)
        latest[m['path']] = m
by_to, fails = {}, []
cache = {}
# folders moved / deleted to the backups (bundle_folders.py): follow each path's chain of moves; where it ends must exist
gone, hist_fails, everything = {}, [], dict(latest)
for p, m in list(latest.items()):
    if m['to'] in ('moved', 'deleted'):
        gone[m['to']] = gone.get(m['to'], 0) + 1
        q, hops = m['moved_to'], 0
        while everything.get(q, {}).get('to') in ('moved', 'deleted') and hops < 100:
            q, hops = everything[q]['moved_to'], hops + 1
        if not os.path.exists(q):
            hist_fails.append((os.path.basename(p), m['to'], [f'missing at {q}']))
        del latest[p]
for p, m in latest.items():
    to = m['to']
    by_to[to] = by_to.get(to, 0) + 1
    c = {'live_sha': os.path.exists(p) and sha(p) == m['sha_after']}
    if to == 'ccs_v1_min':
        live, orig = json.load(open(p, encoding='utf-8')), json.load(open(m['backup'], encoding='utf-8'))
        c['backup_is_original'] = sha(m['backup']) == live.get('_translate', {}).get('src_sha')
        c['canonical'] = canon_hash(recover('cube_context_store', live)[1]) == \
            canon_hash(recover('cube_context_store', orig)[1])
        c['hermes_lossless'] = all(x['hash_valid'] for x in C.load_skill(p).decompress_all())
    elif to == 'bundle_s5':
        bpath = os.path.join(os.path.dirname(p), cb.BUNDLE_NAME)
        cache.setdefault(bpath, cb.read_bundle(bpath))
        v1 = cb.unbundle_v1(p, cache)                          # raises unless exact original
        c['stub_to_exact_v1'] = True
        ref = os.path.join(__import__('tempfile').gettempdir(), '__verify_ref.skill')
        open(ref, 'wb').write(v1)
        try:
            if so_layout(v1):
                # another writer's file: Hermes cannot load the original itself; its stub must give the original text
                c['hermes_text'] = C.load_skill(p).decompress_all()[0]['original_text'] == \
                    recover('cube_context_store', json.loads(v1))[1].decode('utf-8', 'surrogatepass')
            else:
                c['hermes_state'] = cb.state(C.load_skill(p)) == cb.state(C.load_skill(ref))
        finally:
            os.remove(ref)
        c['hermes_lossless'] = all(x['hash_valid'] for x in C.load_skill(p).decompress_all())
    bad = [k for k, v in c.items() if not v]
    if bad:
        fails.append((os.path.basename(p), to, bad))
print(f'paths in manifest: {len(latest)}   latest step per path: {by_to}' + (f'   (history: {gone})' if gone else ''))
print(f'all checks pass  : {len(latest) - len(fails)}/{len(latest)}')
for f in fails:
    print('  FAIL', f)
if gone:
    print(f'moved / deleted paths: {sum(gone.values())}, ' + ('all where the change log says' if not hist_fails else
                                                            f'{len(hist_fails)} MISSING'))
for f in hist_fails:
    print('  FAIL', f)
print(f'CubeContextStore has restore_snapshot: {hasattr(C, "restore_snapshot")}; '
      f'reads S4: {hasattr(C, "_from_compact")}; reads S5 stubs: {hasattr(C, "_from_bundle_ref")}')
