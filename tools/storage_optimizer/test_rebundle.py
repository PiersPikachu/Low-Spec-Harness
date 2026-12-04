"""test_rebundle.py -- Phase 4c end-to-end on a temp COPY of the bundled cubes folder (installed Hermes).
Simulates knowledge_ingestion adding 2 cubes, then: planner sees 'rebundle'; rebundle gates; existing
stubs byte-identical; Hermes (same process, cached old bundle) reads the new bundle; revert exact."""
import sys, os, json, glob, shutil, tempfile, hashlib, lzma, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_translate as ct
import cube_bundle as cb
import storage_optimizer as so

import optimizer_env as env
REAL = env.CUBES_DIR
if not os.path.isfile(os.path.join(REAL, '_bundle.cvb')):
    print(f'RESULT SKIP: no bundled cubes folder at {REAL} (CUBE_OPT_CUBES / Config optimizer_cubes)')
    sys.exit(0)
H = ct.hermes_ccs.CubeContextStore
RES = []
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def check(name, ok, detail=''):
    RES.append(ok)
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  -- {detail}' if detail else ''))


tmp = tempfile.mkdtemp()
ct.STATE = os.path.join(tmp, 'state')
ct.BACKUP_DIR, ct.MANIFEST = os.path.join(ct.STATE, 'backup'), os.path.join(ct.STATE, 'manifest.jsonl')
copy = os.path.join(tmp, 'cubes')
shutil.copytree(REAL, copy)


def other_writer(path):
    try:
        return not cb.is_stub(path) and ct.ccs_layout(json.load(open(path, encoding='utf-8'))) is not None
    except Exception:
        return False


# loose files from other cube writers (polykv, readable since the quarantine fix) are set aside: the rebundle checks
# below are about the 43 Hermes-layout members; the last section puts them back
others_dir = os.path.join(tmp, 'others')
os.makedirs(others_dir)
others = sorted(fn for fn in os.listdir(copy) if fn.endswith('.skill') and other_writer(os.path.join(copy, fn)))
for fn in others:
    shutil.move(os.path.join(copy, fn), os.path.join(others_dir, fn))
stubs0 = {p: sha(p) for p in glob.glob(os.path.join(copy, '*.skill')) if cb.is_stub(p)}
bundle0 = sha(os.path.join(copy, cb.BUNDLE_NAME))
print(f'copy: {len(stubs0)} stubs + bundle')
check('installed Hermes reads S5 stubs', hasattr(H, '_from_bundle_ref'))

first = sorted(stubs0)[0]
warm = H.load_skill(first)                                  # warm the bundle cache in this process
refs = {}
cache = {}
for p in stubs0:
    refs[os.path.basename(p)] = cb.member_v1(p, cache)      # exact v1 of every existing member


def plan(roots):
    recs = []
    with tempfile.TemporaryDirectory() as t2:
        for p in so.walk(roots):
            r = so.plan_file(p, type('A', (), {'compat': 'cte', 'min_gain': 0.10})(), t2)
            if r:
                recs.append(r)
    so.cross_file(recs)
    return recs, so.collection_pass(recs)


print('Phase 5e: an old-format bundle (preset 9, 64 MiB dictionary) must be rebundled with a sized one')
b, _, _ = cb.build(copy)
h, p = cb.header_of(b)
stream = lzma.decompress(p)
h.pop('xz_dict', None)
p_old = lzma.compress(stream, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
h['payload_hash'] = ct.canon_hash(p_old)
hb = json.dumps(h, separators=(',', ':')).encode()
open(os.path.join(copy, cb.BUNDLE_NAME), 'wb').write(cb.MAGIC + struct.pack('<I', len(hb)) + hb + p_old)
limit = cb.xz_dict(len(stream)) + cb.XZ_MEM_SLACK
check('old-format bundle needs > dict + 1 MiB to decode (liblzma refuses it)',
      not cb.decodes_within(p_old, stream, limit), f'limit {limit:,} B')
recs, col = plan([copy])
check('planner: old-format bundle -> rebundle', 'differs from a fresh build' in col[copy]['action'] and
      'xz dictionary 67,108,864' in col[copy]['action'] and 'member data identical' in col[copy]['action'],
      col[copy]['action'])
bundle, stubs, _ = cb.build(copy)
h2, p2 = cb.header_of(bundle)
check('fresh build: xz_dict = stream rounded up to 2^k, decodes within the limit',
      h2['xz_dict'] == cb.xz_dict(len(stream)) and cb.decodes_within(p2, stream, limit),
      f"xz_dict {h2['xz_dict']:,} for a {len(stream):,} B stream")
check('fresh payload no larger than the old one', len(p2) <= len(p_old), f'{len(p_old):,} -> {len(p2):,} B')
res = cb.gate(copy, bundle, stubs, ct.hermes_ccs)
unchanged = cb.do_apply(copy, bundle, stubs, res) if all(v[0] for v in res.values()) else -1
check('format rebundle: 43/43 gates, every stub byte-identical',
      unchanged == 43 and all(sha(q) == hh for q, hh in stubs0.items()), f'{unchanged} unchanged')
recs, col = plan([copy])
check('planner after format rebundle: up to date', col[copy]['action'] == 'up to date', col[copy]['action'])
bundle0 = sha(os.path.join(copy, cb.BUNDLE_NAME))

print('ingest 2 new cubes exactly like knowledge_ingestion.py (snapshot batch_ + compress, x2)')
for i in (1, 2):
    s = H(label='knowledge_base')
    s.encode_text(f'new ingested chunk {i}\n' + f'Phase 4c rebundle test document {i}. ' * 60)
    for _ in range(2):
        s.snapshot_current(label=f'batch_new{i}')
        s.compress()
    p = os.path.join(copy, f'knowledge_new{i}.skill')
    s.save_skill(p)
    refs[os.path.basename(p)] = open(p, 'rb').read()

recs = []
with tempfile.TemporaryDirectory() as t2:
    for p in so.walk([copy]):
        r = so.plan_file(p, type('A', (), {'compat': 'cte', 'min_gain': 0.10})(), t2)
        if r:
            recs.append(r)
so.cross_file(recs)
col = so.collection_pass(recs)[copy]
new_recs = [r for r in recs if os.path.basename(r['path']).startswith('knowledge_new')]
check('planner: folder BUNDLED with 2 new files', col['state'] == 'BUNDLED' and 'new files' in col['action'],
      col['action'])
check('planner: new files marked rebundle', all(r.get('next_step') == 'rebundle' for r in new_recs),
      str([r.get('next_step') for r in new_recs]))

print('rebundle: build + gates + apply')
bundle, stubs, skipped = cb.build(copy)
res = cb.gate(copy, bundle, stubs, ct.hermes_ccs)
check('every member passes its gates (43 existing + 2 new)', len(stubs) == 45 and all(v[0] for v in res.values()),
      f'{sum(v[0] for v in res.values())}/{len(stubs)}')
unchanged = cb.do_apply(copy, bundle, stubs, res)
check('existing stubs untouched (byte-identical)', unchanged == 43 and all(sha(p) == h for p, h in stubs0.items()),
      f'{unchanged} unchanged')
check('new files became stubs', all(cb.is_stub(os.path.join(copy, f'knowledge_new{i}.skill')) for i in (1, 2)))
check('bundle replaced, old one backed up (one backup per rebundle: format + ingest)',
      sha(os.path.join(copy, cb.BUNDLE_NAME)) != bundle0 and
      len(glob.glob(os.path.join(ct.BACKUP_DIR, '*', 'cubes___bundle.cvb.*.bak'))) == 2)

ok = 0
for fn, v1 in refs.items():
    ref = os.path.join(tmp, 'ref.skill')
    open(ref, 'wb').write(v1)
    ok += cb.state(H.load_skill(os.path.join(copy, fn))) == cb.state(H.load_skill(ref))
check('Hermes (same process, cache warmed on the OLD bundle) loads all 45 == original v1', ok == 45, f'{ok}/45')
L = H.load_skill(os.path.join(copy, 'knowledge_new1.skill')).decompress_all()
check('new member decompress_all lossless', all(l['hash_valid'] for l in L) and
      L[0]['original_text'].startswith('new ingested chunk 1'))

recs = []
with tempfile.TemporaryDirectory() as t2:
    for p in so.walk([copy]):
        r = so.plan_file(p, type('A', (), {'compat': 'cte', 'min_gain': 0.10})(), t2)
        if r:
            recs.append(r)
so.cross_file(recs)
col = so.collection_pass(recs)[copy]
check('planner after rebundle: up to date, 45 members', col['action'] == 'up to date' and col['members'] == 45,
      f"{col['members']} members, {col['action']}")

print('Phase 5e: loose copies of bundled members (like Hermes\\compressed_skills)')
loose = os.path.join(tmp, 'loose')
os.makedirs(loose)
names = sorted(n for n in refs if not n.startswith('knowledge_new'))[:3]
for n in names[:2]:
    open(os.path.join(loose, n), 'wb').write(refs[n])                  # byte-identical
d3 = json.loads(refs[names[2]])
open(os.path.join(loose, names[2]), 'w', encoding='utf-8').write(json.dumps(d3, separators=(',', ':')))
recs, cols = plan([copy, loose])
lr = {os.path.basename(r['path']): r for r in recs if os.path.dirname(r['path']) == loose}
check('byte-identical copies -> DUPLICATE of the stub',
      all(lr[n]['status'] == 'DUPLICATE' and lr[n]['of'] == os.path.join(copy, n) for n in names[:2]),
      str([(n, lr[n]['status']) for n in names]))
check('re-serialized copy -> DERIVABLE of the stub',
      lr[names[2]]['status'] == 'DERIVABLE' and lr[names[2]]['of'] == os.path.join(copy, names[2]))
check('loose folder is not offered as an S5 candidate', loose not in cols, str(cols.get(loose)))
keep = sum(so.best_under(lr[n], 'cte', 0.10) for n in names)
gone = sum(so.best_under(lr[n], 'cte', 0.10, deletes=True) for n in names)
check('totals: lossless keeps the copies, with-deletes counts them as 0', keep > 0 and gone == 0,
      f'lossless {keep:,} B, with deletes {gone:,} B')

if others:
    print(f"other writers' files back in the bundled folder: {others}")
    for fn in others:
        shutil.copy2(os.path.join(others_dir, fn), os.path.join(copy, fn))
    layout_ok = hasattr(H, '_from_layout')
    recs, col = plan([copy])
    act = col[copy]['action']
    check('planner: they are new members to rebundle' + ('' if layout_ok else ', and the gate will refuse them'),
          'new files' in act and (('GATE WILL REFUSE' in act) != layout_ok), act)
    bundle, stubs, skipped = cb.build(copy)
    res = cb.gate(copy, bundle, stubs, ct.hermes_ccs)
    refused = sorted(os.path.basename(q) for q, v in res.items() if not v[0])
    check('gates: ' + ('every member passes (reader has layout support)' if layout_ok else
                       'exactly the other writers\' files are refused (reader has no layout support)'),
          not skipped and refused == ([] if layout_ok else others), f'refused {refused}, skipped {skipped}')
    for fn in others:                               # nothing applied; the revert below covers the 45 members
        os.remove(os.path.join(copy, fn))

print('revert')
n = cb.do_revert(copy)
exact = sum(sha(os.path.join(copy, fn)) == hashlib.sha256(v1).hexdigest() for fn, v1 in refs.items())
check('revert -> all 45 exact original v1 bytes, bundle moved out', n == 45 and exact == 45 and
      not os.path.exists(os.path.join(copy, cb.BUNDLE_NAME)), f'{exact}/45')

shutil.rmtree(tmp, ignore_errors=True)
print(f'\nRESULT: {sum(RES)}/{len(RES)} checks pass' + ('' if all(RES) else '  <-- FAILURES'))
sys.exit(0 if all(RES) else 1)
