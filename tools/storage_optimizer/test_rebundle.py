"""test_rebundle.py -- Phase 4c end-to-end on a temp COPY of the bundled cubes folder (installed Hermes).
Simulates knowledge_ingestion adding 2 cubes, then: planner sees 'rebundle'; rebundle gates; existing
stubs byte-identical; Hermes (same process, cached old bundle) reads the new bundle; revert exact."""
import sys, os, json, glob, shutil, tempfile, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_translate as ct
import cube_bundle as cb
import storage_optimizer as so

import optimizer_env as env
REAL = env.CUBES_DIR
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
check('bundle replaced, old one backed up', sha(os.path.join(copy, cb.BUNDLE_NAME)) != bundle0 and
      len(glob.glob(os.path.join(ct.BACKUP_DIR, '*', 'cubes___bundle.cvb.*.bak'))) == 1)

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

print('revert')
n = cb.do_revert(copy)
exact = sum(sha(os.path.join(copy, fn)) == hashlib.sha256(v1).hexdigest() for fn, v1 in refs.items())
check('revert -> all 45 exact original v1 bytes, bundle moved out', n == 45 and exact == 45 and
      not os.path.exists(os.path.join(copy, cb.BUNDLE_NAME)), f'{exact}/45')

shutil.rmtree(tmp, ignore_errors=True)
print(f'\nRESULT: {sum(RES)}/{len(RES)} checks pass' + ('' if all(RES) else '  <-- FAILURES'))
sys.exit(0 if all(RES) else 1)
