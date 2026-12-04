"""test_hermes_patch.py -- ORIGINAL vs PATCHED cube_context_store on the real cubes. Read-only on cubes.
Usage: python test_hermes_patch.py [patched_module_dir]   (default: .\\staging)"""
import sys, os, json, glob, tempfile, importlib.util, hashlib, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(HERE)
sys.path.insert(0, OPT)
import optimizer_env as env
ORIG_PATH = os.path.join(env.STATE, 'backup', 'hermes_src', 'cube_context_store.py.orig')
# --installed: the live Hermes module (env.HERMES_CCS_DIR); a folder: that module; none: .\staging
PATCHED_DIR = env.HERMES_CCS_DIR if sys.argv[1:2] == ['--installed'] else \
    (sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'staging'))
if not os.path.exists(ORIG_PATH):
    # a machine that never patched Hermes (e.g. a fresh install): nothing to compare against
    print(f'RESULT SKIP: no original Hermes module backup at {ORIG_PATH}\n'
          '      (only where hermes_patch\\install_hermes_patch.bat ran; set the state folder to the one holding it)')
    sys.exit(0)
IV_PATH = env.IV_PATH


def load(name, path):
    import importlib.machinery
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O = load('ccs_orig', ORIG_PATH)
P = load('cube_context_store', os.path.join(PATCHED_DIR, 'cube_context_store.py'))
sys.modules['cube_context_store'] = P              # what Hermes consumers import by name
sys.path.insert(0, OPT)
import cube_translate as ct                       # S4 forward edge + canonical recovery

# Fixtures from the ORIGINALS, independent of the live folder's current step (S1, S5, ...):
# the first ccs_v1_min backup per path = original of a migrated cube; the first bundle_s5 backup of a
# path never migrated = original depth-0 cube. Rebuilt in a temp folder as it was before any step.
M = [json.loads(l) for l in open(os.path.join(env.STATE, 'translate_manifest.jsonl'), encoding='utf-8') if l.strip()]
first = {}
for m in M:
    first.setdefault((m['path'], m['to']), m)
migrated = {k[0] for k in first if k[1] == 'ccs_v1_min'}
FIX = tempfile.mkdtemp(prefix='ccs_fix_')
S1DIR = os.path.join(FIX, '_s1')
os.makedirs(S1DIR)
S0, S1, D0 = [], [], []
for (path, to), m in sorted(first.items()):
    name = os.path.basename(path)
    if to == 'ccs_v1_min':
        dst = os.path.join(FIX, name)
        shutil.copy2(m['backup'], dst)
        S0.append(dst)
        src = open(dst, 'rb').read()
        s1 = os.path.join(S1DIR, name)
        open(s1, 'wb').write(ct.fwd_ccs_min(json.loads(src), src))
        S1.append(s1)
    elif to == 'bundle_s5' and path not in migrated:
        dst = os.path.join(FIX, name)
        shutil.copy2(m['backup'], dst)
        D0.append(dst)
for q in glob.glob(os.path.join(env.CUBES_DIR, 'polykv*.skill')):
    shutil.copy2(q, FIX)                               # another writer's file (padded layers), untouched by every step
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, ok))
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  -- {detail}' if detail else ''))


def canon_text(path):
    d = json.load(open(path, encoding='utf-8'))
    vals = ct.recover('cube_context_store', d)[0]
    return ''.join(chr(c) for c in vals if c != 0)


def text_after_decompress_all(mod, path):
    L = mod.CubeContextStore.load_skill(path).decompress_all()
    return L[0]['original_text'], all(l['hash_valid'] for l in L)


print(f'files: S0 originals {len(S0)}, S1 live {len(S1)}, depth-0 {len(D0)}')

print('T1 decompress_all on S0 originals (the snapshots.pop() trim bug)')
o_ok = sum(text_after_decompress_all(O, p)[1] for p in S0)
p_res = [text_after_decompress_all(P, p) for p in S0]
check('original is lossy on S0 (bug reproduced)', o_ok == 0, f'{o_ok}/{len(S0)} lossless')
check('patched is lossless on S0', all(ok for _, ok in p_res), f'{sum(ok for _, ok in p_res)}/{len(S0)}')
check('patched S0 text == canonical', all(t == canon_text(p) for (t, _), p in zip(p_res, S0)))

print('T2 integrity_check()')
o_ic = [O.CubeContextStore.load_skill(p).integrity_check() for p in S0 + S1]
p_ic = [P.CubeContextStore.load_skill(p).integrity_check() for p in S0 + S1]
p_deep = [P.CubeContextStore.load_skill(p).integrity_check(deep=True) for p in S0 + S1]
check('original returns False on compressed cubes (bug reproduced)', not any(o_ic), f'{sum(o_ic)} True')
check('patched shallow check True on S0+S1', all(p_ic), f'{sum(p_ic)}/{len(p_ic)}')
check('patched deep check True on S0+S1', all(p_deep), f'{sum(p_deep)}/{len(p_deep)}')
st = P.CubeContextStore.load_skill(S1[0])
st.current_flat_data = list(st.current_flat_data)
st.current_flat_data[0] ^= 1
check('patched check detects a flipped cell', not st.integrity_check())

print('T3 restore_snapshot + integrity_verifier.recover_from_snapshot')
check('original has no restore_snapshot (bug reproduced)', not hasattr(O.CubeContextStore, 'restore_snapshot'))
sys.modules['cube_context_store'] = O
IV_O = load('iv_orig', IV_PATH)
sys.modules['cube_context_store'] = P
check('original: integrity_verifier silently gets CubeContextStore=None', IV_O.CubeContextStore is None)
IV = load('integrity_verifier', IV_PATH)
check('patched: integrity_verifier gets the real CubeContextStore', IV.CubeContextStore is P.CubeContextStore)
cls = next(v for v in vars(IV).values() if isinstance(v, type) and hasattr(v, 'recover_from_snapshot'))
inst = cls.__new__(cls)
rec_ok = 0
for p in S1:
    cube = inst.recover_from_snapshot(P.CubeContextStore, p, 1)
    rec_ok += cube is not None and cube.compression_depth == 1 and cube.integrity_check(deep=True)
check('recover_from_snapshot(depth 1) returns a verified cube on every S1 file', rec_ok == len(S1),
      f'{rec_ok}/{len(S1)}')


print('T4 ingestion path: snapshot_current(batch_) then compress(), twice (knowledge_ingestion.py:197)')
text = canon_text(S0[0])
tmp = tempfile.mkdtemp()
sizes = {}
for tag, mod in (('orig', O), ('patched', P)):
    s = mod.CubeContextStore(label='t4')
    s.encode_text(text)
    for i in range(2):
        s.snapshot_current(label=f'batch_t4_{i}')
        s.compress()
    path = os.path.join(tmp, f't4_{tag}.skill')
    s.save_skill(path)
    sizes[tag] = (os.path.getsize(path), len(json.load(open(path))['snapshots']), path)
check('original writes duplicate snapshots', sizes['orig'][1] == 4, f'{sizes["orig"][1]} snapshots')
check('patched writes one snapshot per depth', sizes['patched'][1] == 2, f'{sizes["patched"][1]} snapshots')
t, ok = text_after_decompress_all(P, sizes['patched'][2])
check('patched ingestion file decompresses losslessly to the text', ok and t == text.replace('\x00', ''))
t2, ok2 = text_after_decompress_all(O, sizes['patched'][2])
check('ORIGINAL reader is also lossless on the patched writer output', ok2 and t2 == t)
check('patched ingestion file is smaller', sizes['patched'][0] < sizes['orig'][0],
      f'{sizes["orig"][0]:,} -> {sizes["patched"][0]:,} B')

print('T5 S4 (text_cube_compact) read shim')
same = txt = 0
for p in S1:
    v1_bytes, _ = ct.INVERSE['ccs_v1_min'](open(p, 'rb').read())     # S1 -> exact original v1
    d1 = json.loads(v1_bytes)
    raw = ct.recover('cube_context_store', d1)[1]
    s4 = os.path.join(tmp, 's4.skill')
    open(s4, 'wb').write(ct.fwd_ccs_compact(d1, v1_bytes, raw, tmp))
    a = P.CubeContextStore.load_skill(s4)
    b = P.CubeContextStore.load_skill(S0[S1.index(p)])   # S4 lineage = the original v1 state
    same += (a.compression_depth, a.compression_bases, a.current_flat_data, a.current_side,
             [(s.depth, s.hash, s.flat_data) for s in a.snapshots]) == \
            (b.compression_depth, b.compression_bases, b.current_flat_data, b.current_side,
             [(s.depth, s.hash, s.flat_data) for s in b.snapshots])
    ta, oka = text_after_decompress_all(P, s4)
    txt += oka and ta == canon_text(p)
check('S4 load == original v1 load (depth, bases, every layer, every snapshot, side)', same == len(S1), f'{same}/{len(S1)}')
check('S4 decompress_all lossless == canonical text', txt == len(S1), f'{txt}/{len(S1)}')
try:
    O.CubeContextStore.load_skill(s4)
    orig_reads = True
except Exception:
    orig_reads = False
check('original cannot read S4 (why the shim is needed)', not orig_reads)


print('T6 regression: same text as the original wherever the original was correct')
reg = [p for p in D0 + S1]
eq = 0
for p in reg:
    to, oko = text_after_decompress_all(O, p)
    tp, okp = text_after_decompress_all(P, p)
    eq += (not oko) or (to == tp and okp)
check('patched == original on every file the original decoded correctly', eq == len(reg), f'{eq}/{len(reg)}')

print('T7 v1 save format unchanged (save_skill bytes)')
byte_eq = 0
for p in D0 + S1:
    a, b = O.CubeContextStore.load_skill(p), P.CubeContextStore.load_skill(p)
    pa, pb = os.path.join(tmp, 'o.skill'), os.path.join(tmp, 'p.skill')
    a.save_skill(pa)
    b.save_skill(pb)
    byte_eq += open(pa, 'rb').read() == open(pb, 'rb').read()
check('save_skill output byte-identical to the original module', byte_eq == len(D0 + S1),
      f'{byte_eq}/{len(D0 + S1)}')

print('T8 compress -> decompress round trip on fresh text, depths 1..3')
rt = 0
for depth in (1, 2, 3):
    s = P.CubeContextStore('t8')
    s.encode_text(text)
    for _ in range(depth):
        s.compress()
    f = os.path.join(tmp, f't8_{depth}.skill')
    s.save_skill(f)
    t, ok = text_after_decompress_all(P, f)
    rt += ok and t == text.replace('\x00', '') and P.CubeContextStore.load_skill(f).integrity_check(deep=True)
check('fresh compress/save/load/decompress_all lossless at depths 1-3', rt == 3, f'{rt}/3')

print('T9 S5 bundle on a temp COPY of the cubes folder: build, gates, apply, revert')
ct.STATE = os.path.join(tmp, 'state')                       # backups + manifest stay in temp
ct.BACKUP_DIR = os.path.join(ct.STATE, 'backup')
ct.MANIFEST = os.path.join(ct.STATE, 'translate_manifest.jsonl')
import cube_bundle as cb
REAL = FIX                                          # the originals folder
copy = os.path.join(tmp, 'cubes')
shutil.copytree(REAL, copy)


def reference_v1(fn):
    """Original v1 file for a member: the S0 backup for migrated files, the file itself otherwise."""
    real = os.path.join(REAL, fn)
    return S0[S1.index(real)] if real in S1 else real


def other_writer(path):
    try:
        return ct.ccs_layout(json.load(open(path, encoding='utf-8'))) is not None
    except Exception:
        return False


# files from other cube writers (polykv: padded layers) are readable since the quarantine fix; their stubs need a
# Hermes reader with layout support (_from_layout). Without it the gate must refuse exactly them.
layout_ok = hasattr(P.CubeContextStore, '_from_layout')
others = sorted(fn for fn in os.listdir(copy) if fn.endswith('.skill') and other_writer(os.path.join(copy, fn)))
bundle, stubs, skipped = cb.build(copy)
res = cb.gate(copy, bundle, stubs, P)
refused = sorted(os.path.basename(q) for q, v in res.items() if not v[0])
check('nothing skipped (other writers\' files are members)', not skipped, str(skipped))
if layout_ok:
    check(f'reader has layout support: every member passes its gates, {len(others)} from other writers included',
          not refused, f'{len(res) - len(refused)}/{len(res)} members')
else:
    check(f'reader has no layout support: the gate refuses exactly the other writers\' files {others}', refused == others,
          str(refused))
    for fn in others:                               # apply/revert below: what this reader can serve
        os.remove(os.path.join(copy, fn))
    bundle, stubs, skipped = cb.build(copy)
    res = cb.gate(copy, bundle, stubs, P)
before = sum(os.path.getsize(q) for q in stubs)
after = len(bundle) + sum(len(x) for x in stubs.values())
check('every bundle member passes its gates', all(v[0] for v in res.values()),
      f'{sum(v[0] for v in res.values())}/{len(res)} members; {before:,} -> {after:,} B')
cb.do_apply(copy, bundle, stubs, res)
loaded = sum(cb.state(P.CubeContextStore.load_skill(q)) ==
             cb.state(P.CubeContextStore.load_skill(reference_v1(os.path.basename(q)))) for q in stubs)
check('after apply: every stub path loads the original v1 state through Hermes', loaded == len(stubs),
      f'{loaded}/{len(stubs)}')
try:
    O.CubeContextStore.load_skill(next(iter(stubs)))
    o_reads = True
except Exception:
    o_reads = False
check('original Hermes cannot read a stub (why the patch is needed)', not o_reads)
n_rev = cb.do_revert(copy)
check('revert restored every stub and moved the bundle out', n_rev == len(stubs) and
      not os.path.exists(os.path.join(copy, cb.BUNDLE_NAME)), f'{n_rev} reverted')
rev_exact = sum(hashlib.sha256(open(q, 'rb').read()).hexdigest() ==
                hashlib.sha256(open(reference_v1(os.path.basename(q)), 'rb').read()).hexdigest() for q in stubs)
check('reverted files are the exact original v1 bytes', rev_exact == len(stubs), f'{rev_exact}/{len(stubs)}')

n_ok = sum(ok for _, ok in RESULTS)
print(f'\nRESULT: {n_ok}/{len(RESULTS)} checks pass' + ('' if n_ok == len(RESULTS) else '  <-- FAILURES'))
sys.exit(0 if n_ok == len(RESULTS) else 1)
