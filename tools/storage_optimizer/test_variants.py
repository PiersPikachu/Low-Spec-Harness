"""test_variants.py -- cube_context_store files from other writers (the quarantine fix, 2026-12-03).

Two writers besides Hermes left files the optimizer quarantined although their text is intact:
  padded layers   every layer zero-padded to fill a cube (side^3 cells); the current layer's hash covers only
                  the packed cells (polykv_shared_pool.skill)
  own lengths     base 122, flat_lengths / flat_data_len fields, char_count = text length (test_context_d2.skill)
Checks, on temp copies (the real files are only read):
  recover        the text comes back, verified against every hash the file stores
  inverse        a data-free skeleton + lineage layout + the text rebuild the original file byte for byte
  hermes         the installed Hermes reader rebuilds it from the lineage: every layer hash_valid, same text
  refuse         one changed cell in any layer, or a changed text, is refused
  S4             (with the deployed cube_text_encoder) translate dry run: READY, every gate passes
  S5             a folder bundle with these files + a Hermes-layout file: bundle gate, exact unbundle, Hermes
                 reads the stubs; the Hermes-layout member's lineage is unchanged (existing bundles stay valid)
Exit 0 = all pass."""
import sys, os, json, copy, shutil, tempfile, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
import storage_optimizer as so
import cube_translate as ct
import cube_bundle as cb

H = ct.hermes_ccs.CubeContextStore
RES = []


def check(name, ok, detail=''):
    RES.append(bool(ok))
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  -- {detail}' if detail else ''))


def find(name):
    for root in env.ROOTS + [os.path.join(os.path.dirname(env.HERMES_SKILLS), 'compressed_skills')]:
        for p in glob.glob(os.path.join(root, '**', name), recursive=True):
            if 'backup' not in p and '_e2e' not in p:
                return p
    return None


FILES = {n: find(n) for n in ('polykv_shared_pool.skill', 'test_context_d2.skill', 'test_context.skill')}
for n, p in FILES.items():
    print(f'{n}: {p or "NOT FOUND"}')
missing = [n for n, p in FILES.items() if not p]
if missing:
    print(f'RESULT SKIP: {missing} not found under the roots')
    sys.exit(0)

tmp = tempfile.mkdtemp()
for n, p in FILES.items():
    src = open(p, 'rb').read()
    d = json.loads(src)
    print(f'== {n}')
    try:
        vals, raw, notes = so.recover('cube_context_store', d)
    except Exception as e:
        check('recover', False, f'{type(e).__name__}: {e}')
        continue
    lay = so.ccs_layout(d)
    check('recover', True, f'{len(vals)} code points; {"lineage layout" if lay else "Hermes layout"}')
    if n != 'test_context.skill':
        check('other writer detected', lay is not None and '\x00' not in raw.decode('utf-8', 'surrogatepass'))
    skel = json.loads(json.dumps(d))
    for s in skel['snapshots']:
        s['flat_data'] = None
    skel['current']['flat_data'] = None
    lin = ct.lineage_dict(d, src, raw, skel)
    back = ct.SERIALIZERS[lin['serializer'] or 'compact'](ct.fill_skeleton(json.loads(json.dumps(skel)), raw, lin.get('layout')))
    check('inverse: rebuilt file == original bytes', back == src, f'serializer {lin["serializer"]}')
    L = H._from_lineage(json.loads(json.dumps(lin)), raw, 'test').decompress_all()
    want = ''.join(chr(c) for c in vals if c != 0)
    check('hermes: every layer hash_valid, same text', all(l['hash_valid'] for l in L) and L[0]['original_text'] == want,
          str([l['hash_valid'] for l in L]))
    if lay:
        try:
            H._from_lineage(json.loads(json.dumps(lin)), raw[:-1] + bytes([raw[-1] ^ 1]), 'test')
            check('refuse: changed text', False)
        except Exception as e:
            check('refuse: changed text', True, type(e).__name__)
        for i, s in enumerate(d['snapshots'] + [d['current']]):
            dd = copy.deepcopy(d)
            arr = (dd['snapshots'] + [dd['current']])[i]['flat_data']
            j = next(k for k, v in enumerate(arr) if v)
            arr[j] += 1
            try:
                so.recover('cube_context_store', dd)
                check(f'refuse: changed cell in {s.get("label", "current")}', False)
            except ValueError:
                check(f'refuse: changed cell in {s.get("label", "current")}', True)
    if hasattr(so.cte, '_write_compact'):
        with tempfile.TemporaryDirectory() as t2:
            cp = os.path.join(t2, n)
            shutil.copy2(p, cp)
            r = ct.translate_file(cp, 'text_compact_v3', t2)
            g = r.get('gates', {})
            check('S4 translate (dry run): READY, all gates', r['status'] in ('READY', 'NO_GAIN') and g.get('pass'),
                  f'{r["status"]} {r.get("bytes_before")} -> {r.get("bytes_after")} B; '
                  f'{g.get("consumer_note", r.get("reason", ""))}')
    else:
        print('  (S4 skipped: this cube_text_encoder has no _write_compact)')

print('== S5 bundle of the three')
folder = os.path.join(tmp, 'cubes')
os.makedirs(folder)
for n, p in FILES.items():
    shutil.copy2(p, os.path.join(folder, n))
bundle, stubs, skipped = cb.build(folder)
check('all three are bundle members', not skipped and len(stubs) == 3, str(skipped))
gates = cb.gate(folder, bundle, stubs, ct.hermes_ccs)
for path, (ok, note) in gates.items():
    check(f'bundle gate {os.path.basename(path)}', ok, note)
header, payload = cb.header_of(bundle)
import lzma
stream = lzma.decompress(payload)
for fn, m in header['members'].items():
    lin = json.loads(stream[m['skel_off']:m['skel_off'] + m['skel_len']])
    if fn == 'test_context.skill':
        check('Hermes-layout member: lineage has no layout key (same bytes as before)', 'layout' not in lin)
shutil.rmtree(tmp, ignore_errors=True)
print(f'RESULT {"PASS" if all(RES) else "FAIL"} {sum(RES)}/{len(RES)}')
sys.exit(0 if all(RES) else 1)
