"""test_folders.py -- bundle_folders.py on temporary copies (the real cubes are only read).

Two bundled folders A (2 cubes) and B (1 cube) in a temp tree, own state folder (manifest, backups):
  merge B into A   -> A has 3 stubs, one bundle; every stub rebuilds its exact original; audit passes
  move A           -> stubs work at the new place; old paths logged 'moved'; audit passes
  delete A         -> folder in backup/deleted; audit checks it landed there
  skills / unskills-> each cube's text as data/skills-like .md, byte-equal text; only ours removed
  refusals         -> name clash on merge, move into itself, move onto a non-empty folder: nothing changes
Exit 0 = all pass. The cubes are written by the Hermes reader in a temp folder."""
import sys, os, json, shutil, tempfile, subprocess, glob, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
RES = []


def check(name, ok, detail=''):
    RES.append(bool(ok))
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  -- {detail}' if detail else ''))


tmp = tempfile.mkdtemp()
state = os.path.join(tmp, 'state')
os.makedirs(state)
os.environ['CUBE_OPT_STATE'] = state                    # before the imports: manifest and backups go here
sys.path.insert(0, HERE)
import optimizer_env as env
import cube_bundle as cb
import cube_translate as ct
import storage_optimizer as so

# three small Hermes cubes written by the Hermes reader itself (your own cubes are not touched or needed)
fx = os.path.join(tmp, 'fixtures')
os.makedirs(fx)
H = ct.hermes_ccs.CubeContextStore
cubes = []
for i, t in enumerate(["Lossless compression keeps every bit: " + "the quick brown fox jumps over the lazy dog. " * 12,
                       "Mixture of experts routes each token to a few experts. " * 15,
                       "A cube file stores text as layers of numbers with a hash per layer. \u00dcn\u00efc\u00f6d\u00e9 \u2713 " * 10]):
    st = H(label=f'fixture{i}', side=16)
    st.encode_text(t)
    st.compress()
    cubes.append(os.path.join(fx, f'f{i}.skill'))
    st.save_skill(cubes[-1])
print('cubes:', [os.path.basename(c) for c in cubes])


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'bundle_folders.py'), *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def bundle(folder):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'cube_bundle.py'), folder, '--apply'], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def audit():
    r = subprocess.run([sys.executable, os.path.join(HERE, 'verify_applied.py')], capture_output=True, text=True)
    out = r.stdout + r.stderr
    line = next((l for l in out.splitlines() if l.startswith('all checks pass')), out[-300:])
    n, m = line.split(':')[1].split('/') if line.startswith('all checks pass') else ('0', '1')
    if os.environ.get('TF_DEBUG'):
        print(out)
    return n.strip() == m.strip() and 'FAIL' not in out, line


def originals(folder):
    cache = {}
    return {f: hashlib.sha256(cb.unbundle_v1(os.path.join(folder, f), cache)).hexdigest()
            for f in sorted(os.listdir(folder)) if f.endswith('.skill')}


root = os.path.join(tmp, 'tree')
A, B = os.path.join(root, 'A'), os.path.join(root, 'B')
os.makedirs(A)
os.makedirs(B)
names = ['c0.skill', 'c1.skill', 'c2.skill']
for c, n, d in zip(cubes, names, [A, A, B]):
    shutil.copy2(c, os.path.join(d, n))
want = {n: hashlib.sha256(open(c, 'rb').read()).hexdigest() for c, n in zip(cubes, names)}
open(os.path.join(A, 'notes.txt'), 'w').write('not a cube')
for d in (A, B):
    code, out = bundle(d)
    check(f'bundle {os.path.basename(d)}', code == 0 and 'APPLIED' in out, out.strip().splitlines()[-1][:120])

print('== refusals (nothing changes)')
open(os.path.join(B, 'c0.skill.extra'), 'w').close()
shutil.copy2(os.path.join(A, 'c0.skill'), os.path.join(tmp, 'c0_copy'))
os.makedirs(os.path.join(root, 'C'))
shutil.copy2(cubes[0], os.path.join(root, 'C', 'c0.skill'))
code, out = run('merge', os.path.join(root, 'C'), '--into', A, '--apply')
check('merge with a name in both folders is refused', code == 2 and 'exist in both' in out, out.strip()[-100:])
shutil.rmtree(os.path.join(root, 'C'))
code, out = run('move', A, '--to', os.path.join(A, 'inner'), '--apply')
check('move into itself is refused', code == 2 and os.path.isdir(A), out.strip()[-80:])
code, out = run('move', A, '--to', B, '--apply')
check('move onto a non-empty folder is refused', code == 2 and os.path.isdir(A), out.strip()[-80:])
os.remove(os.path.join(B, 'c0.skill.extra'))

print('== merge B into A')
code, out = run('merge', B, '--into', A)
check('dry run: gates pass, nothing changes', code == 0 and 'gates pass 3/3' in out and len(os.listdir(B)) == 2, out.strip()[-120:])
code, out = run('merge', B, '--into', A, '--apply')
check('merge applied', code == 0 and 'MERGED' in out, out.strip().splitlines()[-1][:120])
check('A: 3 stubs, every one rebuilds its exact original', originals(A) == want, str(originals(A)))
check('B: no .skill file and no bundle left', not [f for f in os.listdir(B) if f.endswith('.skill') or f == cb.BUNDLE_NAME], str(os.listdir(B)))
ok, line = audit()
check('audit after merge', ok, line)

print('== move A')
A2 = os.path.join(tmp, 'moved', 'A2')
os.makedirs(os.path.dirname(A2))
code, out = run('move', A, '--to', A2, '--apply')
check('move applied', code == 0 and 'MOVED' in out and not os.path.exists(A), out.strip().splitlines()[-1][:120])
check('at the new place every stub rebuilds its exact original; other files came too',
      originals(A2) == want and os.path.exists(os.path.join(A2, 'notes.txt')))
C = ct.hermes_ccs.CubeContextStore
check('Hermes reads every stub at the new place', all(all(x['hash_valid'] for x in C.load_skill(os.path.join(A2, n)).decompress_all()) for n in names))
ok, line = audit()
check('audit after move (old paths logged as moved)', ok, line)

print('== harness skills from A2')
sk = os.path.join(tmp, 'skills')
os.makedirs(sk)
open(os.path.join(sk, 'mine.md'), 'w').write('---\nname: mine\n---\nmy own skill\n')
open(os.path.join(sk, 'c1.md'), 'w').write('---\nname: c1\n---\nmy own skill with a cube name\n')
code, out = run('skills', A2, '--skills', sk, '--apply')
made = sorted(f for f in os.listdir(sk) if f.endswith('.md'))
check('skills written; a same-named skill of yours is kept', code == 0 and made == ['c0.md', 'c1.md', 'c2.md', 'mine.md']
      and 'my own skill with a cube name' in open(os.path.join(sk, 'c1.md')).read(), f'{made}; {out.strip().splitlines()[-1][:80]}')
cache = {}
for n in ('c0', 'c2'):
    body = open(os.path.join(sk, f'{n}.md'), encoding='utf-8', newline='').read().split('---\n', 2)[2][:-1]
    text = so.recover('cube_context_store', json.loads(cb.unbundle_v1(os.path.join(A2, f'{n}.skill'), cache)))[1].decode('utf-8')
    check(f'{n}.md holds exactly the cube text', body == text, f'{len(body)} vs {len(text)} chars')
code, out = run('unskills', '--skills', sk, '--apply')
left = sorted(os.listdir(sk))
check('unskills removes only the ones it wrote', code == 0 and left == ['c1.md', 'mine.md'], str(left))

print('== Skill compressor (compress_into.py): copies of the fixtures into a harness-like folder')
D = os.path.join(tmp, 'harness', 'skill_cubes', 'compressed')
before = {c: hashlib.sha256(open(c, 'rb').read()).hexdigest() for c in cubes}
r = subprocess.run([sys.executable, os.path.join(HERE, 'compress_into.py'), '--dest', D, '--bundle', fx], capture_output=True, text=True)
check('dry run writes nothing', r.returncode == 0 and not os.path.exists(D), (r.stdout + r.stderr).strip().splitlines()[-1][:100])
r = subprocess.run([sys.executable, os.path.join(HERE, 'compress_into.py'), '--dest', D, '--bundle', '--apply', fx], capture_output=True, text=True)
out = r.stdout + r.stderr
rows = [l.split('\t') for l in out.splitlines() if l.startswith('FILE\t')]
check('each file compressed on its own (S1 or S4), then bundled', r.returncode == 0 and len(rows) == 3
      and all(x[2] in ('ccs_v1_min', 'text_compact_v3') and int(x[4]) < int(x[3]) for x in rows) and 'BUNDLED' in out,
      out.strip().splitlines()[-1][:120])
cache = {}
check('every file in the folder rebuilds its exact original',
      sorted(hashlib.sha256(cb.member_v1(os.path.join(D, os.path.basename(c)), cache)).hexdigest() for c in cubes) == sorted(before.values()))
check('the originals are unchanged', all(hashlib.sha256(open(c, 'rb').read()).hexdigest() == h for c, h in before.items()))
r = subprocess.run([sys.executable, os.path.join(HERE, 'compress_into.py'), '--dest', D, '--bundle', '--apply', fx], capture_output=True, text=True)
check('again: every file "already there", bundle up to date', r.stdout.count('\tALREADY\t') == 3 and 'bundle up to date' in r.stdout,
      r.stdout.strip().splitlines()[-1][:100])
ok, line = audit()
check('audit with the compressed folder', ok, line)

print('== delete A2')
code, out = run('delete', A2, '--apply')
trash = glob.glob(os.path.join(state, 'backup', 'deleted', '*__A2'))
check('delete: folder moved into the backups', code == 0 and not os.path.exists(A2) and len(trash) == 1, out.strip().splitlines()[-1][:120])
check('the deleted folder still rebuilds every original', trash and originals(trash[0]) == want)
ok, line = audit()
check('audit after delete (checks it landed in the backups)', ok, line)
if trash:
    os.rename(trash[0], trash[0] + '_gone')
    ok, line = audit()
    check('negative control: the deleted folder gone from the backups -> audit FAILS', not ok, line)

shutil.rmtree(tmp, ignore_errors=True)
print(f'RESULT {"PASS" if all(RES) else "FAIL"} {sum(RES)}/{len(RES)}')
sys.exit(0 if all(RES) else 1)
