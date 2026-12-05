"""check_arch.py -- the parity gate for an architecture file: a tiny random model of MODEL_TYPE (gate.py, needs
transformers + torch), packed with the file, compared tensor by tensor (verify-source) and run against transformers'
logits and greedy tokens (parity.py). PASS means the file describes that model type's forward pass.

  python check_arch.py CUBE_EXE MODEL_TYPE ARCH_JSON WORK_DIR [--set key=value ...]"""
import sys, os, subprocess, shutil

exe, mt, arch, work = sys.argv[1:5]
extra = sys.argv[5:]
here = os.path.dirname(os.path.abspath(__file__))
ck, v = os.path.join(work, mt), os.path.join(work, mt + '_vault')
for d in (ck, v):
    shutil.rmtree(d, ignore_errors=True)


def run(args, **kw):
    print('>', ' '.join(args[1:4]), flush=True)
    r = subprocess.run(args, text=True, capture_output=True, **kw)
    out = (r.stdout + r.stderr).strip().splitlines()
    print('\n'.join('  ' + l for l in out[-12:] if 'Warning' not in l))
    return r.returncode == 0


if not run([sys.executable, os.path.join(here, 'gate.py'), mt, ck] + extra):
    # no reference: transformers could not build this model type / config - says nothing about the file
    print(f'GATE {mt} with {os.path.basename(arch)}: ERROR (no transformers reference model)')
    sys.exit(2)
ok = run([exe, 'pack', ck, v, '--arch', arch])
ok = ok and run([exe, 'verify-source', v, ck])
ok = ok and run([sys.executable, os.path.join(here, 'parity.py'), exe, v, os.path.join(ck, 'golden.json')])
print(f'GATE {mt} with {os.path.basename(arch)}:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
