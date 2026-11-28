"""e2e_hermes_check.py -- the REAL Hermes consumer on every S1 file in a folder.
Usage: python e2e_hermes_check.py <folder> <label>"""
import sys, glob, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import optimizer_env as env
sys.path.insert(0, env.HERMES_CCS_DIR)
import cube_context_store as h

n = ok = 0
for p in glob.glob(os.path.join(sys.argv[1], '*.skill')):
    d = json.load(open(p))
    if not d.get('_translate'):
        continue
    n += 1
    layers = h.CubeContextStore.load_skill(p).decompress_all()
    ok += all(l['hash_valid'] for l in layers)
print(f'HERMES {sys.argv[2]}: decompress_all lossless (all hash_valid) on {ok}/{n} S1 files')
if n == 0:
    print(f'HERMES {sys.argv[2]}: FAIL: no S1 files tested')
