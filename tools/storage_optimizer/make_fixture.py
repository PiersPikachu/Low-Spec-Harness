"""make_fixture.py <out_dir> -- rebuild the cubes folder as it was BEFORE any storage step, from the
backups recorded in translate_manifest.jsonl (first backup per path = the original). Plus the quarantined
files, which no step touches. Tests use this so they never depend on the live folder's current step."""
import sys, os, json, glob, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
LIVE = env.CUBES_DIR


def make(out):
    os.makedirs(out, exist_ok=True)
    first = {}
    for l in open(os.path.join(env.STATE, 'translate_manifest.jsonl'), encoding='utf-8'):
        if l.strip():
            m = json.loads(l)
            if os.path.dirname(m['path']).lower() == LIVE.lower():
                first.setdefault(m['path'], m)           # earliest entry per path -> its original
    for path, m in first.items():
        shutil.copy2(m['backup'], os.path.join(out, os.path.basename(path)))
    for q in glob.glob(os.path.join(LIVE, 'polykv*.skill')):
        shutil.copy2(q, out)
    n = len(glob.glob(os.path.join(out, '*.skill')))
    print(f'fixture: {n} original cube files -> {out}')
    return n


if __name__ == '__main__':
    if make(sys.argv[1]) == 0:
        print('FAIL: no original cubes found (manifest empty or STATE points elsewhere)')
        sys.exit(env.EXIT_ERROR)
