"""manifest_guard.py -- tests must never write into the real state folder.
  python manifest_guard.py save  <file>   record sha256 + line count of the real manifest
  python manifest_guard.py check <file>   compare; prints a RESULT line, exit 1 if it changed
The real manifest is optimizer_env.STATE (the tab's CUBE_OPT_STATE, or this folder)."""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.pop('CUBE_TRANSLATE_STATE', None)        # the guard looks at the REAL state, never a test's
import optimizer_env as env

MAN = os.path.join(env.STATE, 'translate_manifest.jsonl')


def snap():
    if not os.path.exists(MAN):
        return {'path': MAN, 'sha': None, 'lines': 0}
    b = open(MAN, 'rb').read()
    return {'path': MAN, 'sha': hashlib.sha256(b).hexdigest(), 'lines': b.count(b'\n')}


def main():
    mode, f = sys.argv[1], sys.argv[2]
    if mode == 'save':
        json.dump(snap(), open(f, 'w'))
        return 0
    was, now = json.load(open(f)), snap()
    if was == now:
        print(f"RESULT: real manifest unchanged by the tests ({now['lines']} entries, {MAN})")
        return 0
    print(f"RESULT: FAIL real manifest changed during the tests ({was['lines']} -> {now['lines']} entries, {MAN})")
    return 1


if __name__ == '__main__':
    sys.exit(main())
