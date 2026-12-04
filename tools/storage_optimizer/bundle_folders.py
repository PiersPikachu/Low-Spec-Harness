"""bundle_folders.py -- manage folders of .skill cube files (bundled or not), reversibly.

  move    FOLDER --to DEST     move the whole folder (stubs + _bundle.cvb + every other file) to DEST
  delete  FOLDER               move the whole folder into the backups (backup/deleted/<stamp>__<name>): recoverable
  merge   FOLDER --into DEST   fold FOLDER's .skill files into DEST and bundle DEST again (FOLDER's own bundle is
                               unbundled first; FOLDER is left with its other files, if any)
  skills  FOLDER --skills DIR  write every .skill file's text as a harness skill DIR/<name>.md (author:
                               storage-optimizer; a skill of that name you wrote yourself is never overwritten)
  unskills --skills DIR        remove every harness skill this wrote (author: storage-optimizer)

Without --apply each command only checks and prints what it would do. With --apply:
  - every step is checked before anything is written (names that would collide, every stub decodes to its exact
    original, the merged bundle passes every gate in a temporary folder), else nothing is written (exit 2);
  - a move is checked again at the new place (every stub rebuilds its exact original, the Hermes reader loads it
    with every layer hash valid) and moved back if that fails;
  - the change log (translate_manifest.jsonl) gets a line per cube path: the old path 'moved' / 'deleted' (with
    where it went), the new path the old path's latest record, so audit and revert keep working.
Exit codes as optimizer_env: 0 ok, 1 a gate failed, 2 refused, 3 error."""
import sys, os, json, shutil, tempfile, argparse, datetime, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
import cube_translate as ct
import cube_bundle as cb
import storage_optimizer as so

AUTHOR = 'storage-optimizer'
STAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


def norm(p):
    return os.path.normcase(os.path.realpath(p))


def under(p, d):
    p, d = norm(p), norm(d)
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


def skills_in(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith('.skill') and os.path.isfile(os.path.join(folder, f)))


def latest_records():
    out = {}
    if os.path.exists(ct.MANIFEST):
        for l in open(ct.MANIFEST, encoding='utf-8'):
            if l.strip():
                m = json.loads(l)
                out[m['path']] = m
    return out


def log_line(rec):
    os.makedirs(os.path.dirname(ct.MANIFEST), exist_ok=True)
    with open(ct.MANIFEST, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')


def relocate_records(old_folder, new_folder, verb):
    """Every logged cube path under old_folder: old path -> verb (moved/deleted), new path -> its latest record."""
    n = 0
    for path, m in latest_records().items():
        if m.get('to') in ('moved', 'deleted') or not under(path, old_folder):
            continue
        new = os.path.join(new_folder, os.path.relpath(path, old_folder))
        log_line({'path': path, 'from': m['to'], 'to': verb, 'moved_to': new, 'applied': STAMP})
        if verb == 'moved':
            r = dict(m, path=new, moved_from=path, applied=STAMP)
            if 'bundle' in r:
                r['bundle'] = os.path.join(new_folder, os.path.relpath(r['bundle'], old_folder))
            log_line(r)
        n += 1
    return n


def check_stubs(folder, hermes=True):
    """Every stub in folder rebuilds its exact original (src_sha); Hermes loads it with every layer valid.
    -> list of (file, problem)."""
    bad, cache = [], {}
    C = ct.hermes_ccs.CubeContextStore
    for f in skills_in(folder):
        p = os.path.join(folder, f)
        if not cb.is_stub(p):
            continue
        try:
            cb.unbundle_v1(p, cache)
            if hermes and not all(x['hash_valid'] for x in C.load_skill(p).decompress_all()):
                bad.append((f, 'Hermes: a layer hash is not valid'))
        except Exception as e:
            bad.append((f, f'{type(e).__name__}: {e}'))
    return bad


def original_bytes(p, cache):
    """A .skill file's original (pre-bundle) bytes: the stub's exact v1, or the file itself."""
    return cb.unbundle_v1(p, cache) if cb.is_stub(p) else open(p, 'rb').read()


def text_of(blob):
    d = json.loads(blob)
    fam, _ = so.detect(d)
    if fam is None or fam == 'cube_bundle_ref':
        raise ValueError('not a cube file')
    _, raw, _ = so.recover(fam, d)
    return raw.decode('utf-8', 'surrogatepass')


# -- commands ------------------------------------------------------------------

def cmd_move(folder, dest, apply):
    if os.path.exists(dest) and (not os.path.isdir(dest) or os.listdir(dest)):
        env.refuse(f'{dest} exists and is not an empty folder')
    if under(dest, folder):
        env.refuse('the destination is inside the folder being moved')
    if not os.path.isdir(os.path.dirname(os.path.abspath(dest))):
        env.refuse(f'the parent of {dest} does not exist')
    bad = check_stubs(folder, hermes=False)
    if bad:
        env.refuse(f'stubs that do not rebuild their original here already: {bad[:3]}')
    files = sum(len(fs) for _, _, fs in os.walk(folder))
    print(f'move {folder}\n  -> {dest}\n  {files} file(s), {len(skills_in(folder))} .skill file(s)')
    if not apply:
        print('dry run: nothing moved. Re-run with --apply.')
        return
    if os.path.isdir(dest):
        os.rmdir(dest)                                   # empty, checked above
    shutil.move(folder, dest)
    bad = check_stubs(dest)
    if bad:
        shutil.move(dest, folder)
        print(f'moved back: at the new place {len(bad)} stub(s) failed: {bad[:3]}')
        sys.exit(env.EXIT_GATE)
    n = relocate_records(folder, dest, 'moved')
    print(f'MOVED: {dest} (every stub rebuilds its exact original and Hermes reads it); {n} change-log record(s) moved')


def cmd_delete(folder, apply):
    trash = os.path.join(ct.BACKUP_DIR, 'deleted', f'{STAMP}__{os.path.basename(folder.rstrip(os.sep))}')
    files = sum(len(fs) for _, _, fs in os.walk(folder))
    print(f'delete {folder}\n  {files} file(s) -> {trash} (recoverable: move it back)')
    if under(ct.STATE, folder) or under(folder, ct.STATE):
        env.refuse("that is (or holds) the optimizer's own state folder")
    if not apply:
        print('dry run: nothing moved. Re-run with --apply.')
        return
    os.makedirs(os.path.dirname(trash), exist_ok=True)
    shutil.move(folder, trash)
    n = relocate_records(folder, trash, 'deleted')
    print(f'DELETED (moved to the backups): {trash}; {n} change-log record(s) marked deleted')


def cmd_merge(folder, dest, apply):
    if under(dest, folder) or under(folder, dest):
        env.refuse('one folder is inside the other')
    src = skills_in(folder)
    if not src:
        env.refuse(f'no .skill file in {folder}')
    clash = sorted(set(src) & set(skills_in(dest)))
    if clash:
        env.refuse(f'{len(clash)} name(s) exist in both folders: {clash[:5]} (rename them first)')
    cache = {}
    # the merged folder, built and gated in a temp folder first: originals of both, as they were before any bundle
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMP')) as t:
        for d in (dest, folder):
            for f in skills_in(d):
                open(os.path.join(t, f), 'wb').write(original_bytes(os.path.join(d, f), cache))
        bundle, stubs, skipped = cb.build(t)
        res = cb.gate(t, bundle, stubs, ct.hermes_ccs)
        refused = sorted(os.path.basename(p) for p, v in res.items() if not v[0])
    print(f'merge {folder} ({len(src)} .skill)\n  into {dest} ({len(skills_in(dest))} .skill)\n'
          f'  merged bundle: {len(stubs)} members, gates pass {len(stubs) - len(refused)}/{len(stubs)}'
          + (f', not bundleable: {[f for f, _ in skipped]}' if skipped else ''))
    if refused:
        print(f'  refused by the gates: {refused[:5]}')
        if apply:
            sys.exit(env.EXIT_GATE)
    if not apply:
        print('dry run: nothing changed. Re-run with --apply.')
        return
    if os.path.exists(os.path.join(folder, cb.BUNDLE_NAME)):
        n = cb.do_revert(folder)                          # stubs -> exact originals (logged), bundle -> backups
        print(f'  unbundled {n} file(s) in {folder}')
    for f in skills_in(folder):
        a, b = os.path.join(folder, f), os.path.join(dest, f)
        shutil.move(a, b)
        m = latest_records().get(a)
        if m:
            log_line({'path': a, 'from': m['to'], 'to': 'moved', 'moved_to': b, 'applied': STAMP})
            log_line(dict(m, path=b, moved_from=a, applied=STAMP))
    bundle, stubs, skipped = cb.build(dest)
    res = cb.gate(dest, bundle, stubs, ct.hermes_ccs)
    if not all(v[0] for v in res.values()):
        print('  the files are in the destination, but its bundle gate failed: left unbundled (nothing lost)')
        sys.exit(env.EXIT_GATE)
    unchanged = cb.do_apply(dest, bundle, stubs, res)
    print(f'MERGED: {dest} bundled again, {len(stubs)} members ({unchanged} stubs unchanged)')


def skill_name(f):
    return re.sub(r'[^A-Za-z0-9_-]+', '-', os.path.splitext(f)[0]).strip('-') or 'cube'


def cmd_skills(folder, skills_dir, apply):
    cache, plan = {}, []
    for f in skills_in(folder):
        p = os.path.join(folder, f)
        try:
            text = text_of(original_bytes(p, cache))
            text.encode('utf-8')                         # the harness reads skills as UTF-8: no lone surrogates
        except Exception as e:
            print(f'  skip {f}: {type(e).__name__}: {e}')
            continue
        n = skill_name(f)
        out = os.path.join(skills_dir, f'{n}.md')
        if os.path.exists(out) and f'author: {AUTHOR}' not in open(out, encoding='utf-8', errors='replace').read(400):
            print(f'  skip {f}: {n}.md exists and is not one this wrote')
            continue
        plan.append((f, n, out, text))
    total = sum(len(t) for *_, t in plan)
    print(f'{len(plan)} harness skill(s) from {folder} -> {skills_dir} ({total:,} characters)')
    for f, n, _, t in plan:
        print(f'  /{n}  <- {f} ({len(t):,} characters)')
    if not apply:
        print('dry run: nothing written. Re-run with --apply.')
        return
    os.makedirs(skills_dir, exist_ok=True)
    for f, n, out, text in plan:
        p = os.path.join(folder, f)
        body = (f'---\nname: {n}\ndescription: text of the cube {f} ({len(text):,} characters)\nalways_on: false\n'
                f'author: {AUTHOR}\nsource: {p}\nsource_text_sha256: {ct.sha(text.encode("utf-8"))}\n'
                f'---\n{text}\n')
        tmp = out + '.tmp'
        open(tmp, 'w', encoding='utf-8', newline='').write(body)
        os.replace(tmp, out)
        if text_of(original_bytes(p, cache)) != open(out, encoding='utf-8', newline='').read().split('---\n', 2)[2][:-1]:
            raise RuntimeError(f'{out}: written text differs from the cube')
    print(f'WROTE {len(plan)} harness skill(s); in chat type /name to insert one. Remove them all: unskills.')


def cmd_unskills(skills_dir, apply):
    mine = [f for f in sorted(os.listdir(skills_dir)) if f.endswith('.md')
            and f'author: {AUTHOR}' in open(os.path.join(skills_dir, f), encoding='utf-8', errors='replace').read(400)]
    print(f'{len(mine)} harness skill(s) written by the optimizer in {skills_dir}: {mine[:8]}')
    if not apply:
        print('dry run: nothing removed. Re-run with --apply.')
        return
    trash = os.path.join(ct.BACKUP_DIR, 'skills_removed', STAMP)
    os.makedirs(trash, exist_ok=True)
    for f in mine:
        shutil.move(os.path.join(skills_dir, f), os.path.join(trash, f))
    print(f'REMOVED {len(mine)} (moved to {trash})')


def main():
    ap = argparse.ArgumentParser(description='move / delete / merge folders of .skill cubes; cube text as harness skills')
    ap.add_argument('command', choices=['move', 'delete', 'merge', 'skills', 'unskills'])
    ap.add_argument('folder', nargs='?')
    ap.add_argument('--to')
    ap.add_argument('--into')
    ap.add_argument('--skills')
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    if a.command == 'unskills':
        if not a.skills or not os.path.isdir(a.skills):
            env.refuse('--skills DIR (an existing folder) is required')
        return cmd_unskills(os.path.abspath(a.skills), a.apply)
    if not a.folder or not os.path.isdir(a.folder):
        env.refuse(f'not a folder: {a.folder}')
    folder = os.path.abspath(a.folder)
    if a.command == 'move':
        if not a.to:
            env.refuse('--to DEST is required')
        return cmd_move(folder, os.path.abspath(a.to), a.apply)
    if a.command == 'delete':
        return cmd_delete(folder, a.apply)
    if a.command == 'merge':
        if not a.into or not os.path.isdir(a.into):
            env.refuse('--into DEST (an existing folder) is required')
        return cmd_merge(folder, os.path.abspath(a.into), a.apply)
    if not a.skills:
        env.refuse('--skills DIR is required')
    return cmd_skills(folder, os.path.abspath(a.skills), a.apply)


if __name__ == '__main__':
    env.run(main)
