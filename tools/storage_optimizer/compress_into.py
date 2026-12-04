"""compress_into.py -- the Skill compressor tab: copy .skill files (or whole folders of them) into one harness folder,
compress each copy on its own, then (optionally) bundle that folder. Your original files are only read.

  compress_into.py --dest DIR [--list FILE] [--bundle] [--apply] [paths ...]

  paths / --list   .skill files and folders (folders are searched, sub-folders included; bundle stubs and
                   _bundle.cvb are skipped). --list: a text file with one path per line.
  --dest DIR       the harness folder the compressed copies go to (created if missing)
  --bundle         after compressing, bundle DIR (S5: one _bundle.cvb, a ~270 B stub per file)
  --apply          write; without it nothing is written and the sizes are measured in a temp folder

Each copy gets the smallest step every gate passes for: text_compact_v3 (S4) when the Hermes reader reads it, else
ccs_v1_min (S1), else it stays as copied (e.g. a cube from another writer, or a file no step shrinks). The gates are the
optimizer's own (the text decodes unchanged, the reader loads it, the original is rebuilt byte for byte); every write is
backed up and in the change log, so Revert in the Optimizer tab restores the copies.
Machine-readable lines: FILE<TAB>name<TAB>status<TAB>bytes before<TAB>bytes after<TAB>note."""
import sys, os, json, shutil, tempfile, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env
import cube_translate as ct
import cube_bundle as cb

sha = lambda b: hashlib.sha256(b).hexdigest()


def collect(paths, dest):
    out, seen = [], set()
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            fs = [os.path.join(dp, f) for dp, dns, fns in os.walk(p) for f in sorted(fns) if f.endswith('.skill')]
        elif p.endswith('.skill') and os.path.isfile(p):
            fs = [p]
        else:
            print(f'  not a .skill file or folder: {p}')
            continue
        for f in fs:
            if os.path.dirname(os.path.realpath(f)) == os.path.realpath(dest) or cb.is_stub(f):
                continue                                  # already in the destination / a bundle stub
            if os.path.realpath(f) not in seen:
                seen.add(os.path.realpath(f))
                out.append(f)
    return out


def best_step(path, tmp, steps):
    """-> (step, translate result) for the smallest step that passes every gate, or (None, last result)."""
    best, last = None, None
    for to in steps:
        r = ct.translate_file(path, to, tmp)
        if not r:
            return None, None
        last = r
        if r.get('status') == 'READY' and (best is None or r['bytes_after'] < best[1]['bytes_after']):
            best = (to, r)
    return best if best else (None, last)


def main():
    ap = argparse.ArgumentParser(description='copy + compress .skill files into one harness folder')
    ap.add_argument('paths', nargs='*')
    ap.add_argument('--list')
    ap.add_argument('--dest', required=True)
    ap.add_argument('--bundle', action='store_true')
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    paths = list(a.paths)
    if a.list:
        paths += [l.strip() for l in open(a.list, encoding='utf-8') if l.strip()]
    dest = os.path.abspath(a.dest)
    if any(os.path.realpath(dest) == os.path.realpath(x) for x in (ct.STATE,)):
        env.refuse("the destination is the optimizer's own state folder")
    files = collect(paths, dest)
    if not files:
        env.refuse('no .skill file to compress (drop .skill files or folders that hold some)')
    steps = ['text_compact_v3', 'ccs_v1_min'] if ct.HERMES_READS_S4 else ['ccs_v1_min']
    print(f'{"APPLY" if a.apply else "DRY RUN"}: {len(files)} .skill file(s) -> {dest}'
          f'{" then bundle" if a.bundle else ""}; steps tried: {", ".join(steps)}')
    if a.apply:
        os.makedirs(dest, exist_ok=True)
    tot_b = tot_a = 0
    done = []
    cache = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMP')) as tmp:
        names = set(os.listdir(dest)) if os.path.isdir(dest) else set()
        for f in files:
            name, src = os.path.basename(f), open(f, 'rb').read()
            target = os.path.join(dest, name)
            if name in names:
                try:                                       # the same file, maybe compressed or bundled already
                    same = os.path.isfile(target) and (open(target, 'rb').read() == src or cb.member_v1(target, cache) == src)
                except Exception:
                    same = False
                print(f'FILE\t{name}\t{"ALREADY" if same else "SKIP"}\t{len(src)}\t{len(src)}\t'
                      f'{"already in the folder" if same else "a different file of that name is in the folder"}')
                continue
            names.add(name)
            # the trial runs on a copy in the temp folder: the original is never handed to a writer
            trial = os.path.join(tmp, f'trial_{len(done)}_{name}')
            shutil.copy2(f, trial)
            step, r = best_step(trial, tmp, steps)
            note = ''
            if step is None:
                note = ('not a cube file: copied as it is' if r is None else
                        f'{r.get("status")}: {r.get("reason") or "no step passes every gate"}; copied as it is')[:110]
            if a.apply:
                shutil.copy2(f, target)
                if sha(open(target, 'rb').read()) != sha(src):
                    raise RuntimeError(f'copy of {name} differs from the original')
                if step:
                    r2 = ct.translate_file(target, step, tmp)       # again on the real copy: same gates, then write
                    if r2 and r2.get('status') == 'READY':
                        ct.apply(r2, dest)
                    else:
                        step, note = None, f'gate failed on the copy: kept as copied ({(r2 or {}).get("status")})'
            after = r['bytes_after'] if step else len(src)
            tot_b, tot_a = tot_b + len(src), tot_a + after
            done.append(name)
            print(f'FILE\t{name}\t{step or "COPIED"}\t{len(src)}\t{after}\t{note}')
    print(f'files: {len(done)} -> {dest}; {tot_b:,} -> {tot_a:,} bytes'
          + (f' ({tot_b / max(tot_a, 1):.1f}x smaller)' if tot_a else ''))
    if not a.bundle:
        if not a.apply:
            print('dry run: nothing written. Re-run with --apply.')
        return
    if not a.apply:
        print('dry run: the bundle is built after the files are written (Apply).')
        return
    bundle, stubs, skipped = cb.build(dest)
    if not stubs:
        print('bundle: no file in the folder can be bundled; the compressed files stay as they are')
        return
    bpath = os.path.join(dest, cb.BUNDLE_NAME)
    if os.path.exists(bpath) and open(bpath, 'rb').read() == bundle and all(open(p, 'rb').read() == st for p, st in stubs.items()):
        print(f'bundle up to date: {dest} ({len(stubs)} file(s), nothing new)')
        return
    res = cb.gate(dest, bundle, stubs, ct.hermes_ccs)
    bad = sorted(os.path.basename(p) for p, v in res.items() if not v[0])
    if bad:
        print(f'bundle refused (all or nothing): the gate failed for {bad[:5]}; the compressed files stay as they are')
        sys.exit(env.EXIT_GATE)
    before = sum(os.path.getsize(p) for p in stubs) + (os.path.getsize(bpath) if os.path.exists(bpath) else 0)
    cb.do_apply(dest, bundle, stubs, res)
    after = len(bundle) + sum(len(x) for x in stubs.values())
    print(f'BUNDLED: {dest}: {len(stubs)} file(s), {before:,} -> {after:,} bytes (bundle {len(bundle):,} + stubs)'
          + (f'; not bundleable: {[x for x, _ in skipped][:5]}' if skipped else ''))


if __name__ == '__main__':
    env.run(main)
