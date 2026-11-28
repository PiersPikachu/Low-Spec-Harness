"""vault_move.py -- Phase 6c: move a disk-bound vault to the faster drive, measured, never deleting anything.
  python vault_move.py --src <vault dir> [--dst-dir <folder>] [--cube <cube.exe>] [--tokens 2] [--prompt 4]
                       [--margin-gb 10] [--log <file>]
Steps (any failure stops; the source is only ever read):
  1. preflight   source is a vault, target name free, target drive keeps --margin-gb free after the copy
  2. bench src   cube bench <src>: tok/s + the greedy tokens
  3. copy        every file to <dst-dir>/../_vault_staging/<name> (same drive, not scanned by the app),
                 sha256 while reading the source, then re-read the copy from disk and compare
  4. check       cube check <staged copy> --decode (every stream checksum, every matrix decodes)
  5. bench copy  same command on the staged copy: the greedy tokens must be identical
  6. verdict     KEEP (identical and >= 5% faster): the staged copy is renamed into <dst-dir>, where the app
                 lists it; NOT_FASTER / ERROR: it stays in staging. The source is never changed or deleted.
Writes <log> (appended) and <log dir>/vault_move_result.json."""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CUBE = os.path.join(ROOT, 'target', 'release', 'cube.exe' if os.name == 'nt' else 'cube')
CHUNK = 8 << 20
LOG = None


def say(msg):
    line = f'[{datetime.datetime.now():%H:%M:%S}] {msg}'
    print(line, flush=True)
    if LOG:
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def files_of(d):
    out = []
    for dp, _, fns in os.walk(d):
        for f in fns:
            p = os.path.join(dp, f)
            out.append((os.path.relpath(p, d), os.path.getsize(p)))
    return sorted(out)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def bench(cube, v, tokens, prompt, resident='auto'):
    """resident 'auto' = the app's default (config resident_mb 0 -> automatic budget); a number pins exactly that,
    so the second run uses the budget the first one got (free RAM changes between runs)."""
    say(f'bench: {cube} bench "{v}" --prompt {prompt} --tokens {tokens} --resident-mb {resident}')
    t = time.time()
    r = subprocess.run([cube, 'bench', v, '--prompt', str(prompt), '--tokens', str(tokens), '--resident-mb', str(resident)],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    out = r.stdout + r.stderr
    for l in out.splitlines():
        if l.startswith(('BENCH', 'S ', 'D ')):
            say('  ' + l)
    s = re.search(r'^S .*\btok_s=([\d.]+)', out, re.M)
    toks = re.findall(r'^T (\d+)', out, re.M)
    if r.returncode != 0 or not s:
        raise RuntimeError(f'bench failed (exit {r.returncode}): {out.strip()[-400:]}')
    res = re.search(r'resident_MB=([\d.]+)', out)
    pin = re.search(r'pinned_MB=([\d.]+)', out)
    return {'tok_s': float(s.group(1)), 'tokens': toks, 'wall_s': round(time.time() - t, 1),
            'resident_mb': float(res.group(1)) if res else None, 'pinned_mb': float(pin.group(1)) if pin else None}


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst-dir', default=os.path.join(ROOT, 'data', 'vaults'))
    ap.add_argument('--cube', default=CUBE)
    ap.add_argument('--tokens', type=int, default=2)
    ap.add_argument('--prompt', type=int, default=4)
    ap.add_argument('--margin-gb', type=float, default=10.0)
    ap.add_argument('--log', default=os.path.join(ROOT, 'data', 'logs', 'vault_move_log.txt'))
    a = ap.parse_args()
    LOG = os.path.abspath(a.log)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    res_path = os.path.join(os.path.dirname(LOG), 'vault_move_result.json')
    src = os.path.abspath(a.src)
    name = os.path.basename(src.rstrip('\\/'))
    dst = os.path.join(os.path.abspath(a.dst_dir), name)
    part = os.path.join(os.path.dirname(os.path.abspath(a.dst_dir)), '_vault_staging', name)
    result = {'src': src, 'dst': dst, 'started': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}', 'verdict': 'ERROR'}

    def finish(verdict, **kw):
        result.update(verdict=verdict, finished=f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}', **kw)
        with open(res_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=1)
        say(f'= vault move: {verdict}' + (f" ({kw.get('why')})" if kw.get('why') else ''))
        return 0 if verdict in ('KEEP', 'NOT_FASTER') else 2 if verdict == 'REFUSED' else 1

    say(f'vault move {src} -> {dst}  (elevated: {is_admin()})')
    # 1. preflight
    if not (os.path.isdir(src) and (os.path.exists(os.path.join(src, 'vault.cv8')) or
                                    os.path.exists(os.path.join(src, 'vault.idx')))):
        return finish('REFUSED', why=f'not a vault folder: {src}')
    if not os.path.exists(a.cube):
        return finish('REFUSED', why=f'cube CLI not found: {a.cube}')
    if os.path.exists(dst):
        return finish('REFUSED', why=f'target already exists: {dst}')
    fl = files_of(src)
    size = sum(n for _, n in fl)
    os.makedirs(a.dst_dir, exist_ok=True)
    free = shutil.disk_usage(a.dst_dir).free
    if os.path.exists(part):
        free += sum(n for _, n in files_of(part))                 # a previous attempt's staged copy is replaced
    left = free - size
    say(f'preflight: {len(fl)} files, {size / 1e9:.2f} GB; target free {free / 1e9:.1f} GB -> {left / 1e9:.1f} GB after')
    if left < a.margin_gb * 1e9:
        return finish('REFUSED', why=f'would leave {left / 1e9:.1f} GB free on the target (< {a.margin_gb:.0f} GB)')
    result.update(files=len(fl), bytes=size)

    try:
        # 2. bench the source
        say('step 2/5: bench on the source drive (a 14B on USB takes minutes per token)')
        b0 = bench(a.cube, src, a.tokens, a.prompt)
        result['bench_src'] = b0
        # 3. copy with sha256 on both ends
        say(f'step 3/5: copy to {part}')
        if os.path.exists(part):
            shutil.rmtree(part)                                   # only ever our own earlier staged copy
        done, t0, sums = 0, time.time(), {}
        for rel, n in fl:
            s_path, d_path = os.path.join(src, rel), os.path.join(part, rel)
            os.makedirs(os.path.dirname(d_path), exist_ok=True)
            h = hashlib.sha256()
            with open(s_path, 'rb') as fi, open(d_path, 'wb') as fo:
                while True:
                    b = fi.read(CHUNK)
                    if not b:
                        break
                    h.update(b)
                    fo.write(b)
                    done += len(b)
                    if done // (1 << 30) != (done - len(b)) // (1 << 30):
                        el = time.time() - t0
                        say(f'  {done / 1e9:.1f} / {size / 1e9:.1f} GB  {done / 1e6 / max(el, 1e-9):.0f} MB/s')
                fo.flush()
                os.fsync(fo.fileno())
            sums[rel] = h.hexdigest()
        say(f'  copied {done / 1e9:.2f} GB in {time.time() - t0:.0f} s; re-reading the copy from disk')
        bad = [rel for rel, _ in fl if sha_file(os.path.join(part, rel)) != sums[rel]]
        if bad or files_of(part) != fl:
            return finish('ERROR', why=f'copy differs from the source: {bad[:3] or "file list/sizes"}; '
                                       f'source untouched, partial copy left at {part}')
        result['sha256'] = sums
        say(f'  every file sha256-identical ({len(fl)}); staged copy at {part}')
        # 4. decode check
        say('step 4/5: cube check --decode on the staged copy')
        r = subprocess.run([a.cube, 'check', part, '--decode'], capture_output=True, text=True, encoding='utf-8',
                           errors='replace')
        last = (r.stdout + r.stderr).strip().splitlines()[-1:] or ['']
        say('  ' + last[0])
        if r.returncode != 0 or 'bad=0' not in (r.stdout + r.stderr):
            return finish('ERROR', why=f'cube check --decode failed on the staged copy {part} (source untouched)')
        # 5. bench the copy
        say('step 5/5: bench on the target drive')
        b1 = bench(a.cube, part, a.tokens, a.prompt, round(b0['resident_mb']) if b0.get('resident_mb') else 'auto')
        result['bench_dst'] = b1
    except Exception as e:
        return finish('ERROR', why=f'{type(e).__name__}: {e}')

    same = b0['tokens'] == b1['tokens']
    speed = b1['tok_s'] / max(b0['tok_s'], 1e-9)
    result.update(identical_tokens=same, speedup=round(speed, 2))
    say(f"greedy tokens identical: {same}   {b0['tok_s']:.3f} -> {b1['tok_s']:.3f} tok/s  (x{speed:.2f})")
    if not same:
        return finish('ERROR', why=f'the copy produced different greedy tokens; it stays in {part}')
    if speed >= 1.05:
        os.rename(part, dst)                                      # same drive: atomic, now listed by the app
        return finish('KEEP', why=f'x{speed:.2f} faster; now at {dst}; the source stays where it was')
    return finish('NOT_FASTER', why=f'x{speed:.2f}; the copy stays in {part} (not listed); the source is unchanged')


def is_admin():
    if os.name != 'nt':
        return os.geteuid() == 0
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


if __name__ == '__main__':
    sys.exit(main())
