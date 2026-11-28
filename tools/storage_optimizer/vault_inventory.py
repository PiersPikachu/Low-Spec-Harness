"""vault_inventory.py -- Phase 6a (read-only): every weight vault the harness can run, and the machine.
Finds vault.cv8 / *.cv8 under the scan folders, asks `cube info` for each (headers only), reads
tuned.json, measures size per drive, and records RAM, VRAM, free disk and drive speed.
  python vault_inventory.py [--cube PATH] [folder ...]
Writes vault_inventory.json to the optimizer state folder and prints a table."""
import argparse, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                 # the harness repo
DEFAULT_CUBE = os.path.join(ROOT, 'target', 'release', 'cube.exe' if os.name == 'nt' else 'cube')
NOFLAGS = 0x08000000 if os.name == 'nt' else 0                         # CREATE_NO_WINDOW
SKIP = {'.git', 'node_modules', 'venv', '.venv', '__pycache__', 'target', 'site-packages'}


def run(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout, creationflags=NOFLAGS)
    return r.returncode, r.stdout


def find_vaults(roots, depth=4):
    seen = set()
    for root in roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        base = root.rstrip(os.sep).count(os.sep)
        for dp, dns, fns in os.walk(root):
            if dp.count(os.sep) - base >= depth:
                dns[:] = []
            dns[:] = [d for d in dns if d not in SKIP]
            for f in fns:
                if f.endswith('.cv8') or f == 'vault.idx':          # v8 (folder or single file) / v3-v7 folder
                    v = dp if f in ('vault.cv8', 'vault.idx') else os.path.join(dp, f)
                    if v not in seen:
                        seen.add(v)
                        yield v


def vault_files(v):
    if os.path.isfile(v):
        return [v]
    return [os.path.join(v, f) for f in os.listdir(v) if os.path.isfile(os.path.join(v, f))]


def info(cube, v):
    code, out = run([cube, 'info', v])
    i = out.find('{')
    if code != 0 or i < 0:
        return None, out.strip()[:200]
    try:
        d, _ = json.JSONDecoder().raw_decode(out[i:])
    except ValueError as e:
        return None, f'unparsable info: {e}'
    return d, out[:i].strip()


def summarize(d):
    t = d.get('tensors') or []
    keep = {k: d.get(k) for k in ('format', 'arch', 'codec', 'hidden', 'inter', 'layers', 'heads', 'kv_heads',
                                  'head_dim', 'vocab', 'lossy', 'experts', 'top_k', 'n_experts', 'experts_per_tok')
            if k in d}
    keep['source_repo'] = (d.get('source') or {}).get('repo')
    keep['tensors'] = len(t)
    keep['params'] = sum(int(x.get('numel') or 0) for x in t) or None
    moe_keys = [k for k in d if 'expert' in k.lower()]
    keep['moe_keys'] = moe_keys
    return keep


def machine():
    m = {'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    for drive in ('C:\\', 'D:\\') if os.name == 'nt' else ('/',):
        try:
            u = shutil.disk_usage(drive)
            m.setdefault('disk_free', {})[drive[:2]] = u.free
        except OSError:
            pass
    try:
        hw = json.load(open(os.path.join(ROOT, 'data', 'hw_profile.json'), encoding='utf-8'))
        m['disk_MBps'] = hw.get('disk_MBps')
    except Exception:
        m['disk_MBps'] = None
    try:
        m['drives'] = json.load(open(os.path.join(ROOT, 'data', 'drive_info.json'), encoding='utf-8'))
    except Exception:
        pass
    try:
        code, out = run(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'], 30)
        if code == 0 and out.strip():
            n, tot, free = [x.strip() for x in out.strip().splitlines()[0].split(',')]
            m['gpu'] = {'name': n, 'vram_total_mb': int(tot), 'vram_free_mb': int(free)}
    except Exception:
        m['gpu'] = None
    if os.name == 'nt':
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong),
                        ('avail', ctypes.c_ulonglong), ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong),
                        ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('ae', ctypes.c_ulonglong)]
        s = MS()
        s.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        m['ram_total'], m['ram_free'] = s.total, s.avail
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folders', nargs='*')
    ap.add_argument('--cube', default=DEFAULT_CUBE)
    a = ap.parse_args()
    cfg_dirs = []
    try:
        cfg = json.load(open(os.path.join(ROOT, 'data', 'harness_config.json'), encoding='utf-8'))
        cfg_dirs = [d['path'].replace('\\\\?\\', '') for d in cfg.get('model_dirs', [])]
        current = cfg.get('vault')
    except Exception:
        current = None
    roots = cfg_dirs + [os.path.join(ROOT, 'data')] + a.folders     # config model folders + harness data, plus extras
    if not os.path.exists(a.cube):
        env.refuse(f'cube CLI not found: {a.cube} (build the harness first)')

    vaults = []
    for v in find_vaults(roots):
        files = vault_files(v)
        names = {os.path.basename(f) for f in files}
        rec = {'path': v, 'name': os.path.basename(v.rstrip(os.sep)), 'drive': os.path.splitdrive(v)[0].upper() or '/',
               'container': 'v8-single' if os.path.isfile(v) else
               ('v8-folder' if 'vault.bin' in names else 'v8-single') if 'vault.cv8' in names else
               ('v3-v7' if 'vault.bin' in names else 'v3-v7 (no vault.bin)'),
               'single_file': os.path.isfile(v) or ('vault.cv8' in names and 'vault.bin' not in names),
               'bytes': sum(os.path.getsize(f) for f in files), 'files': len(files)}
        d, note = info(a.cube, v)
        rec['info'] = summarize(d) if d else None
        rec['info_note'] = note
        tj = os.path.join(v, 'tuned.json') if os.path.isdir(v) else None
        if tj and os.path.exists(tj):
            try:
                rec['tuned'] = json.load(open(tj, encoding='utf-8'))
            except Exception as e:
                rec['tuned'] = {'error': str(e)}
        vaults.append(rec)
    out = {'version': 1, 'machine': machine(), 'current_vault': current, 'roots': roots, 'vaults': vaults}
    p = env.state_path('vault_inventory.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)

    m = out['machine']
    print(f"RAM free {m.get('ram_free', 0) / 1e9:.1f} / {m.get('ram_total', 0) / 1e9:.1f} GB   "
          f"GPU {m.get('gpu')}   disk free { {k: round(x / 1e9, 1) for k, x in m.get('disk_free', {}).items()} } GB   "
          f"speed MB/s {m.get('disk_MBps')}")
    print(f"current vault in config: {current}")
    print(f"{'vault':<34} {'drive':<5} {'GB':>7} {'arch':<6} {'codec':<6} {'layers':>6} {'container':<10} tuned")
    for r in sorted(vaults, key=lambda r: -r['bytes']):
        i = r['info'] or {}
        t = r.get('tuned') or {}
        tk = next((t[k] for k in ('tok_s', 'tok_per_s', 'best_tok_s') if k in t), None)
        print(f"{r['name'][:34]:<34} {r['drive']:<5} {r['bytes'] / 1e9:>7.2f} {str(i.get('arch')):<6} "
              f"{str(i.get('codec')):<6} {str(i.get('layers')):>6} {r['container']:<10} "
              f"{tk if tk is not None else ('yes' if t else '-')}" + ('' if r['info'] else f"   [{r['info_note']}]"))
    print(f'\ninventory -> {p}')


if __name__ == '__main__':
    env.run(main)
