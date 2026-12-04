"""optimizer_status.py [--json] -- cheap, read-only summary for the cube-harness Optimizer tab.
Reads files only (last plan, manifest, bundle sizes, last test log) and probes the Hermes reader's
capabilities. Never runs trials or touches a cube. JSON schema version 1:
{version, ok, generated, paths{...}, checks{...}, plan{...}|null, manifest{...}, tests{...}|null, errors[]}"""
import sys, os, json, time, importlib.util, importlib.machinery

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optimizer_env as env


def _mtime(p):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(p))) if os.path.exists(p) else None


def hermes_caps(errors):
    f = os.path.join(env.HERMES_CCS_DIR, 'cube_context_store.py')
    if not os.path.exists(f):
        return {'found': False}
    try:
        spec = importlib.util.spec_from_loader('ccs_probe', importlib.machinery.SourceFileLoader('ccs_probe', f))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        C = m.CubeContextStore
        return {'found': True, 'reads_s4': hasattr(C, '_from_compact'), 'reads_s5': hasattr(C, '_from_bundle_ref'),
                'restore_snapshot': hasattr(C, 'restore_snapshot'), 'integrity_error': hasattr(m, 'CubeIntegrityError')}
    except Exception as e:
        errors.append(f'hermes import: {type(e).__name__}: {e}')
        return {'found': True, 'import_error': True}


def plan_summary(errors):
    p = os.path.join(env.STATE, 'optimizer_plan.json')
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        errors.append(f'plan: {e}')
        return None
    files = d.get('files', [])
    counts, steps = {}, {}
    for r in files:
        counts[r['status']] = counts.get(r['status'], 0) + 1
        steps[r['step']] = steps.get(r['step'], 0) + 1
    col = d.get('collection', {})
    bundles = sum(c.get('bundle_bytes', 0) for c in col.values())
    return {
        'generated': _mtime(p), 'policy': d.get('policy'), 'min_gain': d.get('min_gain'),
        'files': len(files), 'status_counts': counts, 'step_counts': steps,
        'disk_bytes': sum(r['disk'] for r in files) + bundles,
        # lossless steps only (every file kept); older plans without 'totals' fall back to the old sum
        'planned_bytes': (d.get('totals') or {}).get('lossless') or
                         sum(r.get('best_bytes') or 0 for r in files
                             if r['status'] in ('PLAN', 'AT_FLOOR', 'BUNDLED')) + bundles +
                         sum(r['disk'] for r in files if r['status'] == 'QUARANTINE'),
        'planned_with_deletes_bytes': (d.get('totals') or {}).get('with_deletes'),
        'collection': [dict(folder=k, **{x: c.get(x) for x in ('state', 'members', 'now_bytes', 's5_bytes', 'action')})
                       for k, c in col.items()],
        'quarantine': [{'file': os.path.basename(r['path']), 'path': r['path'], 'reason': r.get('reason', '')}
                       for r in files if r['status'] == 'QUARANTINE'],
        'next_steps': sorted({f"{r['step']} -> {r['next_step']}" for r in files if r.get('next_step')}),
    }


def manifest_summary(errors):
    p = os.path.join(env.STATE, 'translate_manifest.jsonl')
    out = {'path': p, 'entries': 0, 'paths': 0, 'latest_step': {}, 'last_applied': None, 'bundles': []}
    if not os.path.exists(p):
        return out
    latest = {}
    try:
        for line in open(p, encoding='utf-8'):
            if line.strip():
                m = json.loads(line)
                out['entries'] += 1
                latest[m['path']] = m
    except Exception as e:
        errors.append(f'manifest: {e}')
    # a path whose folder was moved or deleted (bundle_folders.py) is history: its new path carries the record
    latest = {k: m for k, m in latest.items() if m.get('to') not in ('moved', 'deleted')}
    out['paths'] = len(latest)
    for m in latest.values():
        out['latest_step'][m['to']] = out['latest_step'].get(m['to'], 0) + 1
        out['last_applied'] = max(out['last_applied'] or '', m.get('applied', ''))
    for b in sorted({m['bundle'] for m in latest.values() if m.get('bundle')}):
        out['bundles'].append({'path': b, 'exists': os.path.exists(b),
                               'bytes': os.path.getsize(b) if os.path.exists(b) else 0, 'modified': _mtime(b)})
    return out


def tests_summary():
    # run_tests.bat logs next to itself; the state folder may hold an older log -> newest wins
    logs = [p for p in {os.path.join(d, 'run_tests_log.txt') for d in (env.STATE, HERE)} if os.path.exists(p)]
    if not logs:
        return None
    p = max(logs, key=os.path.getmtime)
    # 'GATE_FAIL' in a translate status count is a gate refusing a file (e.g. another writer's file with a Hermes
    # reader that has no layout support): the safe outcome, and the round-trip lines check those files are untouched
    bad = lambda l: 'FAIL' in l.replace('GATE_FAIL', '') or 'Traceback' in l
    lines = [l.strip() for l in open(p, encoding='utf-8', errors='replace')
             if l.startswith(('RESULT', 'ROUND TRIP', 'HERMES ')) or bad(l)]
    return {'log': p, 'ran': _mtime(p), 'lines': lines, 'pass': bool(lines) and not any(bad(l) for l in lines)}


def status():
    errors = []
    caps = hermes_caps(errors)
    return {
        'version': 1, 'ok': not errors, 'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
        'paths': {'python': sys.executable, 'python_version': sys.version.split()[0], 'scripts': HERE,
                  'state': env.STATE, 'roots': env.ROOTS, 'cte_dir': env.CTE_DIR,
                  'hermes_skills': env.HERMES_SKILLS, 'cubes': env.CUBES_DIR},
        'checks': {'cte_found': os.path.exists(os.path.join(env.CTE_DIR, 'cube_text_encoder.py')),
                   'hermes': caps, 'roots_found': [os.path.isdir(r) for r in env.ROOTS]},
        'plan': plan_summary(errors), 'manifest': manifest_summary(errors), 'tests': tests_summary(),
        'errors': errors,
    }


def main():
    s = status()
    if '--json' in sys.argv:
        print(json.dumps(s))
        return
    h = s['checks']['hermes']
    print(f"python {s['paths']['python_version']}  scripts {s['paths']['scripts']}  state {s['paths']['state']}")
    print(f"cube_text_encoder found: {s['checks']['cte_found']}   Hermes reader: {h}")
    p = s['plan']
    if p:
        print(f"plan {p['generated']}: {p['files']} files, {p['disk_bytes']:,} -> {p['planned_bytes']:,} B, "
              f"{p['status_counts']}")
        for c in p['collection']:
            print(f"  {c['state']:<10} {c['members']:>3} members {c['now_bytes']:>10,} -> {c['s5_bytes']:>9,} B  "
                  f"{c['action']}  {c['folder']}")
        for q in p['quarantine']:
            print(f"  QUARANTINE {q['file']}: {q['reason'][:80]}")
    else:
        print('no plan yet (run Plan)')
    m = s['manifest']
    print(f"manifest: {m['paths']} paths, latest steps {m['latest_step']}, last applied {m['last_applied']}")
    t = s['tests']
    print(f"tests: {'PASS' if t and t['pass'] else 'FAIL' if t else 'never run'}" + (f" ({t['ran']})" if t else ''))
    for e in s['errors']:
        print(f'  error: {e}')


if __name__ == '__main__':
    env.run(main)
