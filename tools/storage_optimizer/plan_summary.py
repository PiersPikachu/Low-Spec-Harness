"""plan_summary.py -- per-rung totals from optimizer_plan.json (read-only)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import optimizer_env as env
P = json.load(open(os.path.join(env.STATE, 'optimizer_plan.json')))['files']
C = [r for r in P if r['status'] == 'PLAN' and r['family'] == 'cube_context_store']
print(f'planned cube_context_store files: {len(C)}')
print(f'  {"rung":<16} {"bytes":>10} {"files":>6} {"ok":>4} {"avg decode ms":>14}')
print(f'  {"on disk (S0)":<16} {sum(r["disk"] for r in C):>10,}')
for g in ('ccs_v1_min', 'ccs_v2_lean', 'text_compact_v3'):
    rs = [r for r in C if g in r['candidates']]
    ok = sum(1 for r in rs if r['candidates'][g]['ok'])
    ms = sum(r['candidates'][g]['decode_ms'] for r in rs) / max(1, len(rs))
    print(f'  {g:<16} {sum(r["candidates"][g]["bytes"] for r in rs):>10,} {len(rs):>6} {ok:>4} {ms:>14.2f}')
print(f'  {"canonical UTF-8":<16} {sum(r["canonical_bytes"] for r in C):>10,}')
h = [r for r in C if r['candidates'].get('ccs_v1_min', {}).get('note') == 'Hermes decompress() lossless']
print(f'Hermes decompress() lossless after ccs_v1_min: {len(h)} of '
      f'{sum(1 for r in C if "ccs_v1_min" in r["candidates"])}')
print('compact codecs used:', sorted({r['candidates']['text_compact_v3']['note'].split(' blocks')[0] for r in C}))
dep = {}
for r in C:
    dep[r['next_step']] = dep.get(r['next_step'], 0) + 1
print('next_step distribution:', dep)
