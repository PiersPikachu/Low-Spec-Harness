"""phase1_probe.py -- READ-ONLY: zero-padding layout + alternate hash formats for anomalies."""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase1_inventory import ccs_decode, h_cells, unpack

R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'phase1_report.json')))
C = [r for r in R if r['family'] == 'cube_context_store' and not r['duplicate']]

if 0: print('-- zero layout (depth-0 value streams) --')
for r in C:
    if not r.get('zero_values'):
        continue
    d = json.load(open(r['path']))
    base = ccs_decode(d)[0][0]
    last_nz = max((i for i, v in enumerate(base) if v), default=-1)
    interior = sum(1 for v in base[:last_nz + 1] if v == 0)
    print(f'  {os.path.basename(r["path"]):<32} n={len(base):>5} last_nonzero={last_nz:>5} '
          f'trailing_zeros={len(base) - last_nz - 1:>5} interior_zeros={interior}')

ALT = {
    'json_cells': lambda v: h_cells(v),
    'csv': lambda v: 'sha256:' + hashlib.sha256(','.join(map(str, v)).encode()).hexdigest(),
    'text_utf8': lambda v: 'sha256:' + hashlib.sha256(''.join(chr(c) for c in v).encode('utf-8', 'surrogatepass')).hexdigest(),
    'text_nz': lambda v: 'sha256:' + hashlib.sha256(''.join(chr(c) for c in v if c).encode('utf-8', 'surrogatepass')).hexdigest(),
    'json_spaced': lambda v: 'sha256:' + hashlib.sha256(json.dumps(v).encode()).hexdigest(),
}
print('-- hash-format probe on failing files --')
for r in C:
    if not (r['snapshot_hash_fail'] or not r['current_hash_ok']):
        continue
    d = json.load(open(r['path']))
    per = ccs_decode(d)[0]
    print(f'  {os.path.basename(r["path"])}  bases={[len(str(b)) for b in d["compression_bases"]]} digits')
    targets = [(s['label'], s['depth'], s['hash'], s['char_count']) for s in d['snapshots']]
    targets.append(('current', d['compression_depth'], d['current'].get('hash'), len(d['current']['flat_data'])))
    for label, k, hsh, cc in targets:
        hits = []
        for n, f in ALT.items():
            try:
                if hsh and f(per[k]).split(':')[-1] == str(hsh).split(':')[-1]:
                    hits.append(n)
            except (ValueError, OverflowError):
                pass
        print(f'    {label:<30} depth={k} stored_n={cc} decoded_n={len(per[k])} '
              f'hash={str(hsh)[:18]} matches={hits or "NONE"}')
