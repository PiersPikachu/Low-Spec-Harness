"""bundle_probe.py -- READ-ONLY: per-file codec vs one shared stream across the collection (S5 candidate)."""
import os, json, zlib, lzma, base64
from storage_optimizer import recover, detect, canon_hash

HERE = os.path.dirname(os.path.abspath(__file__))
import optimizer_env as env
P = json.load(open(os.path.join(env.STATE, 'optimizer_plan.json')))['files']
C = [r for r in P if r['status'] == 'PLAN' and r['family'] == 'cube_context_store']

raws = []
for r in C:
    d = json.load(open(r['path'], encoding='utf-8'))
    _, raw, _ = recover(detect(d)[0], d)
    assert canon_hash(raw) == r['canonical_hash']
    raws.append(raw)

LZ = dict(format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
per_file = sum(min(len(zlib.compress(b, 9)), len(lzma.compress(b, **LZ))) for b in raws)
joined = b''.join(raws)
one_z, one_x = len(zlib.compress(joined, 9)), len(lzma.compress(joined, **LZ))
index = json.dumps([[r['canonical_hash'], len(b)] for r, b in zip(C, raws)], separators=(',', ':'))
lineage = sum(len(json.dumps(r['candidates']['text_compact_v3'], separators=(',', ':'))) for r in C)

print(f'files                          {len(raws)}')
print(f'canonical UTF-8 total          {len(joined):>9,} B')
print(f'per-file best codec (no b64)   {per_file:>9,} B')
print(f'per-file v3 compact (measured) {sum(r["candidates"]["text_compact_v3"]["bytes"] for r in C):>9,} B')
print(f'one shared zlib stream         {one_z:>9,} B')
print(f'one shared lzma stream         {one_x:>9,} B')
print(f'  + index (hash,len per file)  {len(index):>9,} B')
print(f'bundle total (lzma + index)    {one_x + len(index):>9,} B')
back = lzma.decompress(lzma.compress(joined, **LZ))
pos, ok = 0, True
for r, b in zip(C, raws):
    ok &= canon_hash(back[pos:pos + len(b)]) == r['canonical_hash']
    pos += len(b)
print(f'bundle round-trip, every member hash verified: {ok}')
