"""norm_stats.py DIR -- mean/min/max of every norm vector pattern in a safetensors release (bf16/f32), to tell
`w` (scale 1 + w, values near 0) from folded `1 + w` (values near 1). Reads only the norm tensors."""
import json, struct, glob, os, sys, re
d = sys.argv[1]
done = set()
for fn in sorted(glob.glob(os.path.join(d, 'model*.safetensors'))):
    f = open(fn, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
    for k, v in sorted(h.items()):
        if k == '__metadata__' or not re.search(r'(norm[^.]*|layernorm)\.weight$', k):
            continue
        p = re.sub(r'\.\d+\.', '.N.', k)
        if p in done:
            continue
        done.add(p)
        a, b = v['data_offsets']; f.seek(base + a); raw = f.read(b - a)
        if v['dtype'] == 'BF16':
            xs = [struct.unpack('<f', b'\0\0' + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
        elif v['dtype'] == 'F32':
            xs = list(struct.unpack('<%df' % (len(raw) // 4), raw))
        else:
            continue
        print(f'{p:70s} mean {sum(xs)/len(xs):+.4f}  min {min(xs):+.4f}  max {max(xs):+.4f}')
