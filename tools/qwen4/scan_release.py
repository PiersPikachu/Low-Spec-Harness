"""scan_release.py DIR -- one line per tensor-name pattern (digits -> N) with dtype/shape of its first instance,
plus the config keys the Qwen4 packer reads. Reads safetensors headers only."""
import json, struct, re, glob, os, sys
d = sys.argv[1]
seen, count = {}, {}
for fn in sorted(glob.glob(os.path.join(d, 'model-*.safetensors'))):
    f = open(fn, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
    for k, v in h.items():
        if k == '__metadata__':
            continue
        p = re.sub(r'\.\d+\.', '.N.', k)
        count[p] = count.get(p, 0) + 1
        seen.setdefault(p, (k, v['dtype'], v['shape']))
for p in sorted(seen):
    print(count[p], *seen[p])
c = json.load(open(os.path.join(d, 'config.json'))); tc = c.get('text_config', c)
keys = ('layer_types', 'full_attention_interval', 'eos_token_id', 'tie_word_embeddings', 'num_experts', 'moe_intermediate_size',
        'head_dim', 'num_attention_heads', 'num_key_value_heads', 'partial_rotary_factor', 'rope_parameters', 'output_gate_type', 'seed', 'vocab_size')
for k in keys:
    print('cfg', k, tc.get(k))
print('top tie', c.get('tie_word_embeddings'), 'top eos', c.get('eos_token_id'))
