"""make_mlxlm.py -- turn the tiny MLX fixture (mlx-vlm layout, tools/qwen4/fixture_mlx) into the layout mlx-lm saves
for its own Qwen4 port: what the real unsloth Qwen4-35B-A3B-MLX-4bit release holds. Same quantized bytes, rearranged
the way mlx-lm's sanitize does (mlx_lm/models/qwen4_exp/checkpoint.py, mlx-lm ba37bdb):

  - prefixes `language_model.model.` -> `model.`, `language_model.lm_head` -> `lm_head`; vision tower and MTP dropped
  - the int64 n-gram hash constants dropped (mlx-lm rebuilds them from the config)
  - RMSNorm weights of the `1 + w` kind folded to `1 + w` in bf16 (the `_FOLD_ONE` list; not `linear_attn.norm`)
  - each `block_inject_weight` merged into its `input_mix_weight_down` as the last hc_count rows (weight/scales/biases)
  - the n-gram table's equal row shards split into one table per head, `ngram_embedding.{h}` (sizes = the head vocab
    sizes; the padding rows are dropped)

  python make_mlxlm.py FIXTURE_MLX OUT_DIR MLX_REF_DIR OUT_REF_DIR

MLX_REF_DIR is make_mlx.py's reference (dequantized F64 weights, tiny layout). OUT_REF_DIR is the same with every
folded norm set to bf16(1 + w) - 1, so ref_gen.py's `1 + w` scale equals the folded value exactly."""
import sys, os, json, glob, shutil
import torch
from safetensors.torch import load_file, save_file

src, out, ref_in, ref_out = sys.argv[1:5]
FOLD = ('q_layernorm.weight', 'k_layernorm.weight', 'q_norm.weight', 'k_norm.weight', 'hc_norm.weight',
        'norm_key.weight', 'norm_query.weight', 'norm_conv.weight')
CONST = ('ple_embedding.layer_multipliers', 'ple_embedding.ngram_heads_vocab_sizes', 'ple_embedding.ngram_heads_offsets')

sd = {}
for f in sorted(glob.glob(os.path.join(src, 'model-*.safetensors'))):
    sd.update(load_file(f))
cfg = json.load(open(os.path.join(src, 'config.json')))
tc = cfg.get('text_config', cfg)
hc = tc['hc_count']


def rename(k):
    if k.startswith('language_model.model.'):
        return 'model.' + k[len('language_model.model.'):]
    if k.startswith('language_model.'):
        return k[len('language_model.'):]
    return k


consts, w = {}, {}
for k, v in sd.items():
    if k.startswith('vision_tower.') or k.startswith('language_model.mtp.'):
        continue
    k = rename(k)
    if k.endswith(CONST):
        consts[k] = v
        continue
    if k.endswith(FOLD):
        assert v.dtype == torch.bfloat16, (k, v.dtype)
        v = v + 1.0                                          # bf16 + python float -> bf16 (round to nearest even), as mlx
        assert v.dtype == torch.bfloat16
    w[k] = v

# block inject -> last hc rows of the mix down
merged = 0
for k in [k for k in w if k.endswith('block_inject_weight.weight')]:
    p = k[:-len('block_inject_weight.weight')]
    for part in ('weight', 'scales', 'biases'):
        a, b = f'{p}input_mix_weight_down.{part}', f'{p}block_inject_weight.{part}'
        if a in w and b in w:
            assert w[b].shape[0] == hc, (b, w[b].shape)
            w[a] = torch.cat([w[a], w.pop(b)], 0)
    merged += 1
assert not any(k.endswith('block_inject_weight.weight') for k in w)

# n-gram row shards -> one table per head
heads = 0
for k in [k for k in w if k.endswith('ngram_embedding.shards.0.weight')]:
    p = k[:-len('shards.0.weight')]
    base = p[:-len('ngram_embedding.')]
    sizes = consts[base + 'ngram_heads_vocab_sizes'].tolist()
    offs = consts[base + 'ngram_heads_offsets'].tolist()
    n = sum(q.startswith(p + 'shards.') and q.endswith('.weight') for q in w)
    for part in ('weight', 'scales', 'biases'):
        if f'{p}shards.0.{part}' not in w:
            continue
        full = torch.cat([w.pop(f'{p}shards.{i}.{part}') for i in range(n)], 0)
        for h, (o, s) in enumerate(zip(offs, sizes)):
            w[f'{p}{h}.{part}'] = full[o:o + s].contiguous()
    heads += len(sizes)

# config: quantization overrides under the new names; per-head tables take the shards' parameters
def qkey(k):
    k = rename(k)
    if '.ngram_embedding.shards.' in k:
        return None
    return None if k.endswith('block_inject_weight') else k


for key in ('quantization', 'quantization_config'):
    q = cfg.get(key)
    if not isinstance(q, dict):
        continue
    nq, shard_par = {}, None
    for k, v in q.items():
        if isinstance(v, dict):
            if '.ngram_embedding.shards.' in k:
                shard_par = v
            nk = qkey(k)
            if nk:
                nq[nk] = v
        else:
            nq[k] = v
    if shard_par:
        for k in w:
            if k.endswith('.weight') and '.ngram_embedding.' in k:
                nq[k[:-len('.weight')]] = shard_par
    cfg[key] = nq

os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
for f in ('generation_config.json',):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), out)
keys = sorted(w)
half = len(keys) // 2
idx = {'metadata': {}, 'weight_map': {}}
for i, ks in enumerate([keys[:half], keys[half:]]):
    fn = f'model-{i + 1:05d}-of-00002.safetensors'
    save_file({k: w[k].contiguous() for k in ks}, os.path.join(out, fn), metadata={'format': 'mlx'})
    for k in ks:
        idx['weight_map'][k] = fn
json.dump(idx, open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=1)

# reference: folded norms as bf16(1 + w) - 1 (exact in float64)
r = load_file(os.path.join(ref_in, 'model.safetensors'))
nf = 0
for k in list(r):
    if k.endswith(FOLD):
        r[k] = (r[k].to(torch.bfloat16) + 1.0).to(torch.float64) - 1.0
        nf += 1
os.makedirs(ref_out, exist_ok=True)
save_file({k: v.contiguous() for k, v in r.items()}, os.path.join(ref_out, 'model.safetensors'))
shutil.copy(os.path.join(ref_in, 'config.json'), ref_out)
print(f'{out}: {len(w)} tensors, {merged} block injects merged, {heads} per-head n-gram tables, {len(consts)} constants dropped; '
      f'{ref_out}: {nf} folded norms')
