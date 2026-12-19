"""make_mlx.py -- an MLX affine-quantized release of the tiny Qwen4 model, in the layout of the unsloth / lmstudio
Qwen4-35B-A3B-MLX-4bit releases, plus the same weights dequantized (F32) in the tiny layout for ref_numpy.

  python make_mlx.py RELEASE_FIXTURE_DIR MLX_OUT_DIR REF_OUT_DIR

MLX layout: `language_model.model.*`, head at `language_model.lm_head`, experts stacked as `mlp.switch_mlp.{gate,up,down}_proj`,
the n-gram table as `ngram_embedding.shards.N`, conv1d weights channels-last [C, K, 1], `vision_tower.*`, `language_model.mtp.*`.
A quantized matrix X is `X.weight` (U32, codes packed 32/bits per word, LSB first), `X.scales`, `X.biases` (BF16);
value = scale * q + bias. Mixed precision like unsloth: 4-bit groups of 32 by default, 8-bit embedding and DeltaNet
in_proj_qkv, the n-gram table in groups of 16; the router stays BF16; matrices whose width is not a multiple of their
group size stay BF16 (as mlx-lm does)."""
import sys, os, json, glob, shutil
import torch
from safetensors.torch import load_file, save_file

src, out, ref = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
os.makedirs(ref, exist_ok=True)
sd = {}
for f in sorted(glob.glob(os.path.join(src, 'model-*.safetensors'))):
    sd.update(load_file(f))
cfg = json.load(open(os.path.join(src, 'config.json')))
DEF_GS, DEF_BITS = 32, 4


def qparams(mlx_base):
    if mlx_base.endswith('embed_tokens'):
        return 64, 8
    if mlx_base.endswith('linear_attn.in_proj_qkv'):
        return 32, 8
    if '.ngram_embedding.shards.' in mlx_base:
        return 16, 4
    if mlx_base.endswith('switch_mlp.down_proj'):
        return 32, 5                                   # unsloth: 5-bit expert down_proj
    if mlx_base.endswith('self_attn.o_proj'):
        return 32, 6
    if mlx_base.endswith('linear_attn.in_proj_z'):
        return 32, 3
    return DEF_GS, DEF_BITS


def quantize(w, gs, bits):
    """mlx.core.quantize(mode='affine'): per group scale = (max - min) / (2^bits - 1), bias = min (bf16)."""
    w = w.float()
    lead, cols = w.shape[:-1], w.shape[-1]
    g = w.reshape(-1, cols // gs, gs)
    lo, hi = g.min(-1).values, g.max(-1).values
    nb = 2 ** bits - 1
    scale = ((hi - lo) / nb).clamp_min(1e-8).to(torch.bfloat16)
    bias = lo.to(torch.bfloat16)
    q = torch.round((g - bias.float()[..., None]) / scale.float()[..., None]).clamp(0, nb).to(torch.int64)
    rows = q.reshape(-1, cols)
    bitsarr = ((rows[..., None] >> torch.arange(bits)) & 1).reshape(rows.shape[0], cols * bits).to(torch.uint8)
    packed = torch.from_numpy(__import__('numpy').packbits(bitsarr.numpy(), axis=1, bitorder='little'))
    words = packed.contiguous().view(torch.uint32)               # cols * bits / 32 words per row
    deq = (scale.float()[..., None].double() * q.double() + bias.float()[..., None].double()).reshape(*lead, cols)
    return words.reshape(*lead, cols * bits // 32), scale.reshape(*lead, cols // gs), bias.reshape(*lead, cols // gs), deq


mlx, deqd, overrides = {}, {}, {}
nq = 0


def put(mlx_name, ref_name, t, quant=True):
    """store tensor t under mlx_name (quantized when it is a matrix that fits), and its exact value under ref_name"""
    global nq
    base = mlx_name[:-len('.weight')] if mlx_name.endswith('.weight') else None
    gs, bits = qparams(base) if base else (0, 0)
    if os.environ.get('NOQ') != '1' and quant and base and t.dim() >= 2 and t.is_floating_point() and t.shape[-1] % gs == 0 and not base.endswith('mlp.gate'):
        w, s, b, deq = quantize(t, gs, bits)
        mlx[mlx_name], mlx[base + '.scales'], mlx[base + '.biases'] = w, s, b
        if (gs, bits) != (DEF_GS, DEF_BITS):
            overrides[base] = {'group_size': gs, 'bits': bits}
        nq += 1
        return deq
    mlx[mlx_name] = t
    return t.double() if t.is_floating_point() else t


tables = {}
for k, t in sd.items():
    if k.startswith('model.visual.'):
        mlx['vision_tower.' + k[len('model.visual.'):]] = t
        continue
    if k.startswith('mtp.'):
        mlx['language_model.' + k] = t
        continue
    if k == 'lm_head.weight':
        deqd['lm_head.weight'] = put('language_model.lm_head.weight', None, t)
        continue
    assert k.startswith('model.language_model.'), k
    rest = k[len('model.language_model.'):]
    mk, rk = 'language_model.model.' + rest, 'model.' + rest
    if rest.endswith('mlp.experts.gate_up_proj'):
        I = t.shape[1] // 2
        pre = mk[:-len('experts.gate_up_proj')] + 'switch_mlp.'
        g = put(pre + 'gate_proj.weight', None, t[:, :I].contiguous())
        u = put(pre + 'up_proj.weight', None, t[:, I:].contiguous())
        deqd[rk] = torch.cat([g, u], 1)
    elif rest.endswith('mlp.experts.down_proj'):
        pre = mk[:-len('experts.down_proj')] + 'switch_mlp.'
        deqd[rk] = put(pre + 'down_proj.weight', None, t)
    elif '.ngram_embedding.shard_' in rest:
        n = int(rest.split('.shard_')[1].split('.')[0])
        base = rk.split('.shard_')[0]
        tables.setdefault(base, {})[n] = put(mk.replace('.shard_%d.' % n, '.shards.%d.' % n), None, t)
    elif rest.endswith('conv1d.weight'):
        mlx[mk] = t.permute(0, 2, 1).contiguous()          # [C, 1, K] -> [C, K, 1]
        deqd[rk] = t.double()
    else:
        deqd[rk] = put(mk, rk, t)
for base, parts in tables.items():
    deqd[base + '.weight'] = torch.cat([parts[i] for i in sorted(parts)])

qc = {'group_size': DEF_GS, 'bits': DEF_BITS, 'mode': 'affine', **overrides}
cfg['quantization'] = qc
cfg['quantization_config'] = qc
json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
for f in ('generation_config.json',):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), out)
# two shards, like a release
keys = sorted(mlx)
half = len(keys) // 2
idx = {'metadata': {}, 'weight_map': {}}
for i, ks in enumerate([keys[:half], keys[half:]]):
    fn = f'model-{i + 1:05d}-of-00002.safetensors'
    save_file({k: mlx[k].contiguous() for k in ks}, os.path.join(out, fn), metadata={'format': 'mlx'})
    for k in ks:
        idx['weight_map'][k] = fn
json.dump(idx, open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=1)
# reference: tiny layout, F32 exact dequantized values (F64 would be exact; values are bf16 * small int + bf16 -> fit F32? no: keep F64)
save_file({k: (v.to(torch.float64) if v.is_floating_point() else v).contiguous() for k, v in deqd.items()}, os.path.join(ref, 'model.safetensors'))
tc = cfg.get('text_config', cfg)
rcfg = dict(tc)
json.dump(rcfg, open(os.path.join(ref, 'config.json'), 'w'), indent=1)
print(f'{out}: {len(mlx)} tensors, {nq} quantized matrices ({len(overrides)} overrides); {ref}: {len(deqd)} reference tensors')
