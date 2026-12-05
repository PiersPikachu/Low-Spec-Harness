"""make_release.py -- re-save the tiny model (make_tiny.py) in the layout of the released Qwen4-35B-A3B checkpoint.

  python make_release.py TINY_DIR OUT_DIR

transformers' own save_pretrained of Qwen4MoeForConditionalGeneration writes the release layout: bf16,
`model.language_model.*`, a top-level `lm_head`, the n-gram table split into `split_ngram_parts` shards, int64
n-gram buffers, a vision tower. An `mtp.*` tensor is added as well (the release has an MTP head). The script then
loads OUT_DIR back with transformers and checks that it gives TINY_DIR's golden logits, which proves the release
layout (shard order included) holds the same model."""
import sys, os, json, glob
import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

src, out = sys.argv[1], sys.argv[2]
tc = json.load(open(os.path.join(src, 'config.json')))
for k in ('architectures', 'transformers_version', 'dtype', 'torch_dtype'):
    tc.pop(k, None)
tc['split_ngram_parts'] = 4
tc['layer_types'] = ['full_attention' if t == 'indexed_attention' else t for t in tc['layer_types']]   # as released
vc = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=4,
          spatial_merge_size=2, temporal_patch_size=2, in_channels=3, num_position_embeddings=16)
cfg = Qwen4MoeConfig(text_config=tc, vision_config=vc, tie_word_embeddings=False)
torch.manual_seed(0)
model = Qwen4MoeForConditionalGeneration(cfg).eval()
sd = load_file(os.path.join(src, 'model.safetensors'))
with torch.no_grad():
    own = model.state_dict()
    n = 0
    for k, v in sd.items():
        t = 'lm_head.weight' if k == 'lm_head.weight' else k.replace('model.', 'model.language_model.', 1)
        own[t].copy_(v)
        n += 1
print(f'copied {n} text tensors')
model = model.to(torch.bfloat16)
model.save_pretrained(out, max_shard_size='2MB')
# save_pretrained splits the experts per expert; the release stores them fused per layer, as transformers holds them:
# experts.gate_up_proj [E, 2I, H] (gate rows then up rows) and experts.down_proj [E, H, I]
import re
idx = json.load(open(os.path.join(out, 'model.safetensors.index.json')))
files = sorted(glob.glob(os.path.join(out, 'model-*.safetensors')))
data = {f: load_file(f) for f in files}
ex = re.compile(r'^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$')
per = {}
for f, d in data.items():
    for k in list(d):
        m = ex.match(k)
        if m:
            per.setdefault(m[1], {})[(int(m[2]), m[3])] = d.pop(k)
            del idx['weight_map'][k]
for pre, t in per.items():
    E = 1 + max(e for e, _ in t)
    f = files[0]
    data[f][pre + '.gate_up_proj'] = torch.stack([torch.cat([t[(e, 'gate_proj')], t[(e, 'up_proj')]]) for e in range(E)])
    data[f][pre + '.down_proj'] = torch.stack([t[(e, 'down_proj')] for e in range(E)])
    idx['weight_map'][pre + '.gate_up_proj'] = idx['weight_map'][pre + '.down_proj'] = os.path.basename(f)
# the release carries an MTP head that the text model ignores: add one tensor of it to the last shard
data[files[-1]]['mtp.fc_hidden.weight'] = torch.randn(64, 128).to(torch.bfloat16)
idx['weight_map']['mtp.fc_hidden.weight'] = os.path.basename(files[-1])
for f, d in data.items():
    save_file({k: v.contiguous() for k, v in d.items()}, f, metadata={'format': 'pt'})
json.dump(idx, open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=1)
# as released: generation_config lists another EOS first ([<|im_end|>, <|endoftext|>]); the n-gram hashes use the
# text config's eos_token_id, which an engine must not confuse with generation_config's first entry
json.dump({'eos_token_id': [5, tc['eos_token_id']]}, open(os.path.join(out, 'generation_config.json'), 'w'))

# load back and compare with the golden logits
back = Qwen4MoeForConditionalGeneration.from_pretrained(out, dtype=torch.float32).eval()
back.config.text_config._attn_implementation = 'eager'
gold = json.load(open(os.path.join(src, 'golden.json')))
with torch.no_grad():
    lg = back(input_ids=torch.tensor([gold['prompt']])).logits[0]
P = torch.tensor(gold['prompt_logits'])
rel = ((lg - P).norm() / P.norm()).item()
keys = list(idx['weight_map'])
print(f'{out}: {len(keys)} tensors in {len(set(idx["weight_map"].values()))} files; '
      f'ngram shards {sum("ngram_embedding.shard_" in k for k in keys)}; reloaded logits relL2 vs golden {rel:.2e}')
sys.exit(0 if rel < 1e-5 else 1)
