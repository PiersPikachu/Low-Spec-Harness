"""gate.py -- a tiny random model of a Hugging Face model type, and transformers' outputs for it: the reference an
architecture file must reproduce before the harness trusts it (the parity gate).

  python gate.py MODEL_TYPE OUT_DIR [--set key=value ...] [--from CONFIG_JSON]

The config is the model type's defaults (or CONFIG_JSON, e.g. the real model's) shrunk to a few layers and a small
width, keeping everything else (norm kinds, soft-caps, rope settings, layer types). Weights are random and
bf16-representable, including norm weights and biases, so every term of the forward pass matters. OUT_DIR gets the
checkpoint (bf16 safetensors, config.json) and golden.json: the logits of a 40-token prompt (one pass, no cache) and a
16-token greedy continuation decoded with the cache, token by token, with its logits.
The prompt is longer than the shrunk sliding window (8), so windowed layers really drop tokens."""
import sys, os, json, argparse
import torch
from transformers import AutoConfig, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument('model_type')
ap.add_argument('out')
ap.add_argument('--from', dest='src')
ap.add_argument('--set', action='append', default=[])
ap.add_argument('--seed', type=int, default=11)
a = ap.parse_args()
torch.manual_seed(a.seed)

if a.src:
    base = json.load(open(a.src))
    base = base.get('text_config', base)
    cfg = AutoConfig.for_model(a.model_type, **{k: v for k, v in base.items() if k not in ('architectures', 'auto_map', 'transformers_version', 'model_type', 'dtype', 'torch_dtype')})
else:
    cfg = AutoConfig.for_model(a.model_type)
small = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
             head_dim=16, vocab_size=512, max_position_embeddings=4096, sliding_window=8, query_pre_attn_scalar=16,
             max_window_layers=2, pad_token_id=0, num_experts=8, num_local_experts=8, num_experts_per_tok=2,
             moe_intermediate_size=32, shared_expert_intermediate_size=48, decoder_sparse_step=1)
d = cfg.to_dict()
for k, v in small.items():
    if k in d:
        d[k] = v
d.pop('layer_types', None)              # recomputed for the shrunk layer count
for kv in a.set:
    k, v = kv.split('=', 1)
    d[k] = json.loads(v)
d['tie_word_embeddings'] = d.get('tie_word_embeddings', False)
cfg = AutoConfig.for_model(a.model_type, **{k: v for k, v in d.items() if k not in ('model_type', 'transformers_version', 'architectures')})
cfg._attn_implementation = 'eager'
model = AutoModelForCausalLM.from_config(cfg).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        p.copy_((torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.2)).to(torch.bfloat16).to(torch.float32))
    model.tie_weights()
os.makedirs(a.out, exist_ok=True)

g = torch.Generator().manual_seed(a.seed + 1)
prompt = torch.randint(4, cfg.vocab_size, (1, 40), generator=g)
with torch.no_grad():
    full = model(prompt).logits[0]
    out = model(prompt, use_cache=True)
    cache = getattr(out, 'past_key_values', None) or getattr(out, 'cache', None)
    toks, steps = [], []
    nxt = out.logits[0, -1].argmax().item()
    for i in range(16):
        toks.append(nxt)
        o = model(torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
        cache = getattr(o, 'past_key_values', None) or getattr(o, 'cache', None)
        steps.append(o.logits[0, -1].tolist())
        nxt = o.logits[0, -1].argmax().item()
    full2 = model(torch.cat([prompt, torch.tensor([toks])], 1)).logits[0, prompt.shape[1]:]
diff = (full2 - torch.tensor(steps)).abs().max().item()
# save only now: .to(bfloat16) also rounds buffers such as the rotary inverse frequencies, which the checkpoint does
# not hold - the golden must come from the float32 model. Then reload and check the checkpoint is that model.
model.to(torch.bfloat16).save_pretrained(a.out)
back = AutoModelForCausalLM.from_pretrained(a.out, dtype=torch.float32, attn_implementation='eager').eval()
with torch.no_grad():
    rl = ((back(prompt).logits[0] - full).norm() / full.norm()).item()
assert rl < 1e-5, f'the saved checkpoint does not reproduce the golden logits (relL2 {rl:.1e})'
r = lambda v: [float('%.7g' % x) for x in v]
json.dump({'prompt': prompt[0].tolist(), 'prompt_logits': [r(x) for x in full.tolist()], 'greedy': toks,
           'step_logits': [r(x) for x in steps], 'source': f'tools/adapter/gate.py {a.model_type} (seed {a.seed})'},
          open(os.path.join(a.out, 'golden.json'), 'w'), separators=(',', ':'))
print(f'{a.model_type}: {sum(p.numel() for p in model.parameters()):,} params; greedy {toks[:6]}...; cached vs uncached {diff:.1e}; '
      f'checkpoint reload {rl:.1e}')
