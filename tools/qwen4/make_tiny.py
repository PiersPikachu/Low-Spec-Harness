"""make_tiny.py -- a tiny random Qwen4-MoE (text) checkpoint + golden outputs from Hugging Face transformers.

  python make_tiny.py OUT_DIR [--seed N]

Writes OUT_DIR/config.json, model.safetensors (transformers' own tensor names, bf16-exact values stored as float32
so the harness and transformers see the same numbers), and golden.json:
  prompt ids, full-forward logits of the prompt, and greedy decode with the cache (token by token) - so the
  recurrent (DeltaNet) state, conv states, n-gram context and the QSA indexer's compressed keys are all exercised.
The QSA budget is set small (8 tokens = 2 groups of 4) so that sparse selection really happens within ~40 tokens."""
import sys, os, json, argparse
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--budget', type=int, default=8)
a = ap.parse_args()
torch.manual_seed(a.seed)

cfg = Qwen4MoeTextConfig(
    vocab_size=512, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
    linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=48, num_experts=8,
    num_experts_per_tok=3, norm_topk_prob=True,
    layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'indexed_attention'] * 2,
    hc_count=4, hc_lowrank=24, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=997, make_ngram_vocab_size_divisible_by=128, seed=1234,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=a.budget, indexer_compress_ratio=4,
    rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25,
                     'mrope_section': [2, 1, 1]},
    max_position_embeddings=4096, rms_norm_eps=1e-6, eos_token_id=3, bos_token_id=None, pad_token_id=None,
    tie_word_embeddings=False,
    output_gate_type='sigmoid',     # as released: the DeltaNet output norm gates with sigmoid, not hidden_act (silu)
)
cfg._attn_implementation = 'eager'
model = Qwen4MoeForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        # random, not the init's zeros/ones (zero-centred norms, gates): every path must matter; bf16-representable
        p.copy_((torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.2)).to(torch.bfloat16).to(torch.float32))
    for n, m in model.named_modules():
        if hasattr(m, 'A_log'):
            m.A_log.copy_(torch.log(torch.rand_like(m.A_log) * 4 + 0.5).to(torch.bfloat16).float())

os.makedirs(a.out, exist_ok=True)
sd = {k: v.contiguous() for k, v in model.state_dict().items()}
save_file(sd, os.path.join(a.out, 'model.safetensors'))
conf = cfg.to_dict()
conf['architectures'] = ['Qwen4MoeForCausalLM']
json.dump(conf, open(os.path.join(a.out, 'config.json'), 'w'), indent=1, default=str)

g = torch.Generator().manual_seed(a.seed + 1)
prompt = torch.randint(4, cfg.vocab_size, (1, 37), generator=g)
prompt[0, 11] = 3                                    # an EOS inside: the n-gram hashes restart after it
with torch.no_grad():
    full = model(prompt).logits[0]                   # no cache: chunked DeltaNet, whole-prompt indexer
    out = model(prompt, use_cache=True)
    cache, toks, steps = out.cache if hasattr(out, 'cache') else out.past_key_values, [], []
    nxt = out.logits[0, -1].argmax().item()
    for i in range(24):                              # token by token: recurrent DeltaNet, conv/ngram states, QSA cache
        toks.append(nxt)
        o = model(torch.tensor([[nxt]]), cache=cache, use_cache=True)
        cache = o.cache if hasattr(o, 'cache') else o.past_key_values
        steps.append(o.logits[0, -1].tolist())
        nxt = o.logits[0, -1].argmax().item()
    # the same continuation in one pass, no cache: must agree with the step-by-step logits
    seq = torch.cat([prompt, torch.tensor([toks])], dim=1)
    full2 = model(seq).logits[0, prompt.shape[1]:]
diff = (full2 - torch.tensor(steps)).abs().max().item()
json.dump({'prompt': prompt[0].tolist(), 'prompt_logits': full.tolist(), 'greedy': toks, 'step_logits': steps,
           'cache_vs_full_maxdiff': diff}, open(os.path.join(a.out, 'golden.json'), 'w'))
print(f'wrote {a.out}: {sum(v.numel() for v in sd.values()):,} params, {len(sd)} tensors; greedy {toks[:8]}...; '
      f'cached vs uncached logits max diff {diff:.2e}')
