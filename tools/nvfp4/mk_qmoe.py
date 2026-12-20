import torch, os, shutil
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
torch.manual_seed(1)
cfg = Qwen3MoeConfig(vocab_size=512, hidden_size=128, intermediate_size=256, moe_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, max_position_embeddings=4096, eos_token_id=1, bos_token_id=None, tie_word_embeddings=False, decoder_sparse_step=1, mlp_only_layers=[])
m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
with torch.no_grad():
    for p in m.parameters(): p.mul_(4.0)
m.save_pretrained('qmoe_base', safe_serialization=True)
for f in ['tokenizer.json', 'tokenizer_config.json']:
    shutil.copy('base_dense/' + f, 'qmoe_base/')
from safetensors.torch import load_file
t = load_file('qmoe_base/model.safetensors'); print(sorted({k.split('layers.0.')[-1]:tuple(v.shape) for k,v in t.items() if 'layers.0.' in k}.items())[:12])
