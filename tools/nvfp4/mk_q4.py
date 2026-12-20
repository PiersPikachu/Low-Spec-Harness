import torch, shutil, os, json
from transformers.models.qwen4_moe import Qwen4MoeTextConfig, Qwen4MoeForCausalLM
torch.manual_seed(2)
cfg = Qwen4MoeTextConfig(vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
    moe_intermediate_size=64, shared_expert_intermediate_size=64, num_experts_per_tok=2, num_experts=8,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    eos_token_id=1, pad_token_id=0, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}, bos_token_id=None, tie_word_embeddings=False,
    hc_count=2, hc_lowrank=4, ple_layer_ids=[2], ple_embed_dim=128, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=997, make_ngram_vocab_size_divisible_by=1, seed=1234, split_ngram_parts=4,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=64, indexer_budget=64, indexer_compress_ratio=4, num_mtp_layers=0)
m = Qwen4MoeForCausalLM(cfg).to(torch.bfloat16)
m.save_pretrained('q4_base', safe_serialization=True)
for f in ['tokenizer.json', 'tokenizer_config.json']:
    shutil.copy('base_dense/' + f, 'q4_base/')
from safetensors.torch import load_file
t = load_file('q4_base/model.safetensors')
for k, v in sorted(t.items()):
    if 'layers.2.' in k or 'layers.3.' in k or 'layers' not in k: print(k, tuple(v.shape), v.dtype)
