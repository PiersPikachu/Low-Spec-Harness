"""make_hf_fixture.py <out_dir> -- small synthetic Hugging Face checkpoints, one per architecture the packer accepts.
No download needed. Each folder holds config.json + model.safetensors with the real Hugging Face tensor names and
dtypes, filled with seeded random values (weights ~ N(0, 0.02) rounded to bf16, MXFP4 blocks/scales random bytes):
  llama_tied_f32norm  LlamaForCausalLM, tied embeddings (no lm_head tensor), norms stored as F32
  qwen2_bias          Qwen2ForCausalLM, q/k/v biases, untied lm_head
  qwen3_tied          Qwen3ForCausalLM, q_norm/k_norm, lm_head present and byte-identical to the embedding
  qwen3_moe           Qwen3MoeForCausalLM, every layer sparse (router + per-expert gate/up/down)
  qwen3_moe_mixed     Qwen3MoeForCausalLM, 4 layers, layers 0 and 2 dense (mlp_only_layers): mixed dense/MoE
  gpt_oss             GptOssForCausalLM, MXFP4 experts (U8 blocks/scales, some rows with wide scale ranges),
                      attention biases and sinks, sliding/full layers, YaRN rope
  gpt_oss_bf16_tied   GptOssForCausalLM, dequantized bf16 experts ([E, in, out]), tied embeddings (no lm_head)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cube_vault import write_safetensors  # noqa: E402

V, H, L = 512, 64, 2


def gen(seed):
    rng = np.random.default_rng(seed)

    def bf16(*shape):
        f = (rng.standard_normal(shape) * 0.02).astype('<f4')
        return (f.view('<u4') >> 16).astype('<u2'), 'BF16'

    def norm(n, dt='BF16'):
        f = (1 + rng.standard_normal(n) * 0.1).astype('<f4')
        if dt == 'F32':
            return f, 'F32'
        return (f.view('<u4') >> 16).astype('<u2'), 'BF16'
    return rng, bf16, norm


def dense(name, arch, mtype, seed, *, tie, bias=False, qk_norm=False, head_lm=False, norm_dt='BF16'):
    rng, bf16, norm = gen(seed)
    nh, nkv, hd, inter = 4, 2, 16, 128
    t = {'model.embed_tokens.weight': bf16(V, H), 'model.norm.weight': norm(H, norm_dt)}
    if not tie:
        t['lm_head.weight'] = bf16(V, H)
    elif head_lm:
        t['lm_head.weight'] = t['model.embed_tokens.weight']
    for l in range(L):
        p = f'model.layers.{l}.'
        t[p + 'input_layernorm.weight'] = norm(H, norm_dt)
        t[p + 'post_attention_layernorm.weight'] = norm(H, norm_dt)
        t[p + 'self_attn.q_proj.weight'] = bf16(nh * hd, H)
        t[p + 'self_attn.k_proj.weight'] = bf16(nkv * hd, H)
        t[p + 'self_attn.v_proj.weight'] = bf16(nkv * hd, H)
        t[p + 'self_attn.o_proj.weight'] = bf16(H, nh * hd)
        t[p + 'mlp.gate_proj.weight'] = bf16(inter, H)
        t[p + 'mlp.up_proj.weight'] = bf16(inter, H)
        t[p + 'mlp.down_proj.weight'] = bf16(H, inter)
        if bias:
            t[p + 'self_attn.q_proj.bias'] = bf16(nh * hd)
            t[p + 'self_attn.k_proj.bias'] = bf16(nkv * hd)
            t[p + 'self_attn.v_proj.bias'] = bf16(nkv * hd)
        if qk_norm:
            t[p + 'self_attn.q_norm.weight'] = norm(hd)
            t[p + 'self_attn.k_norm.weight'] = norm(hd)
    cfg = dict(architectures=[arch], model_type=mtype, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
               num_attention_heads=nh, num_key_value_heads=nkv, head_dim=hd, vocab_size=V, rms_norm_eps=1e-6,
               rope_theta=10000.0, tie_word_embeddings=tie, hidden_act='silu', eos_token_id=2, torch_dtype='bfloat16')
    return name, cfg, t


def qwen3_moe(seed, layers=L, mlp_only=()):
    rng, bf16, norm = gen(seed)
    nh, nkv, hd, E, mi = 4, 2, 16, 8, 32
    t = {'model.embed_tokens.weight': bf16(V, H), 'model.norm.weight': norm(H), 'lm_head.weight': bf16(V, H)}
    for l in range(layers):
        p = f'model.layers.{l}.'
        if l in mlp_only:                                   # dense layer inside the MoE model
            for k, v in (('input_layernorm.weight', norm(H)), ('post_attention_layernorm.weight', norm(H)),
                         ('self_attn.q_norm.weight', norm(hd)), ('self_attn.k_norm.weight', norm(hd)),
                         ('self_attn.q_proj.weight', bf16(nh * hd, H)), ('self_attn.k_proj.weight', bf16(nkv * hd, H)),
                         ('self_attn.v_proj.weight', bf16(nkv * hd, H)), ('self_attn.o_proj.weight', bf16(H, nh * hd)),
                         ('mlp.gate_proj.weight', bf16(128, H)), ('mlp.up_proj.weight', bf16(128, H)),
                         ('mlp.down_proj.weight', bf16(H, 128))):
                t[p + k] = v
            continue
        for k, v in (('input_layernorm.weight', norm(H)), ('post_attention_layernorm.weight', norm(H)),
                     ('self_attn.q_norm.weight', norm(hd)), ('self_attn.k_norm.weight', norm(hd)),
                     ('self_attn.q_proj.weight', bf16(nh * hd, H)), ('self_attn.k_proj.weight', bf16(nkv * hd, H)),
                     ('self_attn.v_proj.weight', bf16(nkv * hd, H)), ('self_attn.o_proj.weight', bf16(H, nh * hd)),
                     ('mlp.gate.weight', bf16(E, H))):
            t[p + k] = v
        for e in range(E):
            t[f'{p}mlp.experts.{e}.gate_proj.weight'] = bf16(mi, H)
            t[f'{p}mlp.experts.{e}.up_proj.weight'] = bf16(mi, H)
            t[f'{p}mlp.experts.{e}.down_proj.weight'] = bf16(H, mi)
    cfg = dict(architectures=['Qwen3MoeForCausalLM'], model_type='qwen3_moe', hidden_size=H, intermediate_size=128,
               moe_intermediate_size=mi, num_experts=E, num_experts_per_tok=2, norm_topk_prob=True,
               decoder_sparse_step=1, mlp_only_layers=list(mlp_only), num_hidden_layers=layers, num_attention_heads=nh,
               num_key_value_heads=nkv, head_dim=hd, vocab_size=V, rms_norm_eps=1e-6, rope_theta=1e6,
               tie_word_embeddings=False, hidden_act='silu', eos_token_id=2, torch_dtype='bfloat16')
    return ('qwen3_moe_mixed' if mlp_only else 'qwen3_moe'), cfg, t


def gpt_oss(seed, bf16_experts=False, tied=False):
    rng, bf16, norm = gen(seed)
    nh, nkv, hd, E, inter = 4, 2, 16, 8, 64
    t = {'model.embed_tokens.weight': bf16(V, H), 'model.norm.weight': norm(H)}
    if not tied:
        t['lm_head.weight'] = bf16(V, H)
    for l in range(L):
        p = f'model.layers.{l}.'
        for k, v in (('input_layernorm.weight', norm(H)), ('post_attention_layernorm.weight', norm(H)),
                     ('self_attn.q_proj.weight', bf16(nh * hd, H)), ('self_attn.k_proj.weight', bf16(nkv * hd, H)),
                     ('self_attn.v_proj.weight', bf16(nkv * hd, H)), ('self_attn.o_proj.weight', bf16(H, nh * hd)),
                     ('self_attn.q_proj.bias', bf16(nh * hd)), ('self_attn.k_proj.bias', bf16(nkv * hd)),
                     ('self_attn.v_proj.bias', bf16(nkv * hd)), ('self_attn.o_proj.bias', bf16(H)),
                     ('self_attn.sinks', bf16(nh)), ('mlp.router.weight', bf16(E, H)), ('mlp.router.bias', bf16(E)),
                     ('mlp.experts.gate_up_proj_bias', bf16(E, 2 * inter)), ('mlp.experts.down_proj_bias', bf16(E, H))):
            t[p + k] = v
        if bf16_experts:                                    # dequantized layout: [E, in, out]
            t[p + 'mlp.experts.gate_up_proj'] = bf16(E, H, 2 * inter)
            t[p + 'mlp.experts.down_proj'] = bf16(E, inter, H)
            continue
        for nm, rows, cols in (('gate_up_proj', 2 * inter, H), ('down_proj', H, inter)):
            nb = cols // 32
            sc = rng.integers(120, 124, (E, rows, nb)).astype('u1')
            wide = rng.random((E, rows)) < 0.2                   # scale spread > 3: stored as MXF2 exception rows
            sc[wide] = rng.integers(100, 140, (int(wide.sum()), nb)).astype('u1')
            t[f'{p}mlp.experts.{nm}_blocks'] = (rng.integers(0, 256, (E, rows, nb, 16)).astype('u1'), 'U8')
            t[f'{p}mlp.experts.{nm}_scales'] = (sc, 'U8')
    cfg = dict(architectures=['GptOssForCausalLM'], model_type='gpt_oss', hidden_size=H, intermediate_size=inter,
               num_local_experts=E, num_experts_per_tok=2, experts_per_token=2, num_hidden_layers=L,
               num_attention_heads=nh, num_key_value_heads=nkv, head_dim=hd, vocab_size=V, rms_norm_eps=1e-5,
               rope_theta=150000, sliding_window=128, layer_types=['sliding_attention', 'full_attention'],
               rope_scaling=dict(rope_type='yarn', factor=32.0, beta_fast=32.0, beta_slow=1.0,
                                 original_max_position_embeddings=4096, truncate=False),
               swiglu_limit=7.0, attention_bias=True, tie_word_embeddings=tied, eos_token_id=2,
               torch_dtype='bfloat16')
    if not bf16_experts:
        cfg['quantization_config'] = {'quant_method': 'mxfp4', 'modules_to_not_convert': [
            'model.layers.*.self_attn', 'model.layers.*.mlp.router', 'model.embed_tokens', 'lm_head']}
    return ('gpt_oss_bf16_tied' if bf16_experts and tied else 'gpt_oss_bf16' if bf16_experts else 'gpt_oss'), cfg, t


FIXTURES = [lambda: dense('llama_tied_f32norm', 'LlamaForCausalLM', 'llama', 1, tie=True, norm_dt='F32'),
            lambda: dense('qwen2_bias', 'Qwen2ForCausalLM', 'qwen2', 2, tie=False, bias=True),
            lambda: dense('qwen3_tied', 'Qwen3ForCausalLM', 'qwen3', 3, tie=True, qk_norm=True, head_lm=True),
            lambda: qwen3_moe(4),
            lambda: qwen3_moe(6, layers=4, mlp_only=(0, 2)),
            lambda: gpt_oss(5),
            lambda: gpt_oss(7, bf16_experts=True, tied=True)]


def main(out):
    names = []
    for f in FIXTURES:
        name, cfg, t = f()
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        json.dump(cfg, open(os.path.join(d, 'config.json'), 'w'), indent=1)
        write_safetensors(os.path.join(d, 'model.safetensors'), [(n, a, dt) for n, (a, dt) in sorted(t.items())])
        names.append(name)
        print(f'fixture {name}: {len(t)} tensors')
    return names


if __name__ == '__main__':
    main(sys.argv[1])
