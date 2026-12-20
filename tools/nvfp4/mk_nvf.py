"""Make tiny NVFP4 / FP8 checkpoints in the release layouts (ModelOpt, compressed-tensors, gpt-oss stacks) from a bf16
checkpoint, plus a bf16 twin holding exactly the dequantized weights (per-tensor scales are powers of two, so every
fp4 * s * g and fp8 * scale value is exact in bf16).

    python mk_nvf.py dense|qmoe|gptoss|q4     (in a folder holding the bf16 bases: base_dense = a tiny Qwen3,
                                               base_gptoss = a tiny gpt-oss, qmoe_base / q4_base from mk_qmoe.py / mk_q4.py)

Needs torch, safetensors and transformers. The vaults of scripts/checks/nvfp4_check.bat (data/test_vaults/nvfp4) were
made with these scripts and `cube pack`."""
import json, math, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file

SHARD_SCALE = [1.0]
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def pow2_at_least(x):
    return 2.0 ** math.ceil(math.log2(max(float(x), 1e-30)))

def nvfp4(w):
    """w [out, in] float -> (codes u8 [out, in/2], scales e4m3 [out, in/16], g float (power of two), dequantized f32)"""
    w = w.float()
    out, inn = w.shape
    assert inn % 16 == 0
    g = pow2_at_least(w.abs().max() / (6 * 448))
    b = w.reshape(out, inn // 16, 16)
    s = (b.abs().amax(-1) / (6 * g)).clamp(min=2 ** -9, max=448).to(torch.float8_e4m3fn)
    sf = s.float()
    sf = torch.where(sf == 0, torch.full_like(sf, 2 ** -9), sf)
    s = sf.to(torch.float8_e4m3fn)
    x = b / (sf.unsqueeze(-1) * g)
    idx = (x.abs().unsqueeze(-1) - FP4).abs().argmin(-1)
    code = (idx | ((x < 0).long() << 3)).to(torch.uint8).reshape(out, inn)
    deq = (FP4[idx] * torch.where(x < 0, -1.0, 1.0)).reshape(out, inn // 16, 16) * sf.unsqueeze(-1) * g
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    return packed, s.contiguous(), g, deq.reshape(out, inn)

def fp8(w, mode):
    """mode 'tensor' (one f32 scale) or 'channel' (bf16 [out, 1]) -> (codes e4m3, scale tensor, dequantized f32)"""
    w = w.float()
    if mode == "tensor":
        sc = torch.tensor(pow2_at_least(w.abs().max() / 448), dtype=torch.float32)
        q = (w / sc).to(torch.float8_e4m3fn)
        return q, sc, q.float() * sc
    sc = torch.tensor([pow2_at_least(r.abs().max() / 448) for r in w]).reshape(-1, 1)
    q = (w / sc).to(torch.float8_e4m3fn)
    return q, sc.to(torch.bfloat16), q.float() * sc

def write(dir_, base, tensors, qcfg):
    os.makedirs(dir_, exist_ok=True)
    for f in os.listdir(base):
        if f.endswith(".json") and f != "model.safetensors.index.json":
            shutil.copy(os.path.join(base, f), dir_)
    save_file(tensors, os.path.join(dir_, "model.safetensors"))
    if qcfg is not None:
        c = json.load(open(os.path.join(dir_, "config.json")))
        c["quantization_config"] = qcfg
        json.dump(c, open(os.path.join(dir_, "config.json"), "w"), indent=1)

def convert(base, out_q, out_twin, rules):
    """rules(name, tensor) -> None (keep) or one of 'mo' (ModelOpt NVFP4), 'ct' (compressed-tensors NVFP4),
    'f8t' (FP8 per tensor), 'f8c' (FP8 per channel), 'gpt_rm' / 'gpt_im' (gpt-oss stacked expert, row-major + layout /
    input-major)"""
    src = load_file(os.path.join(base, "model.safetensors"))
    q, twin = {}, {}
    counts = {}
    for n, t in src.items():
        r = rules(n, t)
        counts[r] = counts.get(r, 0) + 1
        if r is None:
            q[n] = t
            twin[n] = t
            continue
        if r in ("mo", "ct"):
            c, s, g, d = nvfp4(t)
            b = n[: -len(".weight")]
            if r == "mo":
                q[n] = c
                q[b + ".weight_scale"] = s
                q[b + ".weight_scale_2"] = torch.tensor(g, dtype=torch.float32)
                q[b + ".input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            else:
                q[b + ".weight_packed"] = c
                q[b + ".weight_scale"] = s
                q[b + ".weight_global_scale"] = torch.tensor([1.0 / g], dtype=torch.float32)
                q[b + ".input_global_scale"] = torch.tensor([1.0], dtype=torch.float32)
            twin[n] = d.to(torch.bfloat16)
        elif r == "f8shard":
            # NVIDIA's Qwen4 release: FP8 n-gram shards sharing P.weight_scale (F32 [1]), no input scale
            sc = torch.tensor(SHARD_SCALE[0], dtype=torch.float32)
            c = (t.float() / sc).to(torch.float8_e4m3fn)
            q[n] = c
            parent = n.rsplit(".shard_", 1)[0]
            q[parent + ".weight_scale"] = sc.reshape(1)
            twin[n] = (c.float() * sc).to(torch.bfloat16)
        elif r in ("f8t", "f8c"):
            c, s, d = fp8(t, "tensor" if r == "f8t" else "channel")
            q[n] = c
            q[n[: -len(".weight")] + ".weight_scale"] = s
            twin[n] = d.to(torch.bfloat16)
        elif r in ("gpt_rm", "gpt_im"):
            # HF gpt-oss bf16 stacks are [E, in, out]; one per-tensor scale for the stack
            E, inn, out = t.shape
            w = t.float().transpose(1, 2)  # [E, out, in]
            g = pow2_at_least(w.abs().max() / (6 * 448))
            cs, ss, ds = [], [], []
            for e in range(E):
                c, s, ge, d = nvfp4_with_g(w[e], g)
                cs.append(c); ss.append(s); ds.append(d)
            C, S, D = torch.stack(cs), torch.stack(ss), torch.stack(ds)
            if r == "gpt_rm":
                q[n] = C
                q[n + ".weight_scale"] = S
                q[n + ".weight_scale_2"] = torch.tensor([g], dtype=torch.bfloat16)
                q[n + ".nvfp4_layout"] = torch.tensor([E, out, inn], dtype=torch.int32)
            else:
                q[n] = C.transpose(1, 2).contiguous()
                q[n + "_weight_scale"] = S.view(torch.uint8).transpose(1, 2).contiguous().view(torch.float8_e4m3fn)
                q[n + "_weight_scale_2"] = torch.tensor(g, dtype=torch.float32)
                q[n + "_input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            twin[n] = D.transpose(1, 2).contiguous().to(torch.bfloat16)
        else:
            raise ValueError(r)
    algo = "NVFP4"
    write(out_q, base, q, {"quant_method": "modelopt", "quant_algo": algo})
    write(out_twin, base, twin, None)
    print(out_q, {str(k): v for k, v in counts.items()})

def nvfp4_with_g(w, g):
    """nvfp4 with a given per-tensor scale (a stack shares one)"""
    out, inn = w.shape
    b = w.reshape(out, inn // 16, 16)
    sf = (b.abs().amax(-1) / (6 * g)).clamp(min=2 ** -9, max=448).to(torch.float8_e4m3fn).float()
    sf = torch.where(sf == 0, torch.full_like(sf, 2 ** -9), sf)
    s = sf.to(torch.float8_e4m3fn)
    x = b / (sf.unsqueeze(-1) * g)
    idx = (x.abs().unsqueeze(-1) - FP4).abs().argmin(-1)
    code = (idx | ((x < 0).long() << 3)).to(torch.uint8).reshape(out, inn)
    deq = (FP4[idx] * torch.where(x < 0, -1.0, 1.0)).reshape(out, inn // 16, 16) * sf.unsqueeze(-1) * g
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), s.contiguous(), g, deq.reshape(out, inn)

if __name__ == "__main__":
    which = sys.argv[1]
    lin = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    is_lin = lambda n: n.endswith(".weight") and any(f".{x}." in n for x in lin)
    if which == "dense":
        base = "base_dense"
        # ModelOpt: layer linears NVFP4 except o_proj FP8 per channel (CT style scale), lm_head NVFP4
        def r_mo(n, t):
            if n == "lm_head.weight":
                return "mo"
            if ".o_proj." in n:
                return "f8c"
            return "mo" if is_lin(n) else None
        convert(base, "dense_mo", "dense_mo_twin", r_mo)
        # compressed-tensors: layer linears + the embedding NVFP4, lm_head FP8 per tensor
        def r_ct(n, t):
            if n == "lm_head.weight":
                return "f8t"
            if n.endswith("embed_tokens.weight"):
                return "ct"
            return "ct" if is_lin(n) else None
        convert(base, "dense_ct", "dense_ct_twin", r_ct)
    elif which == "qmoe":
        base = "qmoe_base"
        def r(n, t):
            if ".mlp.experts." in n and n.endswith(".weight"):
                return "mo"
            if ".self_attn." in n and n.endswith("_proj.weight"):
                return "f8t"
            return None
        convert(base, "qmoe_mo", "qmoe_mo_twin", r)
    elif which == "q4":
        base = "q4_base"
        src = load_file(base + "/model.safetensors")
        SHARD_SCALE[0] = pow2_at_least(max(v.float().abs().max() for k, v in src.items() if ".ngram_embedding.shard_" in k) / 448)
        # NVIDIA layout: experts NVFP4 (ModelOpt, one matrix each), n-gram tables FP8 sharing one scale, the rest bf16
        def r_nv(n, t):
            if ".mlp.experts." in n and n.endswith(".weight"):
                return "mo"
            if ".ngram_embedding.shard_" in n:
                return "f8shard"
            return None
        convert(base, "q4_nv", "q4_nv_twin", r_nv)
        # RedHatAI layout: experts NVFP4 (compressed-tensors); DeltaNet, shared expert and indexer projections FP8 per channel
        def r_rh(n, t):
            if ".mlp.experts." in n and n.endswith(".weight"):
                return "ct"
            if n.endswith(".weight") and t.dim() == 2 and any(x in n for x in (".linear_attn.in_proj", ".linear_attn.out_proj", ".shared_expert.", ".indexer.index_qk_proj")):
                return "f8c"
            return None
        convert(base, "q4_rh", "q4_rh_twin", r_rh)
    elif which == "gptoss":
        base = "base_gptoss"
        def r_rm(n, t):
            return "gpt_rm" if n.endswith("mlp.experts.gate_up_proj") or n.endswith("mlp.experts.down_proj") else None
        convert(base, "gpt_rm", "gpt_rm_twin", r_rm)
        def r_im(n, t):
            return "gpt_im" if n.endswith("mlp.experts.gate_up_proj") or n.endswith("mlp.experts.down_proj") else None
        convert(base, "gpt_im", "gpt_im_twin", r_im)
        def r_ct(n, t):
            return "ct" if ".self_attn." in n and n.endswith("_proj.weight") else None
        convert(base, "gpt_ctattn", "gpt_ctattn_twin", r_ct)
