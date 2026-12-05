"""ref_numpy.py -- an independent, token-by-token NumPy implementation of the Qwen4-MoE text model, written from the
spec in docs/QWEN4_MOE.md (not from transformers' code paths: recurrent DeltaNet only, the QSA indexer evaluated per
query, the n-gram hashes with explicit wrapping int64 arithmetic). It is the blueprint for the Rust engine.

  python ref_numpy.py TINY_DIR        compares with TINY_DIR/golden.json (from make_tiny.py)

Everything is float64 here, so the differences to transformers (float32) show the reference's own error budget."""
import sys, os, json
import numpy as np
from safetensors.numpy import load_file

D = sys.argv[1]
cfg = json.load(open(os.path.join(D, 'config.json')))
W = {k: v.astype(np.float64) if v.dtype.kind == 'f' else v for k, v in load_file(os.path.join(D, 'model.safetensors')).items()}
EPS = cfg['rms_norm_eps']
H, HC = cfg['hidden_size'], cfg['hc_count']
EOS = cfg['eos_token_id'][0] if isinstance(cfg['eos_token_id'], list) else cfg['eos_token_id']
M64 = (1 << 64) - 1


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def rms(x, w, group=None):
    """Qwen4 RMSNorm: zero-centred weight, (1 + w); per group of `group` features when given."""
    s = x.reshape(-1, group) if group else x[None]
    s = s / np.sqrt((s * s).mean(-1, keepdims=True) + EPS)
    return s.reshape(x.shape) * (1 + w)


def lin(name, x):
    return W[name] @ x


# ---- rotary (partial): text positions are the same on all three M-RoPE axes, so plain RoPE on the first rot dims
rp = cfg['rope_parameters']
HD = cfg['head_dim']
ROT = int(HD * rp.get('partial_rotary_factor', 1.0))
INV = 1.0 / (rp['rope_theta'] ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))


def rope(x, pos):
    """x: (..., d) with d >= ROT; rotate_half on the first ROT dims."""
    f = pos * INV
    cos, sin = np.concatenate([np.cos(f)] * 2), np.concatenate([np.sin(f)] * 2)
    r, rest = x[..., :ROT], x[..., ROT:]
    half = ROT // 2
    rot = np.concatenate([-r[..., half:], r[..., :half]], -1)
    return np.concatenate([r * cos + rot * sin, rest], -1)


# ---- hyper-connections
def gated_residual(pre, hyper, combine=True):
    n = rms(hyper, W[pre + '.hc_norm.weight'], group=H)
    mix = sigmoid(lin(pre + '.input_mix_weight_up.weight', silu(lin(pre + '.input_mix_weight_down.weight', n) / HC)))
    mixed = (mix * n).reshape(HC, H).mean(0)
    if not combine:
        return mixed
    inject = 2 * sigmoid(lin(pre + '.block_inject_weight.weight', n) / HC)
    return mixed, inject


# ---- n-gram hashing (PLE)
def wrap64(v):
    v &= M64
    return v - (1 << 64) if v >= 1 << 63 else v


class Layer:
    def __init__(self, i):
        self.i, self.p = i, f'model.layers.{i}'
        self.kind = cfg['layer_types'][i]
        self.conv = None        # DeltaNet conv history (K-1 previous inputs)
        self.S = None           # DeltaNet state (nv, dk, dv)
        self.ctx = [EOS] * (cfg['ngram_size'] - 1)
        self.ple_hist = []      # PLE conv inputs (normed gated values)
        self.k, self.v, self.ik = [], [], []   # attention keys/values, indexer raw keys (per token)

    # -- DeltaNet
    def deltanet(self, x):
        p = self.p + '.linear_attn'
        nk, nv = cfg['linear_num_key_heads'], cfg['linear_num_value_heads']
        dk, dv = cfg['linear_key_head_dim'], cfg['linear_value_head_dim']
        K = cfg['linear_conv_kernel_dim']
        qkv = lin(p + '.in_proj_qkv.weight', x)
        if self.conv is None:
            self.conv = [np.zeros_like(qkv)] * (K - 1)
        hist = self.conv + [qkv]
        cw = W[p + '.conv1d.weight'][:, 0, :]                      # (C, K): out[t] = sum_j w[j] * x[t-K+1+j]
        qkv = silu(sum(cw[:, j] * hist[j] for j in range(K)))
        self.conv = hist[1:]
        q, k, v = qkv[:nk * dk].reshape(nk, dk), qkv[nk * dk:2 * nk * dk].reshape(nk, dk), qkv[2 * nk * dk:].reshape(nv, dv)
        z = lin(p + '.in_proj_z.weight', x).reshape(nv, dv)
        beta = sigmoid(lin(p + '.in_proj_b.weight', x))
        g = -np.exp(W[p + '.A_log']) * softplus(lin(p + '.in_proj_a.weight', x) + W[p + '.dt_bias'])
        rep = nv // nk
        q, k = np.repeat(q, rep, 0), np.repeat(k, rep, 0)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(dk)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        if self.S is None:
            self.S = np.zeros((nv, dk, dv))
        out = np.zeros((nv, dv))
        for h in range(nv):
            S = self.S[h] * np.exp(g[h])
            delta = (v[h] - k[h] @ S) * beta[h]
            S = S + np.outer(k[h], delta)
            self.S[h] = S
            out[h] = q[h] @ S
        nw = W[p + '.norm.weight']
        act = sigmoid if (cfg.get('output_gate_type') or cfg.get('hidden_act', 'silu')) == 'sigmoid' else silu
        o = out / np.sqrt((out * out).mean(-1, keepdims=True) + EPS) * nw * act(z)   # RMSNormGated: weight as is
        return lin(p + '.out_proj.weight', o.reshape(-1))

    # -- QSA attention
    def attention(self, x, pos):
        p = self.p + '.self_attn'
        nh, nkv = cfg['num_attention_heads'], cfg['num_key_value_heads']
        qg = lin(p + '.q_proj.weight', x).reshape(nh, 2 * HD)
        q, gate = qg[:, :HD], qg[:, HD:].reshape(-1)
        q = np.stack([rope(rms(q[h], W[p + '.q_norm.weight']), pos) for h in range(nh)])
        k = lin(p + '.k_proj.weight', x).reshape(nkv, HD)
        k = np.stack([rope(rms(k[h], W[p + '.k_norm.weight']), pos) for h in range(nkv)])
        v = lin(p + '.v_proj.weight', x).reshape(nkv, HD)
        self.k.append(k)
        self.v.append(v)
        sel = self.indexer(x, pos)
        out = np.zeros((nh, HD))
        for h in range(nh):
            kv = h // (nh // nkv)
            s = np.array([q[h] @ self.k[t][kv] for t in sel]) / np.sqrt(HD)
            w = np.exp(s - s.max())
            w /= w.sum()
            out[h] = sum(w[i] * self.v[t][kv] for i, t in enumerate(sel))
        return lin(p + '.o_proj.weight', out.reshape(-1) * sigmoid(gate))

    def indexer(self, x, pos):
        """Token positions this query attends to: the top budget/R complete groups of R tokens by the indexer's
        score, plus the current incomplete group (always including itself)."""
        p = self.p + '.self_attn.indexer'
        ni, dI, R, budget = cfg['indexer_n_heads'], cfg['indexer_head_dim'], cfg['indexer_compress_ratio'], cfg['indexer_budget']
        qk = lin(p + '.index_qk_proj.weight', x)
        q = qk[:ni * dI].reshape(ni, dI)
        self.ik.append(qk[ni * dI:])                              # raw key, one head
        q = np.stack([rope(rms(q[h], W[p + '.q_layernorm.weight']), pos) for h in range(ni)])
        complete = (pos + 1) // R
        scores = []
        for g in range(complete):
            kg = rms(np.mean(self.ik[g * R:(g + 1) * R], axis=0), W[p + '.k_layernorm.weight'])
            kg = rope(kg, g * R)                                  # the group's first token position
            scores.append(sum(max(q[h] @ kg, 0.0) for h in range(ni)) / np.sqrt(dI))
        nsel = min(budget // R, complete)
        groups = sorted(np.argsort(-np.array(scores), kind='stable')[:nsel]) if complete else []
        toks = [g * R + o for g in groups for o in range(R)] + list(range(complete * R, pos + 1))
        return toks

    # -- PLE
    def ple(self, hyper, tok):
        p = self.p + '.ple'
        e = p + '.ple_embedding'
        n = cfg['ngram_size']
        mult = [int(m) for m in W[e + '.layer_multipliers']]
        sizes, offs = W[e + '.ngram_heads_vocab_sizes'], W[e + '.ngram_heads_offsets']
        hist = self.ctx + [tok]                                   # previous n-1 ids (EOS-padded) + this one
        # shifted[s]: the token s back in the same segment (a segment restarts after an EOS), else EOS
        sh = [tok]
        for s in range(1, n):
            ok = len(hist) - 1 - s >= 0 and all(t != EOS for t in hist[len(hist) - 1 - s:len(hist) - 1])
            sh.append(hist[len(hist) - 1 - s] if ok else EOS)
        self.ctx = hist[1:]
        hpn = cfg['heads_per_ngram']
        ids = []
        for ng in range(2, n + 1):
            mixed = wrap64(sh[0] * mult[0])
            for j in range(1, ng):
                mixed = wrap64(mixed ^ wrap64(sh[j] * mult[j]))
            for h in range(hpn):
                hi = (ng - 2) * hpn + h
                ids.append(int(mixed % int(sizes[hi])) + int(offs[hi]))   # Python % = floor mod (torch.remainder)
        emb = np.concatenate([W[e + '.ngram_embedding.weight'][i] for i in ids])
        key = rms(lin(p + '.key_proj.weight', emb), W[p + '.norm_key.weight'], group=H).reshape(HC, H)
        val = lin(p + '.value_proj.weight', emb)
        qn = rms(hyper, W[p + '.norm_query.weight'], group=H).reshape(HC, H)
        gate = (key * qn).sum(-1) / np.sqrt(H)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = (sigmoid(gate)[:, None] * val[None]).reshape(-1)
        gvn = rms(gv, W[p + '.norm_conv.weight'], group=H)
        K, dil = cfg['ple_conv_kernel_size'], n
        self.ple_hist.append(gvn)
        cw = W[p + '.conv1d.weight'][:, 0, :]
        conv = np.zeros_like(gv)
        for j in range(K):                                        # out[t] = sum_j w[j] * x[t - (K-1-j)*dil]
            back = (K - 1 - j) * dil
            if len(self.ple_hist) - 1 - back >= 0:
                conv += cw[:, j] * self.ple_hist[len(self.ple_hist) - 1 - back]
        return gv + silu(conv)

    # -- MoE
    def moe(self, x):
        p = self.p + '.mlp'
        logits = lin(p + '.gate.weight', x)
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        top = np.argsort(-pr, kind='stable')[:cfg['num_experts_per_tok']]
        wts = pr[top] / pr[top].sum() if cfg['norm_topk_prob'] else pr[top]
        I = cfg['moe_intermediate_size']
        out = np.zeros(H)
        for e, w in zip(top, wts):
            gu = W[p + '.experts.gate_up_proj'][e] @ x
            out += w * (W[p + '.experts.down_proj'][e] @ (silu(gu[:I]) * gu[I:]))
        sh = lin(p + '.shared_expert.down_proj.weight',
                 silu(lin(p + '.shared_expert.gate_proj.weight', x)) * lin(p + '.shared_expert.up_proj.weight', x))
        return out + sigmoid(lin(p + '.shared_expert_gate.weight', x)[0]) * sh

    def forward(self, hyper, tok, pos):
        if (self.i + 1) in cfg['ple_layer_ids']:
            hyper = hyper + self.ple(hyper, tok)
        x, inj = gated_residual(self.p + '.attn_hyper_connection', hyper)
        y = self.deltanet(x) if self.kind == 'linear_attention' else self.attention(x, pos)
        hyper = hyper + (inj[:, None] * y[None]).reshape(-1)
        x, inj = gated_residual(self.p + '.mlp_hyper_connection', hyper)
        y = self.moe(x)
        return hyper + (inj[:, None] * y[None]).reshape(-1)


layers = [Layer(i) for i in range(cfg['num_hidden_layers'])]


def step(tok, pos):
    hyper = np.tile(W['model.embed_tokens.weight'][tok], HC)
    for L in layers:
        hyper = L.forward(hyper, tok, pos)
    return W['lm_head.weight'] @ gated_residual('model.hyper_connection_mixer', hyper, combine=False)


gold = json.load(open(os.path.join(D, 'golden.json')))
prompt = gold['prompt']
P = np.array(gold['prompt_logits'])
out = np.stack([step(t, i) for i, t in enumerate(prompt)])
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
print(f'prompt ({len(prompt)} tokens): logits relL2 {rel(out, P):.2e}, max abs {np.abs(out - P).max():.2e}, '
      f'argmax same {int((out.argmax(-1) == P.argmax(-1)).sum())}/{len(prompt)}')
nxt, worst, same = int(out[-1].argmax()), 0.0, 0
for i, (want_tok, want) in enumerate(zip(gold['greedy'], gold['step_logits'])):
    same += nxt == want_tok
    lg = step(want_tok, len(prompt) + i)
    worst = max(worst, rel(lg, np.array(want)))
    nxt = int(lg.argmax())
print(f'decode: greedy tokens {same}/{len(gold["greedy"])} identical, step logits worst relL2 {worst:.2e}')
ok = rel(out, P) < 1e-4 and worst < 1e-4 and same == len(gold['greedy'])
print('REFERENCE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
