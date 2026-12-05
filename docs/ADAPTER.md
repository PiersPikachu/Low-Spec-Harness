# Adding a model type with an architecture file

A model whose layers are made of blocks the harness already knows does not need new code. It needs an
**architecture file**: a JSON description of its forward pass, in `architectures/`. The packer stores the file in
the vault, and the **graph engine** (`crates/cube-engine/src/graph.rs`) runs it on the CPU. That engine streams
weights from the vault like the other engines and supports rollback (SETPOS), but not saved prompt caches yet.
A file is trusted once it passes the **parity gate** against transformers.

```
cube pack <hf_checkpoint> <vault> --arch architectures/llama.json
python tools/adapter/check_arch.py <cube> <model_type> <arch.json> <work_dir>   # the gate (needs transformers + torch)
```

## The file

```json
{ "name": "qwen3", "model_types": ["qwen3"],
  "vars": { "H": "hidden_size", "NKV": "num_key_value_heads ?? NH", "THETA": "rope_parameters.rope_theta ?? rope_theta ?? 10000" },
  "tensors": { "embed": "model.embed_tokens.weight", "head": "lm_head.weight", "layer": "model.layers.{l}.", "tie": "tie_word_embeddings ?? false" },
  "embed_scale": "1", "head_softcap": "0", "head_scale": "1",
  "ignore": ["model.visual."],
  "layer": [ ops ], "final": [ ops ] }
```

- **`vars`:** evaluated in order over the model's config.json (its `text_config` if it has one). The packer needs
  `H L NH V`, and uses `NKV HD I EPS THETA` when they are given.
- **Expressions:** numbers, `'strings'`, config keys (`rope_parameters.rope_theta`, `layer_types[l]`, `l` = the layer),
  `+ - * / % ^`, comparisons, `&& || !`, `c ? a : b`, `a ?? b` (b when a is missing), and the functions
  `sqrt min max abs int len`. `bf16(x)` gives x as bfloat16 holds it: Gemma multiplies its embedding by `sqrt(H)` in
  bf16.
- **Ops:** each op reads and writes named buffers for the current tokens; `h` is the residual stream.
  - **Tensor names** in an op are relative to the layer prefix. A leading `/` makes it a full name; a trailing `?`
    makes it optional (biases).
  - **Skipping:** `when` skips an op on layers where it is false.

| op | fields |
|---|---|
| `norm` | x, out, w, b?, eps, kind `rms`/`layer`, plus1 (weight is 1 + w); normalizes groups of len(w) values, so a head-sized weight gives per-head norms |
| `linear` | x, out, w, b? |
| `split` | x, out: [names], sizes: [exprs] |
| `rope` | x, head_dim, rot (default head_dim), theta, style `half`/`interleaved`, scaling `default`/`linear`/`llama3` (+ factor, low_freq_factor, high_freq_factor, original_max_position_embeddings) |
| `attention` | q, k, v, out, heads, kv_heads, head_dim, scale (default head_dim^-0.5), softcap, window (0 = none; a window of W keeps the last W positions) |
| `act` | x, out, fn `silu`/`gelu`/`gelu_tanh`/`relu`/`sigmoid`/`identity` |
| `mul`, `add` | a, b, out |
| `scale` | x, by, out |
| `copy` | x, out |

**When the packer stops:** if the checkpoint has tensors that no op uses, or the ops need tensors the checkpoint
lacks. It lists both: those are the blocks the file is missing. Tensors left out on purpose (vision towers) go in
`ignore`.

## The gate

- **`tools/adapter/gate.py MODEL_TYPE OUT`:**
  - **Model:** builds the model type's default config (or `--from` a real config.json), shrunk to 4 layers, width 64
    and a sliding window of 8. Weights are random and bf16-representable, norms and biases included.
  - **Golden:** transformers' float32 logits for a 40-token prompt, plus a 16-token greedy continuation decoded with
    the cache.
  - **Self-check:** the saved checkpoint must reload to the same logits.
- **`tools/adapter/check_arch.py`:** runs that, then `cube pack --arch`, then `verify-source`, then
  `tools/adapter/parity.py`. Parity is the prompt in one pass, token by token, decode, and after SETPOS. It passes at
  relL2 < 2e-4 with greedy identical.
- **`tools/adapter/compare_vaults.py`:** an architecture-file vault against the native vault of the same checkpoint,
  with no transformers needed (`scripts\checks\adapter_check.bat`).

## Checked (container, transformers 5.26)

| Model type | File | Gate (worst logits relL2) | Greedy |
|---|---|---|---|
| llama | llama.json | 1.0e-6 | 16/16 |
| mistral (sliding window) | llama.json | 9.5e-7 | 16/16 |
| qwen2 (q/k/v biases) | llama.json | 1.2e-6 | 16/16 |
| qwen3 (q/k head norms) | qwen3.json | 1.2e-6 | 16/16 |
| gemma2 (sandwich 1+w norms, embed scale, soft-caps, windows, GELU-tanh, tied) | gemma2.json | 2.3e-6 | 16/16 |
| llama with llama3 / linear rope scaling | llama.json | 6.5e-7 / 8.4e-7 | — |

**Negative controls** (the same gates with one part of the file wrong) all **FAIL**:

| Part removed | relL2 |
|---|---|
| Mistral's window | 1.46 |
| Gemma's 1+w | 0.97 |
| Gemma's attention soft-cap | 1.0e-2 |
| Gemma's final soft-cap | 6.0e-3 |
| Gemma's embedding scale | 1.34 |
| Llama's rotary on k | 0.44 |
| The rope scaling | 0.33 |

**Real weights** (transformers float32, 12-token greedy continuation):

| Model | Graph engine | Native engine | Greedy |
|---|---|---|---|
| SmolLM2-135M | 1.5e-5 | 2.5e-5 | 12/12 |
| Qwen3-0.6B | 4.0e-6 | 4.9e-6 | 12/12 |
| Llama-3.2-1B (llama3 rope) | 4.9e-6 | — | 12/12 |

SmolLM2 graph vault against its native vault: 6.6e-6, greedy 24/24.

Two mistakes were caught on the way:
- **Golden:** the first golden logits came from a model whose rotary frequencies `.to(bfloat16)` had rounded. The
  gate now saves only after computing them, then checks the reload.
- **Older configs:** llama.json first read only `rope_parameters`, so Llama-3.2's `rope_scaling` was missed
  (relL2 6e-3, greedy still 12/12). The files now read both.

## Not yet (adapter phase A2)

MoE and shared experts, LayerNorm models with parallel residuals (GPT-NeoX, Phi-2, Cohere), fused projections, YaRN
and dynamic rope, attention sinks, GPU paths, and saved prompt caches.
