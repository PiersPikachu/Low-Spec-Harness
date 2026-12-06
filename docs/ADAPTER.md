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
  "embed_scale": "1", "head_softcap": "0", "head_scale": "1",   // tensors.head_bias: an output-layer bias
  "ignore": ["model.visual."],
  "layer": [ ops ], "final": [ ops ] }
```

- **`vars`:** evaluated in order over the model's config.json (its `text_config` if it has one). The packer needs
  `H L NH V`, and uses `NKV HD I EPS THETA` when they are given.
- **Expressions:** numbers, `'strings'`, config keys (`rope_parameters.rope_theta`, `layer_types[l]`,
  `rope_parameters[layer_types[l]].rope_theta`, `l` = the layer), `+ - * / % ^`, comparisons, `&& || !`,
  `c ? a : b`, `a ?? b` (b when a is missing), and the functions `sqrt min max abs int len`, `has(list, x)`.
  `bf16(x)` gives x as bfloat16 holds it: Gemma multiplies its embedding by `sqrt(H)` in bf16.
- **Choice fields** (`kind`, `style`, `fn`, `act`, `score`, `scaling`) may be a bare word (`"style": "interleaved"`)
  or an expression giving one (`"fn": "hidden_act ?? 'silu'"`).
- **Ops:** each op reads and writes named buffers for the current tokens; `h` is the residual stream.
  - **Tensor names** in an op are relative to the layer prefix. A leading `/` makes it a full name; a trailing `?`
    makes it optional (biases).
  - **Skipping:** `when` skips an op on layers where it is false.

| op | fields |
|---|---|
| `norm` | x, out, w, b?, eps, kind `rms`/`layer`, plus1 (weight is 1 + w); normalizes groups of len(w) values, so a head-sized weight gives per-head norms |
| `linear` | x, out, w, b? |
| `split` | x, out: [names], sizes: [exprs], groups (default 1: the token's values are `groups` blocks of [part 0, part 1, ...], as GPT-NeoX's per-head fused qkv) |
| `rope` | x, head_dim, rot (default head_dim), theta, style `half`/`interleaved`, scaling `default`/`linear`/`llama3`/`yarn` (+ factor, low_freq_factor, high_freq_factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor, mscale, mscale_all_dim) |
| `attention` | q, k, v, out, heads, kv_heads, head_dim, scale (default head_dim^-0.5), softcap, window (0 = none; a window of W keeps the last W positions) |
| `act` | x, out, fn `silu`/`gelu`/`gelu_tanh`/`relu`/`sigmoid`/`identity` |
| `mul`, `add` | a, b, out; b may hold fewer values per token than a (dividing it): repeated, e.g. a 1-value gate |
| `moe` | x, out, router (+ router_b?), experts, top_k, score `softmax`/`sigmoid`, norm_topk, act, route_scale; experts as `gate`/`up`/`down` names with `{e}`, or fused `gate_up` [E, 2I, H] + `down` [E, H, I]. Experts go to their own streams and the RAM expert cache. |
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

Every row is `check_arch`'s gate: a tiny random model, pack, verify-source (0 mismatches), and parity in one pass,
token by token, decode and after SETPOS, with greedy 16/16. The worst logits relL2 is shown.

| Model type | File | relL2 | What it exercises |
|---|---|---|---|
| llama | llama.json | 1.0e-6 | base; also llama3, linear, YaRN rope scaling (6.5e-7, 8.4e-7, 5.8e-7) |
| mistral | llama.json | 9.5e-7 | sliding window |
| qwen2 | llama.json | 1.2e-6 | q/k/v biases |
| qwen3 | qwen3.json | 1.2e-6 | q/k head norms |
| gemma2 | gemma2.json | 2.3e-6 | sandwich (1+w) norms, bf16 embed scale, soft-caps, windows, GELU-tanh, tied |
| gemma3_text | gemma3.json | 9.3e-7 | (1+w) q/k head norms, per-layer-type rotary bases |
| phi3 | phi3.json | 1.4e-6 | fused qkv and gate_up (split) |
| olmo2 | olmo2.json | 6.5e-7 | post-norms only, full-width q/k norms |
| granite | granite.json | 7.7e-7 | embedding / attention / residual / logit multipliers (set to non-default values) |
| gpt_neox | gpt_neox.json | 3.8e-7 / 3.7e-7 | LayerNorm + bias, per-head fused qkv, partial rotary, parallel / sequential residual |
| stablelm | stablelm.json | 3.7e-7 / 4.8e-7 | LayerNorm + bias, partial rotary; sequential / parallel with qkv biases |
| phi | phi.json | 3.5e-7 | shared norm, parallel residual, biases, GELU-new, output bias |
| cohere | cohere.json | 1.2e-6 | LayerNorm without bias, interleaved rotary, logit scale |
| smollm3 | smollm3.json | 8.5e-7 | rotary off on some layers |
| qwen2_moe | qwen2_moe.json | 5.2e-7 / 4.7e-7 | experts + sigmoid-gated shared expert; all sparse / dense every 2nd layer |
| qwen3_moe | qwen3_moe.json | 4.6e-7 / 1.7e-6 | experts; mlp_only_layers + renormalized top-k |
| mixtral | mixtral.json | 1.1e-6 | w1/w3/w2 experts, renormalized top-2, sliding window |
| olmoe | olmoe.json | 8.7e-7 | experts, top-k not renormalized |
| granitemoe | granitemoe.json | 3.1e-6 / 7.7e-7 | fused [E, 2I, H] experts, multipliers |

**Negative controls** (one part of a file wrong) all **FAIL**:

| Part wrong | relL2 |
|---|---|
| Mistral's window | 1.46 |
| Gemma2's 1+w | 0.97 |
| Gemma2's attention soft-cap | 1.0e-2 |
| Gemma2's final soft-cap | 6.0e-3 |
| Gemma2's embedding scale | 1.34 |
| Llama's rotary on k | 0.44 |
| Rope scaling (llama3 / linear) | 0.33 |
| YaRN off | 0.49 |
| Mixtral not renormalized | 0.74 |
| OLMoE renormalized | 0.42 |
| Qwen2-MoE shared-expert gate | 0.22 |
| Cohere half-style rotary | 0.23 |
| Gemma3 one rotary base | 0.21 |
| SmolLM3 rotary on every layer | 3.7e-2 |
| Granite residual multiplier | 0.87 |
| GPT-NeoX parallel ↔ sequential | 0.34 |

- **GPT-NeoX's qkv split as one block:** the engine stops.
- **Phi without its output bias:** the packer refuses, listing `lm_head.bias` as unused.

**Default values can hide a block.** The first Granite gate passed even without its residual multiplier, because the
default config has every multiplier at 1. Gates for blocks that a default config switches off now set non-default
values:
- **Granite:** its multipliers.
- **Qwen-MoE:** dense layers.
- **GPT-NeoX / StableLM:** the other residual mode, and StableLM's qkv biases.

Two mistakes were caught on the way:
- **Golden:** the first golden logits came from a model whose rotary frequencies `.to(bfloat16)` had rounded. The
  gate now saves only after computing them, then checks the reload.
- **Older configs:** llama.json first read only `rope_parameters`, so Llama-3.2's `rope_scaling` was missed
  (relL2 6e-3, greedy still 12/12). The files now read both.

## Sliding-window attention

An `attention` op's `window` (0 = none) limits each token to the last `window` positions. Which layers slide follows
transformers: `layer_types` when config.json has it, otherwise each family's own rule, written in its file:

| File | Without `layer_types` |
|---|---|
| llama.json | Mistral (no `use_sliding_window` key): every layer; Qwen2 with `use_sliding_window`: layers >= `max_window_layers`; Llama: none |
| qwen3.json | `use_sliding_window`: layers >= `max_window_layers` |
| qwen2_moe.json | `use_sliding_window`: even layers < `max_window_layers` |
| qwen3_moe.json | `use_sliding_window`: every layer |
| smollm3.json | `use_sliding_window`: layers without rotary (`no_rope_layers`, else every `no_rope_layer_interval`-th) |
| gemma2 / gemma3, mixtral, phi3 | `layer_types` / every layer |

The previous single rule (every layer unless `use_sliding_window` is false) was wrong for the first four with
`use_sliding_window` on and no `layer_types`: relL2 0.33-1.7 against transformers. A Qwen / Llama config with
`use_sliding_window: true` now goes to the architecture files (the built-in engines have no sliding window).

**KV memory:** a sliding layer keeps window + `Options::kv_margin` positions (1024; `NVME_KV_MARGIN`) in a ring instead of
the whole context, so an all-sliding model's KV stops growing past that; rolling back is allowed up to the margin. A
prompt batch is attended in chunks of at most margin + 1 tokens on a ring, so no position a token still needs is
overwritten. `Vault::open` works out each layer's window from the file and config (`GraphMeta::attn`), so the memory
plan (`hw::kv_bytes`) counts the same as the engine holds (checked on the gate vaults at 2048 and 32768 positions).

Checked: bit-identical to the full-context build on gemma2 / gemma3 / mistral / mixtral / phi3 gate vaults with margins
0, 1, 3 and 1024 (without the chunking, margins 0 and 3 differ: the control); `tools/adapter/swa_check.py`
(`scripts\checks\swa_check.bat`): the `use_sliding_window` variants with and without `layer_types`, and the ring
(window + 24 of 256 positions) against transformers.

## In the app and the command line (A3)

- **Where files live:** `architectures\` (shipped) and `data\architectures\` (yours, searched first).
- **Models tab, unsupported model type:**
  - A local checkpoint whose type has no built-in engine but has a file shows as "architecture file X, gate PASS / not run".
  - **Adapter report** lists what the file does not cover: tensors no op uses (the missing blocks) and tensors the ops
    need.
  - **Parity gate** runs the gate with that checkpoint's own config settings (in the `.venv`).
  - **Compress selected** packs with the file and checks the vault; the Chat tab then runs it.
- **Models tab, search and install:** the assessment of a Hugging Face repo accepts such types as well ("architecture
  file X runs it on the CPU graph engine").
- **Command line:**
  - `cube adapt <checkpoint> [--gate] [--pack VAULT]`: the report, the gate with its config, packing.
  - `cube adapt-list`: the files and their gate results.
  - `cube adapt-gate [model_type]`: the gate for every file, default configs.
  - `cube compress <checkpoint> <dir>`: what the Models tab's Compress does.
- **Gate results** are kept in `data\adapter_gates.json` per file content, so an edited file needs a new gate.
  - **ERROR:** transformers could not build a reference model. That says nothing about the file.
- **Windows Python environment:** `scripts\adapter\venv_setup.bat` makes `.venv` in the harness folder: torch (CPU)
  and transformers 5.26.0, about 1 GB. `scripts\checks\adapter_gates.bat` runs every gate.

Checked in the container:
- **CLI gates:** `cube adapt-gate` passes all 19 model types in 97 s.
- **`cube adapt`:**
  - Reports a built-in engine for qwen3.
  - Reports "no architecture file" for falcon.
  - Lists the 24 q/k LayerNorm tensors of a StableLM with `qk_layernorm` as the missing block, and `cube compress`
    refuses that checkpoint.
- **Real model:** OLMo-2-0425-1B-Instruct (olmo2, no built-in engine) is reported covered and packs (2.97 → 1.99 GB).
  Its first 4 layers of real weights match transformers float32 at relL2 3.6e-6, greedy 12/12. The whole model in
  float32 does not fit the container's 7 GB RAM.

## Not yet

- **Blocks:** longrope and dynamic rope, attention sinks, MLA (DeepSeek), linear-attention / state-space layers
  (those need code, as Qwen4 did), StableLM / Cohere q-k LayerNorms.
- **Engine:** GPU paths, saved prompt caches.
- **App:** an editor for architecture files. Today you write the JSON by hand; the report says what is missing.
