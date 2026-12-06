# Qwen4-MoE text model: forward spec for cube-harness

Source of truth: Hugging Face transformers 5.26.0, `models/qwen4_moe` (text path). Vision tower and MTP heads are ignored.
Checked by `tools/qwen4/ref_numpy.py`. That is an independent, token-by-token float64 implementation of this spec. On the tiny random model from `tools/qwen4/make_tiny.py`, it matches transformers:
- **Prompt (37 tokens):** logits relL2 4.6e-6. Argmax agrees 37/37.
- **Cached decode:** 24/24 greedy tokens identical. Worst step relL2 6.1e-6.
- **Negative controls:** with full attention in place of QSA selection, or with PLE removed, the reference **FAILS**. So both paths are really exercised.

Notation: H = hidden_size, C = hc_count (4). All norms are **Qwen4 RMSNorm: `x / sqrt(mean(x²) + eps) * (1 + w)`** (zero-centred weight), except the DeltaNet output norm (see below).

## Per token, top level

```
hyper = repeat(embed[tok], C)                      # C streams of H, flattened (C*H)
for each layer i:
    if (i+1) in ple_layer_ids: hyper += PLE_i(hyper, tok)          # 1-based ids!
    x, inj = GatedResidual(attn_hyper_connection, hyper)
    y = DeltaNet(x) if layer_types[i] == "linear_attention" else QSA(x, pos)
    hyper += inj[:,None] * y[None]                 # each stream gets its own scale
    x, inj = GatedResidual(mlp_hyper_connection, hyper)
    hyper += inj[:,None] * MoE(x)[None]
logits = lm_head @ GatedResidual(model.hyper_connection_mixer, hyper).mixed   # no final norm, no inject
```

## GatedResidual (hyper-connections)

```
n     = RMSNorm per group of H (hc_norm.weight has C*H entries)
mix   = sigmoid(up @ silu(down @ n / C))           # down: (r, C*H), up: (C*H, r), r = hc_lowrank
mixed = mean over the C streams of (mix * n)       # → H
inj   = 2 * sigmoid(block_inject @ n / C)          # → C  (block_inject: (C, C*H))
```

## DeltaNet (Gated DeltaNet, linear_attention layers)

Tensors are `linear_attn.*`. nk/nv = linear_num_key/value_heads; dk/dv = head dims; K = linear_conv_kernel_dim.

1. `qkv = in_proj_qkv @ x` → [q (nk·dk) | k (nk·dk) | v (nv·dv)].
2. **Causal depthwise conv** over time: `out[t] = Σ_j w[c,0,j] · qkv[t-K+1+j]`, with zero history at start. Then silu. State = last K−1 pre-conv inputs.
3. `z = in_proj_z @ x` (nv·dv). `β = sigmoid(in_proj_b @ x)` (nv).
4. `g = −exp(A_log) · softplus(in_proj_a @ x + dt_bias)` (nv).
5. q, k: repeat each key head nv/nk times (head h uses key head h // (nv/nk)). L2-normalise with `x / sqrt(Σx² + 1e-6)`, then q ×= dk^−½.
6. **Recurrence**, per value head, S ∈ ℝ^{dk×dv}, zero at start:
   - `S ← S·exp(g)`
   - `δ = (v − kᵀS)·β`
   - `S ← S + k δᵀ`
   - `o = qᵀS`
7. **Output norm (RMSNormGated):** `o / sqrt(mean(o²)+eps) · w · act(z)`. Here the weight is used **as is**, not 1+w. It is applied per head of dv. **act = `output_gate_type` if set, else `hidden_act`**: it is **sigmoid in the released model** and silu by default. The attention output gate is always a sigmoid.
8. `out_proj @ o`.

The chunked prefill form in transformers is the same maths. The reference uses only the recurrence and matches the cached decode to 6e-6.

## QSA attention (indexed_attention layers)

Tensors are `self_attn.*`. nh heads, nkv KV heads, D = head_dim, rope on the first `D·partial_rotary_factor` dims.

- **Query and gate:** `q_proj @ x` → per head [q (D) | gate (D)]. q = rope(RMSNorm(q, q_norm)).
- **Key and value:** k = rope(RMSNorm(k_proj@x, k_norm)), v = v_proj@x.
- **Rotary:** rotate_half on the rotary dims only; inv_freq = θ^(−2i/rot). Text tokens use the same position on all M-RoPE axes, so this is plain RoPE.
- **Attention:** softmax(q·k / √D) over the **selected** positions only. Head h uses KV head h // (nh/nkv).
- **Output:** `o_proj @ (attn_out · sigmoid(gate))`.

**Indexer (selection), per query at position p:**
- `qk = index_qk_proj @ x` → [q: n_i heads × d_i | k: one head × d_i]. q = rope(RMSNorm(q, q_layernorm), p).
- Raw indexer keys are kept per token. A group is R = indexer_compress_ratio consecutive tokens. Group g is *complete* when p ≥ gR+R−1.
- Compressed key of group g = rope(RMSNorm(mean of its R raw keys, k_layernorm), position gR).
- Score(g) = Σ_heads relu(q_h · k_g) / √d_i.
- Selected = the top min(budget/R, #complete) groups (ties go to the lower index), plus every token of the current incomplete group, which includes p itself.
- With ≤ budget/R complete groups, this **equals full causal attention**. For 35B-A3B (budget 2048, R 4) that holds up to ~2 k tokens.

## PLE (n-gram embedding, layers in ple_layer_ids, 1-based)

Tensors are `ple.*`. n = ngram_size, hpn = heads_per_ngram.

1. **Context:** shifted[s] = the token s back, if no EOS lies between it and the current token (exclusive of the current one); otherwise EOS. A segment restarts after an EOS. At the stream start, history is EOS. **EOS is the text config's `eos_token_id`** (248044 `<|endoftext|>` in the release), not generation_config's first entry (248046 `<|im_end|>`).
2. **Hash:** for each order m = 2..n, `mixed = (shifted[0]·mult[0]) xor (shifted[1]·mult[1]) xor …` up to m terms. Use **int64 wrapping multiply**, mult = `layer_multipliers`.
3. **Ids:** for each head h, `id = floor_mod(mixed, vocab_sizes[hi]) + offsets[hi]`, where hi = (m−2)·hpn + h. The id indexes `ngram_embedding` (rows of dim ple_embed_dim / ((n−1)·hpn)). Concatenate the rows → e.
4. **Key, value, gate:**
   - key = RMSNorm_per_H(key_proj @ e, norm_key) → C×H.
   - val = value_proj @ e (H).
   - qn = RMSNorm_per_H(hyper, norm_query).
   - gate_c = signed_sqrt(Σ key_c·qn_c / √H), where signed_sqrt(x) = sign(x)·sqrt(max(|x|, 1e-6)).
5. gv = sigmoid(gate_c)·val per stream (C·H). gvn = RMSNorm_per_H(gv, norm_conv).
6. **Dilated causal depthwise conv** over gvn, kernel `ple_conv_kernel_size`, **dilation n**: `conv[t] = Σ_j w[c,0,j]·gvn[t−(K−1−j)·n]`.
7. Output: `gv + silu(conv)`. State = the last (K−1)·n gvn vectors and the last n−1 token ids.

## MoE

- **Router:** `softmax(gate @ x)`. Take the top-k by probability; renormalise when norm_topk_prob.
- **Experts:** `gate_up_proj[e]` is (2I, H) = [gate | up]. Each expert computes `down_proj[e] @ (silu(gate)·up)`.
- **Shared expert:** a dense SwiGLU (gate/up/down_proj), scaled by `sigmoid(shared_expert_gate @ x)`.
- **Output:** Σ wₑ·expertₑ + shared.

## Per-token state the engine must keep

| Layer kind | State | Size per layer (35B-A3B) |
|---|---|---|
| DeltaNet | conv history (K−1)×(2·nk·dk + nv·dv) + S nv×dk×dv | 3×8192 + 32×128×128 floats ≈ 2.2 MB f32 — **constant in context** |
| QSA | K, V per token (nkv×D each) + raw indexer key (d_i) | (2·2·256 + 128) × 4 B ≈ 4.6 KB per token |
| PLE | last n−1 ids + (K−1)·n gvn vectors (C·H) | tiny |

At 1 M context, only the 10 QSA layers grow: ≈ 46 GB f32 KV, so contexts on the 16 GB box stay modest. 30 of 40 layers carry constant state.

## Vault layout (`cube pack`, arch `qwen4_moe`)

`cube pack <checkpoint> <vault>` detects `model_type` qwen4_moe / qwen4_exp. All matrices stay lossless. Every tensor is found by its source name in the vault's tensor table.

| Streams | Content |
|---|---|
| 0 .. L−1 | one per layer: every 2-D matrix of the layer except experts and the n-gram table, sorted by name |
| L, L+1 | embed_tokens, lm_head |
| L+2 | final hyper-connection mixer: input_mix_weight_down, input_mix_weight_up |
| `ple[i].table_stream0` .. +shards | n-gram table: one stream per checkpoint shard. Sub-blob k = rows [k·block_rows, (k+1)·block_rows) of the shard as one huffman4 matrix, so a row costs one block read. block_rows = 256. |
| `moe.expert_stream0` + l·E + e | expert (l, e): gate [I, H], up [I, H], down [H, I] (the Qwen3-MoE layout). A fused `gate_up_proj [E, 2I, H]` is split; the tensor table records `part = [e, r0, r1]`. |

- **RESI (f32, exact for bf16):** every 1-D vector and the conv kernels (DeltaNet `conv1d [C,1,K]`, PLE `conv1d`), plus the mixer's `hc_norm`.
- **`ModelMeta.qwen4`:** the int64 n-gram buffers (multipliers, head vocab sizes, offsets). Their tensor-table store is `"meta"`.
- **Not packed:** `mtp.*` and `model.visual.*`. Any other unknown tensor makes the packer stop.
- **Checks:** `cube verify-source <vault> <checkpoint>` decodes every matrix, slice, table block, resident and int64 buffer and compares it bit for bit with the source.

Tiny release-layout model (`tools/qwen4/make_release.py`):
- **Layout match:** bf16, `model.language_model.*`, 4 n-gram shards, fused experts, an MTP tensor and a vision tower. transformers reloads it to the golden logits exactly (relL2 0).
- **Pack:** 79 streams.
- **verify-source:** 386/386 tensors match (huff4 and rans4).
- **Negative control:** changing one n-gram weight, one weight of expert 6's *up* rows and one int64 offset in the source gives exactly 3 mismatches. The gate rows of that expert still match.

Released Qwen4-35B-A3B, from the hub index and safetensors headers:
- **Checkpoint:** 33 files, 113.6 GB.
- **n-gram table:** 128 shards × 1,250,028 rows × 128 dims = 160 M rows (41 GB bf16), at layer index 1. A token reads 16 rows.
- **Experts:** fused `[256, 1024, 2048]` gate_up and `[256, 2048, 512]` down per layer, 64 GB in all.
- **Layer types:** `layer_types` says `full_attention`; transformers maps that to `indexed_attention`.
- **Tokens:** `bos = eos = 248044` in the text config.

## Engine (`crates/cube-engine/src/qwen4.rs`, CPU)

`Qwen4Engine` implements the same `Backend` as the other engines, so `cube serve`, the chat session and GEN/LOGITS/SETPOS all work with it.
- **Weights:** layer streams go through `StreamStore` (pinning, read-ahead). Experts go through the RAM `ExpertCache`, in the Qwen3-MoE expert layout.
- **n-gram rows:** read block by block; the table stream headers are kept in RAM.
- **Batching:** a prompt runs as one weight pass per chunk. The DeltaNet recurrence and attention go token by token inside the pass.
- **Rollback:** DeltaNet and PLE state is constant-size, so moving the position back (SETPOS, or a chat turn that edits earlier text) restores the newest snapshot at or before the target. Snapshots are taken after each multi-token forward; 4 are kept. The tokens after the snapshot are then run again.
- **Prompt cache:** saved (`Q4KV` file) as the QSA layers' K/V/indexer keys of the prefix plus the DeltaNet and PLE state at its end. That state exists only where a forward ended, so the session runs the shared prefix as forwards of its own (`Backend::prefix_split`).
- **Prompt batch:** 1024 tokens a pass, because a pass over many prompt tokens reads nearly every expert of every layer.
- **VRAM tiers:** `cube_gpu::attach_qwen4_tiers` puts the output layer in VRAM and frees its pinned RAM for the expert cache. Experts evicted from RAM go to `GpuQwenExperts` (the Qwen3-MoE expert tier; same [gate, up, down] layout, no biases) and are computed there. Prompt caches are tagged with the tiers in use.
- **n-gram rows:** the blocks for a forward's tokens are deduplicated and read in parallel (16 at a time).
- **Not yet:** weight patches, speculative decoding.

## Chat (tokenizer-compat)

The release has a tiktoken tokenizer and a Python chat encoder, and puts a conventional `tokenizer.json` and Jinja template in `tokenizer-compat/`. The packer takes those when the top level has no `tokenizer.json`.
- **Rendering:** transformers' `{% generation %}` tags become an always-true `if`.
- **Reasoning history:** earlier assistant reasoning is handed over as `reasoning_content`, which the template keeps (`preserve_thinking`).
- **Open think block:** the prompt ends in `<think>`, so the reply is parsed as starting inside it.
- **Tool calls:** the template's XML calls `<tool_call><function=NAME><parameter=P>value</parameter></function></tool_call>` are parsed. A value is taken as JSON when it reads as a number, true/false, object or array; otherwise it stays text.
- **Checked:** the harness's rendered prompt and token ids equal `transformers.apply_chat_template` with the compat tokenizer on 5 conversations: thinking on and off, a system prompt, history with reasoning, and tools with an XML call and a tool result.
- **Known difference:** the official encoder (`encoding_qwen4.py`) tokenizes a literal `<think>` typed inside a message as text (3 tokens); a compat tokenizer turns it into the special token.

Parity: `tools/adapter/parity.py` against the fixture's transformers golden (`scripts\checks\qwen4_check.bat` on Windows).

| Check | Worst logits relL2 |
|---|---|
| Prompt in one pass | 3.2e-6 |
| Prompt token by token | 9.0e-6 |
| 24 decode steps | 6.8e-6 |
| After SETPOS back into the continuation | 4.4e-6 |

- **Greedy:** 24/24 tokens identical. The same holds with rans4, with `--batch 5`, and with streamed weights plus a 3-slot expert cache (241 misses, 0 hits: the experts really were re-read).
- **Negative controls:** PLE skipped, or full attention in place of QSA selection, gives relL2 0.8–1.5 and 0/24 greedy: **FAIL**.

## Fixed after the first real run

The first reply from the real 35B-A3B vault was word salad, although the tiny model had passed. The tiny config had left two settings at their defaults, so it hid two bugs:
- **DeltaNet gate:** the output norm used silu(z); the release sets `output_gate_type: sigmoid`.
- **n-gram EOS:** the engine took the vault's first EOS id, which comes from generation_config (`<|im_end|>`), but the hashes use the config's `<|endoftext|>`.

The fixture now sets both as the release does. The old behaviour of either one fails parity on it (relL2 0.7–1.7, greedy 0–1/24). Vaults packed before the fix record neither value, so the engine reads both from the vault's embedded config.json; that path also passes parity.

## Expert-route guesses (measurement only)

Reading the next layer's experts ahead helps only if they are known in time. `--route-probe` (chat and serve; serve
command `ROUTES`) measures guesses on decode tokens and reads nothing ahead. For layer l ≥ 1, each guess is scored
against the experts layer l's router then picks:

| Guess | Input | Time it would give to read ahead |
|---|---|---|
| early | layer l's router on the state after layer l-1's attention | layer l-1's expert reads and compute |
| late | layer l's router on the state after layer l-1 (skips layer l's attention) | layer l's attention only |
| repeat | the experts layer l used for the previous token | a whole token |
| control | layer l's router on its own input | none: this is the routing itself |

The control must be 100%: it checks the scoring and that the guess ranks experts as `moe` picks them. The exact
experts depend on layer l's attention output, so a guess made before it can be wrong; read-ahead is built only if a
guess is right every time. Tiny fixture, 40 tokens × 7 layers: early 42.5%, late 50.4%, repeat 3.2%, control 100%
(all 3 of 3 right).

Real 35B-A3B (`qwen4_routes.bat`, 48 tokens × 39 layers per prompt, prose / code):

| Guess | All 8 right | Right of 8 (mean) | All 8 in its best 16 | best 32 |
|---|---|---|---|---|
| early | 7.7% / 7.4% | 5.82 / 5.87 | 54.6% / 50.3% | 79.8% / 78.2% |
| late | 16.3% / 16.2% | 6.36 / 6.32 | 71.3% / 67.1% | 88.5% / 86.0% |
| repeat | 0.6% / 0.4% | 3.39 / 3.57 | | |
| control | 100% / 100% | 8.00 | 100% | 100% |

No guess is right every time, so nothing reads ahead.

## Expert reads and compute overlap (exact)

Changes the schedule, never which experts run or how their outputs are summed:
- **Overlap:** `ExpertCache::start_many` returns the experts held in RAM / VRAM and reads the misses on a background
  thread; `moe` computes the held experts and the shared expert meanwhile, then `finish_many` joins the reads, the
  missing experts are computed, and every output is added in the original expert order. `--no-overlap` waits first.
- **Reads:** misses in file order (as before: expert ids are sorted and stored in id order); neighbours in the file
  are one read, split afterwards (`cube info` counts neighbours); `--expert-read-threads N` reads in flight (default
  8; 1 = one after another).
- **Same choice every run:** evictions break ties by key and fresh experts enter the cache in key order (before,
  hash-map order made hit counts vary between identical runs).

Checked bit-identical against the build before it (logits printed to 9 significant digits = exact float32: prompt in
one pass, token by token, 24 greedy tokens, SETPOS and on): Qwen4 fixture with RAM / streamed / VRAM stand-in /
batch 5, Qwen3-MoE (+ device stand-in), gpt-oss with read-ahead, each with 1 / 3 / 8 reads and overlap on / off;
hit counts identical over 6 runs. Speed: `scripts\checks\qwen4_overlap.bat`. Real 35B-A3B, 24 tokens, same session:
overlap on 0.172 / 0.174 / 0.173 tok/s (8 reads, 1 read, 8 reads again), off 0.164; per token, the time not covered
by reads fell from 1.46 s to 1.13 s. 8 vs 1 reads at once: no difference beyond the run-to-run drift (0.6%).

## NVMe expert file (exact)

A tier between RAM / VRAM and the vault for MoE models whose vault sits on a slow drive (`crates/cube-engine/src/hot.rs`):
byte-for-byte copies of the experts most often read from disk, in `data/hot_experts/<vault>/` (hot.bin + hot.json).
- **Counts:** `cube chat ... --expert-use [FILE]` adds the run's uses and disk reads per expert to
  `data/expert_use/<vault>.json`. The most-used experts already sit in VRAM / RAM, so disk reads are what to rank by.
- **Build:** `cube hot-experts <vault> --gb N [--by reads|uses|auto --held FILE]` copies the best-ranked experts that fit
  (keeping 2 GB free), each checked against the vault's stream hash before writing and after reading back. `--by auto`
  picks the ranking that serves more of a held-out run's disk reads; `--cover FILE` only reports that share.
- **Use:** a chat attaches the file when it exists and every record matches the vault's stream table (a re-packed
  vault makes it stale: not used, with a note); `--no-hot` turns it off. Misses it holds are read from it while the
  rest come from the vault, and **every copy read is checked against the vault's hash**: a mismatch is read from the
  vault instead and reported. Serve: `--hot DIR`, command `HOT` -> `H <experts> <reads from it> <mismatches>`.

Checked bit-identical against the build before it (Qwen4 fixture streamed / VRAM stand-in / batch 5, Qwen3-MoE; with
1 or 8 reads at once, overlap on or off): 876 of 1733 disk reads came from the file on the fixture. With every copy in
the file corrupted, every one was caught (876 of 876), read from the vault, and the output was still identical.
Real model: `scripts\checks\qwen4_hot_setup.bat`, then `qwen4_hot_bench.bat`.

Real 35B-A3B, counts from 4 chats × 32 tokens, held-out 5th chat: ranking by disk reads served 21.1% of its reads at
3.4 GB (by uses 13.9%); `--cover` at 6 / 8 / 10 / 20 GB: 34.4 / 43.1 / 51.1 / 78.8%. Bench with the 3.4 GB file (803
experts) on a prompt no setup chat used, same session: without 0.180 / 0.174 tok/s, with 0.212 / 0.212 (+22% against
the run at matched free RAM); prompt read 146 / 143 s without, 117 / 117 s with; the file served 11 of the 53% of
expert uses that went to disk (21%, as the held-out estimate); same reply in all four. 8 GB file: 1892 experts, 91 s;
bench at 5.7-6.5 GB free: without 0.156 / 0.170 tok/s, with 0.234 / 0.247 (+45-50%); the file served 23 of the 54% that
went to disk (43%, as the held-out estimate). That bench also showed the bug below (three runs pinned 1.8-2.2 of 2.4 GB).

After the RAM-split fix below (all 2448 MB of attention pinned in every run), same bench: without 0.170 / 0.171 tok/s,
with 0.263 / 0.264 (+54%); prompt read 153 / 145 s -> 84 / 84 s; disk wait 75% -> 63% of the token time; the file served
25 of the 55% that went to disk (45%). Four more counted chats (26139 -> 75986 recorded disk reads): held-out coverage
at 8 GB 43.1% -> 46.0%; rebuilt, the bench gave without 0.176 / 0.174, with 0.268 / 0.266 (+53%): +1% over the file
from fewer counts, inside the drift of these runs, and the file's share stayed 24-25%. Same reply in every run.

20 GB file (4730 experts, held-out estimate 84.4%; 221 s to build): without 0.163 / 0.164 tok/s, with 0.395 / 0.416
(x2.4-2.5); prompt read 154 / 145 s -> 30 / 30 s; the file served 46 of the 56% that went to disk (82%); disk wait
76% -> 46-47%. The runs with the file started with 0.6-0.8 GB less free RAM (5.5 / 5.7 GB): 2282 / 2393 of 2448 MB
pinned, a 6-10 expert RAM cache with 0% hits. Same reply in all four.

**RAM split when the output layer moves to VRAM:** its RAM pin used to go to the expert cache, so with little free RAM
attention layers stayed unpinned and were read every token. Now `attach_head` hands it to `StreamStore::hold_on_device`
(layers that did not fit are pinned first) and the expert cache gets the rest (`ExpertCache::resize`); same for the
Qwen3-MoE / gpt-oss engine. Serve `RAM` -> `B <pinned> <expert cache bytes> <slots>`.

**Disk wait:** the load line's "% of the token time" summed read times, which overlap compute and each other since the
overlap change (one bench showed 113%). It now reports the time compute waited for the disk (layer streams and expert
reads: `wait_ms`, `stall_pct`).

## Not used / ignored

`mtp.*`, `model.visual.*`, the `mrope_section` vision axes, router aux loss.

## Tiny model knobs (make_tiny.py)

| Knob | Value |
|---|---|
| Layers | 8, as [GDN, GDN, GDN, QSA] × 2 |
| Width / vocab | H = 64, vocab 512 |
| Experts | 8 experts, top-3, plus shared |
| Hyper-connections | C = 4, rank 24 |
| PLE | layer 2 (1-based), n = 3, hpn = 2 |
| Indexer | budget **8** = 2 groups of 4, so sparse selection is active from token 12 on |
| Prompt | contains an EOS at index 11 |
| DeltaNet gate | `output_gate_type` sigmoid, as released |
| EOS | generation_config lists `[5, 3]`, config says 3, as in the release's `[im_end, endoftext]` vs `endoftext` |

Weights are random bf16-representable values. Zeros/ones would hide norm and gate bugs.
