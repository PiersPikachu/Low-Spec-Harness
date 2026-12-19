# Qwen4-35B-A3B as an MLX affine release (MLXA)

mlx-lm releases (unsloth / lmstudio-community `Qwen4-35B-A3B-MLX-4bit`) store a quantized matrix `X` as three tensors:
`X.weight` (U32 codes), `X.scales`, `X.biases` (BF16, one per group of 64). Value = `scale * q + bias` (f32).
`cube pack` keeps those bytes unchanged in an `MLXA` blob, so a vault is exact to the release (`verify-source`
compares every blob byte for byte). It is not exact to the bf16 model: the release itself is quantized.

## Blob
`"MLXA", u8 bits, u8 log2(group), u16 0, u32 rows, u32 cols`, then `codes [rows][cols*bits/8]`,
`scales [rows][cols/group] bf16`, `biases [rows][cols/group] bf16`.
Codes are an LSB-first bit stream per row for every width 2..8 (MLX packs 2/4/8 bits into u32 words and 3/5/6 bits into
3- or 5-byte packs; as bytes these are the same stream). Checked on unsloth's 5-bit expert `down_proj` (layers 0 and 17,
expert 0) against the bf16 release: LSB-first 4.2 % relative error (5-bit), MSB-first 169 %.

## Two MLX layouts
- **mlx-lm** (unsloth `Qwen4-35B-A3B-MLX-4bit` before 2026-12-07): mlx-lm's text port (`mlx_lm/models/qwen4_exp`, checked at
  ba37bdb) saves its own sanitized layout. Prefix `model.`, head `lm_head`; RMSNorm weights of the `1 + w` kind are
  stored **folded** as `1 + w` (bf16); each `block_inject_weight` is merged into its `input_mix_weight_down` as the last
  `hc_count` rows (260 = 256 + 4); the n-gram table is **one table per head**, `ngram_embedding.{h}` with the head's
  prime vocab size as rows (10000019 ... 10000339); the int64 hash constants are dropped (rebuilt from the config,
  `seed` 1234 when the config has none). Measured on the release: norm means +0.85 to +3.37 (folded), all 16 head row
  counts = the rebuilt sizes.
- **mlx-vlm** (unsloth `Qwen4-35B-A3B-MLX-4bit` since 2026-12-07, hub commit 91a0055 "Support MLX-VLM, OMLX, Unsloth";
  `tools/qwen4/fixture_mlx`): prefix `language_model.model.`, `ngram_embedding.shards.N` row shards, the
  int64 constants kept, norms as `w`, block inject separate. mlx-lm folds on load exactly for this layout and HF's.
  Measured on the hub (byte ranges, 2026-12-12): 128 `shards.N`, `mtp.*` and `vision_tower.*` in their own files, the
  int64 buffers equal to the rebuilt constants (`cargo test -p cube-pack ngram`), norms exactly 1.000 below the
  mlx-lm revision's (q_norm mean +0.297 vs +1.297, norm_conv -0.147 vs +0.853; `linear_attn.norm` 0.951 in both).

`cube download` checks every file against the hub (sha256 for LFS files, the git blob id for the rest) and resumes
only a partial file of the same revision (`.cube_download.json` in the download folder). Before this, it resumed any
shorter local file: over a copy of the older revision that produced files with old bytes followed by the new tail
(config.json "trailing characters", shards 4-6 of the release mixed). Files of 64 MB or more come over 8 ranged
connections at once (`CUBE_DL_CONN`, 1-32): on 2026-12-12 evening the hub gave one connection 0.75-8 MB/s and 8
connections 18.6 MB/s. Each range's progress is saved every 5 s, so a stopped download continues every range; a
folder whose download is not finished (`"complete": false`) is refused by pack and by the app's compress step.

The packer tells them apart like mlx-lm does: an MLX release with no `model.language_model.` key and no
`language_model.` + `ngram_embedding.shards.` key was saved folded (`qwen4.norm_folded` in the vault).

## What the packer maps
| MLX release | vault |
|---|---|
| `language_model.model.*` / `model.*`, head `language_model.lm_head` / `lm_head` | prefix as found, head found one level up |
| `mlp.switch_mlp.{gate,up,down}_proj` [E, rows, cols] | one expert stream per expert, [gate, up, down] MLXA slices |
| `ngram_embedding.shards.N` | n-gram table streams, MLXA blocks of `block_rows` rows |
| `ngram_embedding.{h}` (mlx-lm, one per head) | stream h; offsets become h*S (S = largest head), so `id / S` picks the stream |
| int64 `layer_multipliers` / `ngram_heads_vocab_sizes` / `ngram_heads_offsets` | rebuilt from the config; checked against the checkpoint's when present |
| `input_mix_weight_down` with `hc_lowrank + hc_count` rows, no `block_inject_weight` (mlx-lm) | rows 0..rank under its name, the last hc_count rows as `block_inject_weight` (`alias_of` = the source) |
| folded norms (mlx-lm) | resident as stored; `norm_folded` makes the engine scale by `w`, not `1 + w` |
| `X.scales` / `X.biases` | consumed with `X.weight` |
| `mtp.*`, `vision_tower.*` | not packed (like the bf16 release's MTP / vision) |
| conv1d [C, K, 1] (channels last) | resident; same memory order as [C, 1, K] |
| unquantized matrices (router `mlp.gate`, odd widths) | huff4, lossless |
Group size and bits: the config's `quantization` block (per-module overrides, keys with or without `language_model.`);
bits are recomputed from the shapes and must agree. **Correction (2026-12-12):** an earlier version of this page said
the unsloth release's RMSNorm weights are zero-centred and the engine's `(1 + w)` applies unchanged. That was wrong: the
release was saved by mlx-lm, which folds them to `1 + w`. Packing them as `w` gives relL2 1.09 / greedy 0 of 24 on the
fixture (negative control below).

## Engine
`Mat::Mlx`: AVX2 + FMA + BMI2 kernel. `pdep` spreads 8 codes of any width into 8 bytes, then per 8 weights `w = s*q + z`
and `acc += w*x`. Embedding rows and n-gram table rows dequantize single rows. VRAM tiers: not yet (the GPU kernels
decode huff4 / rans4); `--gpu` on an MLXA vault says so and keeps everything on the CPU.

## Checks (scripts\checks\qwen4_mlx_check.bat)
mlx-lm fixture `tools\qwen4\fixture_mlxlm` (make_mlxlm.py from fixture_mlx: the same codes rearranged as mlx-lm saves
them, norms folded in bf16; golden from ref_gen.py on the reference with folded norms). Cloud run 2026-12-12: pack logs
the rebuilt constants, 16 split mix-downs and the folded norms; verify-source 383 tensors 0 mismatches; parity PASS in
RAM and streamed (worst relL2 6.2e-6, greedy 24/24). Negative controls: the build before this fix stops on it with
"layer 1 is a PLE layer ... but has no n-gram table" (the error the real release gave); the same layout with unfolded
norms fails parity (relL2 1.09, greedy 0/24). The bf16 fixture and fixture_mlx still pass (0 mismatches, PARITY PASS);
the bf16 fixture's int64 buffers equal the rebuilt constants (`cargo test -p cube-pack ngram`).

Tiny fixture `tools\qwen4\fixture_mlx` (make_mlx.py from `fixture`; widths 3/4/5/6/8), reference `ref_gen.py` (ref_numpy,
float64, on the dequantized weights). Cloud run (Linux, 2 vCPU): verify-source 386 tensors 0 mismatches; parity PASS in
RAM and streamed (worst logits relL2 9.1e-6, greedy 24/24); converter sanity: without quantization the fixture gives
transformers' logits (relL2 4.6e-6, greedy 24/24).
mlxbench (2 threads, cloud): MLXA 4-bit 0.08-0.10 ns/weight, 5-bit 0.09-0.11, 8-bit 0.08-0.12; huff4 bf16 0.57-0.60.
