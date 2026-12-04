# Storage optimizer: the mathematics

How the optimizer shrinks cube files, why every step is exact, what reading them costs,
and where token speed, RAM and VRAM really come from.

Every number here was measured on this machine on 2026-11-28 unless marked
*documented* (taken from `STEP_SPEC.md`, measured in an earlier phase). Reproduce the
measurements with `measure_math.bat` (read-only; writes `measure_math_report.json`).

## The short answer

| Quantity | Effect of the optimizer | Measured |
|---|---|---|
| Disk bytes (43 Hermes cubes) | **78.3x smaller** | 4,449,303 B -> 56,797 B |
| Text the model reads | **Identical** | 43/43 equal, every layer hash valid |
| Tokens, prefill and decode speed | **No change** | same text, so the same tokens |
| Time to load one cube in Hermes | **15% slower** (warm), **2.1x** (first load) | 2.45 ms -> 2.81 / 5.13 ms |
| Peak RAM of the first load | **2.6x higher** (was 186x; fixed in 5e, see 5.2) | 355 KB -> 915 KB |
| VRAM | **No effect** | Hermes cubes never reach the GPU |

The cube optimizer (sections 1-6) is a storage tool: it does not make the model faster
and it does not lower RAM or VRAM. Token speed is set by the weight vaults that
cube-harness-rs streams. Section 7 gives that math and what Phase 6 measured: the vault
planner, a vault move and two engine read changes took the 14B from **147.8 s to 5.79 s
per token (25.5x)**, with identical greedy tokens at every step.

---

## 1. What a cube file holds

A `cube_context_store` file (the `ccs_v1` format Hermes writes) stores a text as a list of
Unicode code points `v_0 .. v_{n-1}`, each `0 <= v_i < B_0`, with `B_0 = 1,114,112 = 0x110000`
(every possible code point). It then **packs** the list in layers. Layer `k+1` groups 4
cells of layer `k` into one integer:

    c = a*B^3 + b*B^2 + c'*B + d,    B = B_k

The layer is zero-padded to a multiple of 4 first. The file stores the current layer plus
**snapshots**, full copies of earlier layers, with their length and hash.

Measured in the 43 original files:

- 37 files are packed to depth 3; 6 are depth 0 (no packing).
- Bases: `(1114112, 1114112^4, 1114112^16)`, checked exactly.
- 148 snapshots in the 37 packed files (4 each), covering only 2 distinct depths (0 and 1).
  The other 2 per file are duplicate `batch_*` copies.
- The largest code point actually used is **64,260**.

## 2. Packing is a bijection, not compression

**Claim.** For integers `0 <= a, b, c, d < B`, the map
`(a, b, c, d) -> a*B^3 + b*B^2 + c*B + d` is a bijection onto `[0, B^4)`.

**Proof.** Every integer in `[0, B^4)` has exactly one 4-digit base-`B` representation
(division algorithm, applied 3 times). The map writes those digits, so it is one-to-one
and onto. QED.

**Consequence 1: no information is removed.** Four cells carry `4*log2(B)` bits and one
packed cell carries `log2(B^4) = 4*log2(B)` bits. Stacking does not change this: with
`B_{k+1} = B_k^4`, a depth-`k` cell is `4^k` code points in base `B_0^(4^k)`, still
`log2(B_0) = 20.087` bits per code point.

**Consequence 2: in decimal JSON it costs more, not less.** A depth-`k` cell has up to
`4^k * log10(B_0) = 4^k * 6.047` digits, so about 6 digits per code point at any depth.
At depth 0 most values are small (ASCII text) and print in 2-3 digits. Measured on the 37
packed files:

| Layer | Cells | JSON bytes | Bytes per code point |
|---|---|---|---|
| depth 0 | 87,864 | 310,282 | 3.53 |
| depth 1 | 21,979 | 474,717 | 5.40 |

Packing one level made the same text **1.53x larger** as JSON. (21,979 cells = 87,864/4
plus 52 padding cells across 37 files, at most 3 per file.)

**Consequence 3: every layer is a function of depth 0.** Layer `k` = pack applied `k` times
to depth 0 with the stored bases. Any snapshot can be recomputed exactly, so storing it
is pure redundancy. Re-packing step by step and packing from scratch give the same cells
(verified in Phase 3), which is what lets a reader rebuild every layer on demand.

**Consequence 4: the base is oversized.** Code points need `log2(64,261) = 15.97` bits;
the base spends `log2(1,114,112) = 20.09`. That is 4.1 wasted bits per code point before
any entropy coding.

## 3. The step ladder

The optimizer moves a file down a ladder of formats. Each rung removes one kind of
redundancy found in sections 1-2. Bytes are for the 43 bundled cubes.

| Rung | Form | Bytes | Redundancy removed |
|---|---|---|---|
| S0 | `ccs_v1`, as Hermes writes it | 4,449,303 | none |
| S1 | `ccs_v1_min`: minified, duplicate snapshots dropped | 1,417,917 *(documented)* | whitespace + duplicates |
| S4 | `text_cube_compact` v3 + lineage skeleton | per file | layers stored as canonical UTF-8 bytes, entropy coded |
| S5 | folder bundle `_bundle.cvb` + one stub per path | 56,797 | one shared entropy-coded stream |

Ratios: S0 -> S1 **3.14x**, S1 -> S5 **25.0x**, S0 -> S5 **78.3x** (S5 = 1.28% of S0).

**Whitespace.** Hermes writes `indent=2`, one number per line. Minifying the 44 original
files alone: 4,476,997 -> 2,221,175 B. Indentation was **50.4%** of the bytes.

**Derivable data (S1, S4, S5).** By consequence 3, only depth 0 plus the bases, lengths
and hashes is needed. S1 keeps the format Hermes reads and drops duplicate snapshots. S4
and S5 store depth 0 once, as **canonical bytes**: the UTF-8 of the code points.

**Canonical hash.** `H = sha256(utf8_surrogatepass(v_0 .. v_{n-1}))`. It depends only on
the text, so it is the same at every rung. It is the invariant every step must keep.

### 3.1 Why the S5 bundle wins (entropy)

The 43 texts are 110,751 canonical bytes. The S5 stream also carries 53,607 bytes of
lineage skeletons (bases, lengths, every layer hash: what the exact inverse needs).
Total: 164,358 bytes.

| Coding of the 110,751 text bytes | Bytes | Bits per byte |
|---|---|---|
| raw | 110,751 | 8.000 |
| order-0 entropy bound, `H_0 = 5.164` bits/byte | 71,488 | 5.164 |
| xz, one stream per file (sum of 43) | 48,780 | 3.524 |
| xz, one shared stream | 28,580 | 2.064 |

- **Beating order-0.** xz (LZMA2) codes repeated strings by reference, so it reaches 40%
  of the order-0 bound. An order-0 coder cannot go below `H_0`.
- **Sharing one stream saves 41.4%** (20,200 B). Only 1,376 B of that is the 43 xz
  containers (32 B each). The rest is the shared dictionary: text repeated *across*
  files is coded once.

**Bundle anatomy.** `_bundle.cvb` = 45,012 B: 12-byte magic + length, a 7,728-byte JSON
index (about 180 B per member, mostly hashes), and a 37,272-byte xz payload holding
texts + skeletons. Each stub is about 274 B; 43 stubs = 11,785 B. The skeletons add about
8,692 B after compression: mostly SHA-256 values, which are random and incompressible.

## 4. Why every step is exact (the gates)

A step writes nothing unless all of these hold:

1. **Canonical hash unchanged:** `H(target) = H(source)`.
2. **The real reader reads it:** Hermes `CubeContextStore` (S1, S4, S5) or the cube text
   encoder rebuilds the text and every layer hash checks.
3. **Exact inverse:** the inverse edge rebuilds the source file byte for byte
   (`sha256` equal). This uses the dropped-snapshot positions and the source JSON
   serializer saved in the target, so revert is exact, not merely equivalent.
4. **Atomic write:** backup, write to a temp file, fsync, `os.replace`, re-read and
   verify, then one manifest line.

Gate 1 alone could pass a wrong file only on a SHA-256 collision: probability `2^-256` for
a given pair, and no SHA-256 collision has ever been found. Gates 2 and 3 do not rely on
that: they compare the decoded data itself.

If a step is refused (no gain, or no reader for the target), the tool exits 2. If a gate
fails, it exits 1 and the file is left untouched.

### 4.1 Files from other writers (quarantine fix, 2026-12-03)

Three files were quarantined although their text is intact: two other programs wrote `cube_context_store`
files by rules of their own.

| Writer | File | Its rules |
|---|---|---|
| padded layers | `polykv_shared_pool.skill` (2 byte-identical copies) | every layer zero-padded to a cube (15^3 = 3,375 and 11^3 = 1,331 cells); the current layer's hash covers only its 844 packed cells |
| own lengths | `test_context_d2.skill` | base 122 (`122^4 = 221,533,456` one level up); layers 1,000 / 250 / 63 cells; `char_count` is the text length (280), not the layer length |

The reader now tries Hermes' layout first and then this one: every stored layer must be exactly the packing
of the stored layer below it followed only by zeros, every snapshot hash must cover its stored list, and the
current hash must cover the whole list or its packed cells. The text is depth 0 up to `char_count`. A file
that fits neither is still quarantined (`test_variants.py`: one changed cell in any layer is refused).
S4 and S5 targets of such a file carry a lineage `layout` (text length, layer lengths, stored lengths, how much
of the current layer its hash covers), so the inverse rebuilds the original byte for byte, and the patched
Hermes reader rebuilds each layer as that writer stored it, checks it against the original hash, then holds it
in its own convention (`char_count` = layer length) so `decompress()` and `integrity_check()` verify it.
Files in Hermes' own layout get no `layout` key: their lineage, stubs and bundles are byte-identical to before.

Everything the check writes stays in the harness folder: `scripts\checks\optimizer_quarantine_check.bat` vendors
`cube_text_encoder.py` (and the modules it imports) into `tools\storage_optimizer\vendor` once (`vendor_cte.py`),
gates on the reader in `hermes_patch\staging` (`CUBE_OPT_HERMES_CCS_DIR`; nothing is installed into Hermes), keeps
temp files and the plan in `data\optimizer`, and only reads the cubes. Run from the harness, the scripts default
to `data\optimizer` for state and to `vendor` for the encoder.

The scan never enters the state folder (plans, backups) or the planner's own trial temp folder. The harness sits
under the Hermes root, so the first run on Windows listed a trial file (`tmp...\trial.compact.skill`) as
DERIVABLE and counted it in the totals. A bundle that differs from a fresh build is now explained in the plan
(xz dictionary, members added or removed, text or lineage changed, both sizes). S1 (`ccs_v1_min`) on another
writer's file is reported as not applicable, not as a failed trial: Hermes' writer would re-pad its layers.

`cube_bundle.py` refuses a folder with no cube file it can bundle (it used to write an empty `_bundle.cvb`, 292 B, 0
members) and a first bundle that would not save bytes. `cube_translate.py` accepts `--compat any` (the Optimizer tab's
default; same readers as `cte`); the tab reported its argparse error (exit 2) as "refused by policy" - an argument
error now shows as an error.

`cube_bundle.py` refuses a folder with no cube file it can bundle (it used to write an empty `_bundle.cvb`, 292 B, 0
members) and a first bundle that would not save bytes. `cube_translate.py` accepts `--compat any` (the Optimizer tab's
default; same readers as `cte`); the tab reported its argparse error (exit 2) as "refused by policy" - an argument
error now shows as an error. In the tab's S5 table every folder has **remove** buttons: *unbundle ...* (BUNDLED: every
stub back to its original file, sha256-checked, `_bundle.cvb` moved to the backups; works on an empty bundle too) and
*hide* (takes the folder off the list, files untouched; Config `optimizer_s5_hidden`, 'show hidden' clears it).

Folders of .skill files (`bundle_folders.py`, buttons on each row of the tab's bundled-folders table): **move**
(the whole folder; at the new place every stub must rebuild its exact original and Hermes must load it, else it is
moved back), **merge into** another folder (checked in a temp folder first: no name in both, every gate passes; then
the first folder is unbundled, its cubes move, the target is bundled again), **delete** (the folder moves into
`backup\deleted\<time>__<name>`: recoverable), **as skills** (each cube's text as a harness skill
`data\skills\<name>.md`, author `storage-optimizer`, never over a skill of yours; *Remove cube skills* takes them
out again). The change log follows: an old path gets a `moved` / `deleted` record pointing at where it went, the new
path its latest record, and the audit follows each chain to where it ends. `test_folders.py` (suite 5 of
run_tests.bat) checks all of it on cubes it writes itself, plus the refusals and an audit negative control.

**Skill compressor tab** (`compress_into.py`): drop .skill files or folders (sub-folders searched; stubs skipped) on
the tab, choose a folder under `data\skill_cubes` (or any folder), Dry run / Compress. Each file is copied there and
the copy gets the smallest step every gate passes for (S4 compact when the Hermes reader reads it, else S1 minified,
else it stays as copied); then, if ticked, the folder is bundled. The originals are only read; every write is backed
up and logged. A file already in the folder (also as a compressed copy or a stub) is reported "already there"; a
bundle that is already current is left alone. In the Optimizer tab each bundled folder has a *manage* menu (move,
merge into, as harness skills, unbundle, remove from this list); *remove from this list* only hides the row (Config
`optimizer_s5_hidden`), the files stay.

A file a fresh build would add to an existing bundle counts as a new member whatever its own status. The first
case: `cubes\polykv_shared_pool.skill` (a DUPLICATE of the `compressed_skills` copy, quarantined before) makes the
`cubes` bundle 45,012 -> 46,399 B while its own 27,694 B become a stub. Stubs for another writer's files need the
reader in `hermes_patch\staging`: with a Hermes reader that has no layout support, the plan says
`GATE WILL REFUSE` and `bundle.bat apply` refuses the whole folder (all or nothing; nothing is written).

## 5. The cost of reading

Measured over the same 43 cubes, through the installed Hermes module, with the full
layered state rebuilt (`load_skill` + `decompress_all`):

| | S0 file | S5 first load (cold) | S5 next loads (warm) |
|---|---|---|---|
| median time | 2.45 ms | 5.13 ms | 2.81 ms |
| median peak Python heap | 355 KB | 915 KB (66,195 KB before 5e) | 288 KB |

Total for 43 loads: 96.8 ms (S0) vs 111.5 ms (S5: one cold load, then warm), **+15%**.

### 5.1 Time

- S0 reads every layer from JSON.
- S5 decodes the bundle once per process (2.56 ms), then for each member rebuilds layers
  from depth 0 with big-integer packing and checks every layer's SHA-256.
- Cost per load: `O(n * D)` big-int operations for `n` code points at depth `D`, against a
  JSON parse of `O(file bytes)`. At these sizes (about 2.5 KB of text per file) the
  rebuild is slightly slower.
- The trade is deliberate: every S5 load re-proves integrity.

### 5.2 RAM: the xz dictionary (fixed in 5e)

xz decoder memory is set by the encoder's **dictionary size**, not by the data. The bundle
is written with preset 9 (64 MiB dictionary), so the first decode allocates about 65 MB to
decode a 164 KB stream.

A dictionary larger than the stream gains nothing: LZMA2 cannot reference more data than
exists. Sized to the stream, `dict = 2^ceil(log2(164,358)) = 262,144`, measured on the
live bundle:

| Dictionary | Payload bytes | Decoder peak heap | Decode time |
|---|---|---|---|
| 64 MiB (preset 9, before 5e) | 37,272 | 66,083 KB | 2.07 ms |
| 256 KiB (sized, live since 5e) | 37,272 | 803 KB | 1.94 ms |

Same bytes on disk, **82x less decoder RAM**. The reader is unchanged: it is still a
standard xz stream. **Applied 2026-11-28 (Phase 5e)**: `cube_bundle.py` writes the sized
dictionary (header field `xz_dict`), a gate makes liblzma decode every new bundle within
`xz_dict + 1 MiB`, and the live folder was rebundled through all 43 gates with every stub
byte-identical. Measured after: first-load peak heap **66,195 KB -> 915 KB** (72x less), payload
still 37,272 B; the bundle grew 17 B (44,995 -> 45,012) for the new header field.

## 6. Why token speed cannot change

A tokenizer maps text to tokens: `tokens = T(text)`. The text Hermes hands the model is
identical at S0 and S5 (43/43 in the section 5 run), so the token sequence is identical. Prefill
cost grows with context length, which is unchanged. Decode cost per token depends on the
model, not on how the context was stored.

The only way storage affects tokens is correctness: the original Hermes reader trimmed
text with the wrong snapshot length after `batch_*` duplicates (fixed in Phase 4). That
changes *which* text the model sees, not how fast it runs.

Hermes runs on the CPU in Python. No cube byte touches the GPU, so VRAM is unaffected.

## 7. Where token speed, RAM and VRAM actually come from: the weight vaults

cube-harness-rs streams weights NVMe/HDD -> RAM -> GPU. These are its numbers and
formulas; the storage optimizer does not change them today.

### 7.1 The I/O floor

For a dense model streamed from disk, every token needs every weight once:

    t_token >= max(T_io, T_compute),     T_io = (S - R) / BW

`S` = stream bytes per token (layers + lm_head), `R` = bytes pinned in RAM, `BW` = the
drive's read speed *with the access pattern the engine uses*.

Drive speeds, measured with direct (unbuffered) reads, 4 threads x 8 MB, about 1 GB of a
vault's layer streams (`vault_planner.py --calibrate`):

| Drive | Calibrated | Recorded in `hw_profile` (1 thread) |
|---|---|---|
| C: NVMe | **3,399 MB/s** | 2,835 MB/s |
| D: USB HDD | **114 MB/s** | 156 MB/s |

`R` is the harness's automatic budget, `(free RAM - 1500 MB - KV) x 0.8`. For the 14B at
ctx 16,384 with KV16 it predicted 2,893 MB pinned and 10.9 s/token; measured: 2,788 MB and
11.1 s/token (2%). Each GB pinned saves `1e9 / BW`: **8.8 s/token on D:, 0.39 s on C:**
(at the engine's 2,570 MB/s).

### 7.2 Lossless weight compression is already at its floor

Measured on Qwen3-0.6B bf16 (182.8 M weights, *documented*): huff4/rans4 code
**10.609 bits/weight**; the best context model found reaches 10.530.

- Headroom = (10.609 - 10.530) / 10.609 = **0.74%**, before the model's own table and
  decode cost.
- On the 14B that is at most `0.0074 * T_io` = 0.95-1.34 s/token.
- So the optimizer adds **no lossless weight step**.

What the codec already gives (harness, not optimizer):

- The RAM store pins the vault's compressed stream bytes.
- GPU kernels keep huff4/rans4 blobs in VRAM and decode inside every matvec.
- Against bf16 that is `16 / 10.609` = **1.51x more weights per GB of RAM and of VRAM**,
  and 1.51x fewer bytes streamed per token.

### 7.3 Measured: the 14B, step by step (2026-11-28)

`vault_hermes14b_huff` (dense, 40 layers, 18,625 MB of streams per token). Every row has
greedy tokens identical to the row before (`cube bench`, 4-token prompt + 2 tokens).

| Step | Where, how | Pinned | s/token | Read speed |
|---|---|---|---|---|
| start | D: USB, buffered, 2 threads, `bench` default pins nothing | 0 MB | **147.8** | 126 MB/s |
| 6c: move (sha256 every file, decode check) | C: NVMe, same reads | 0 MB | 12.9 | 1,445 MB/s |
| app setting: pinned RAM `auto` | C:, buffered | 2,788 MB | 11.1 | 1,420 MB/s |
| 6d: direct reads, 4 threads x 8 MB | C:, unbuffered | 3,224-3,683 MB | **5.76-6.02** | 2,557-2,592 MB/s |
| 6e: two streams read ahead | C:, unbuffered | 3,683 MB | 5.79 | 2,580 MB/s (no gain) |

- 147.8 / 5.79 = **25.5x**. Against D: *with* the app's pinning (the planner's floor:
  120 s/token at 114 MB/s, not benched) it is about 21x.
- 6d (direct reads) gained **1.63x** in one run against buffered, same pinning (9.83 ->
  6.02 s). Buffered reads pass through the OS file cache, an extra copy that is never
  reused when the model is larger than the cache.
- 6e gained **0.8%**, within noise. Per MB streamed, one-ahead and two-ahead read at the
  same 2,570 MB/s, so the gap to the drive is not idle time between streams.
- What is left: the engine reads at 76% of the drive (2,570 of 3,399 MB/s) while compute
  runs (1.4 s/token on 14 threads). The disk floor is 4.0 s/token at the calibrated speed;
  measured 5.79 s.

The direct-read policy (`Options.io_mode` Auto): pinned streams are read direct; layer
streaming goes direct only when the unpinned bytes per token do not fit the RAM the OS
cache could use (a model that fits keeps its cache hits; the 9 MB test vault stays
buffered); MoE expert reads stay buffered. Checked: old vs new engine over the serve
protocol, all 151,936 logits identical in every read mode; GPU check and MoE check pass.

### 7.4 Levers the vault planner computes

| Lever | Math | On this machine |
|---|---|---|
| Placement: move a vault to the faster drive | `T_io` scales by `BW_old / BW_new` | measured 11.5x for the 14B (147.8 -> 12.9 s/token, no pinning); C: has about 47 GB free after it, so the 30b (41 GB) and 120b (62 GB) are NO_ROOM with the 10 GB margin |
| Direct reads | skip the cache copy when the model does not fit | measured 1.63x (14B on C:) |
| Pinned RAM | `dT_io = -dR / BW` | 8.8 s/token per GB on D:, 0.39 s on C: |
| Codec per drive | bytes about equal (huff4 vs rans4), decode cost differs | not measured |
| MoE cache | `T_io = (1 - h) * S_active / BW` | the planner cannot predict `h`: MOVE says MEASURE |
| Lossy (quantization) | fewer bits per weight | opt-in only, gated on quality, never on hash parity |

Every vault step that rewrites vault bytes must pass the 5-gate vault contract in
`STEP_SPEC.md` (decode check, re-encode parity, source verify, serve-protocol parity, GPU
check). The move (6c) copies bytes unchanged, so its gates are sha256 of every file,
`cube check --decode` and identical greedy tokens. Nothing is ever deleted: duplicates and
checkpoints are reported (112 GB here), with no delete step built.

## 8. Reproducing

- `measure_math.bat` (or `python measure_math.py`) runs read-only and rebuilds the
  original cubes from the manifest backups in a temp folder.
- It needs `CUBE_OPT_STATE` pointing at the folder that holds `translate_manifest.jsonl`.
  The Optimizer tab sets it; outside the tab, set it yourself.
- Output: `measure_math_report.json` in the state folder.
- Vault sizes: file sizes in `D:\models`, measured. Drive speeds and the 2 min/token rate
  are *documented* from earlier harness runs, not re-measured here.
