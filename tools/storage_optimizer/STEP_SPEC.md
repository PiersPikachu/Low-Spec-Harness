# Storage Optimizer -- Step Spec (Phase 1, locked 2026-11-28)

Source of truth: phase1_report.json (46 unique cube_context_store, 3 text cubes, 2 knowledge_pack).

## Canonical content (step-invariant)
- Canonical stream = depth-0 value sequence, exact, including padding and NULs.
- Text families: values are Unicode code points -> canonical bytes = UTF-8 (surrogatepass) of chr(v).
  UTF-8 is injective on code-point sequences, so no information is lost.
- canonical_hash = 'sha256:' + sha256(canonical bytes).
  text_cube_compact v3 `raw_hash` already equals this definition.
- Every edge: verify the source with ITS OWN legacy hash first, then the canonical hash after.

## Ladder (text families)
| Step | Form | Measured (46 ccs, sum) |
|---|---|---|
| S0  | ccs v1 on disk, indented JSON, all snapshots | 4,506,001 B |
| S0m | minified JSON | 2,228,825 B |
| S1  | drop derivable snapshots, keep depth_lengths[] | 620,082 B |
| S3  | raw UTF-8 canonical bytes | 114,767 B |
| S4  | v3-compact blocks, best codec + base64 | 80,803 B (est.) |
Pack depth p = a VIEW rebuilt on demand from canonical bytes; never stored at S3/S4.

## Padding
- Trailing zeros (side^3 fill): store `pad_tail` count, not the zeros.
- Interior zeros are content (NUL code points) -- keep them.

## Edges (each must have an inverse)
- ccs_v1 -> compact      : correct reverse decode (per-depth lengths), NOT CubeContextStore.decompress()
- compact -> ccs_v1      : rebuild v1 file for Hermes consumers (bases, depth, snapshots on request)
- text_cube v1/v2 -> compact : existing compact_from_cube()
- compact -> text_cube v2    : existing expand_to_cube()

## Known defects (must be handled, not silently passed)
1. CubeContextStore.decompress() trims to snapshots.pop().char_count; ingestion adds batch_* snapshots,
   so depth-1 reverse trims to the wrong length. 37/46 files decode LOSSY via decompress_all().
   Data on disk is intact; correct per-depth reverse is lossless (all snapshot hashes match).
2. polykv_shared_pool.skill: depth 1, compression_bases has 1 entry, current padded to 11^3 cells;
   neither snapshot hash nor current hash matches any known format. QUARANTINE until resolved.
3. test_context_d2.skill (cube-local-agent store.py): snapshot depth/char_count semantics differ
   (depth-1 snapshot records 280 = depth-0 length). Needs a store.py-specific reader. Test file.

## Out of scope
- knowledge_pack v1: JSON fact bank, no packing. Not a cube. Generic entropy step only, later.
- Image cubes: none on disk. Ladder hook reserved (implicit x/y, binary planes, delta+zlib).


## Phase 2 measurements (44 planned ccs files, all trials verified, 0 failures)
| Rung | Bytes | vs S0 | Reader |
|---|---|---|---|
| S0  ccs_v1 on disk | 4,460,151 | 1x | Hermes |
| S1  ccs_v1_min | 1,399,231 | 3.2x | Hermes (decompress() bug fixed: 44/44 lossless) |
| S2  ccs_v2_lean | 605,796 | 7.4x | new ccs_v2 reader |
| S4  text_compact_v3 + lineage | 104,409 | 42.7x | cube_text_encoder |
| S5  collection bundle (one lzma stream + index) | 32,116 | 138.9x | new bundle reader |
Raw canonical UTF-8 = 111,751 B. Per-file best codec without base64 = 45,437 B.

Correction: Phase 1 estimated S4 at 80,803 B. Measured 104,409 B. v3 per-file overhead
(base64 4/3, JSON header, block + raw hashes, g_hist, lineage) is ~1.3 KB/file --
larger than the compressed payload for these ~2.5 KB texts.

S5 = the next dimensional step: grouping moves from file to collection, so the codec
shares one dictionary across all members. Member access = decode stream, slice by index.
Trade-off: no per-member partial decode inside one stream (chunk the bundle if it grows).


## Harness contract (cube-harness-rs, added 2026-11-28)
The Rust harness reads ONLY weight vaults (v8 `vault.cv8` [+ `vault.bin`]); no code references
.skill / cube_context_store / text_cube. Text cubes are consumed by the Hermes Python stack.

Every vault step must leave a vault that passes, in order:
  1. `cube check <v> --decode`          every section + stream checksum, every matrix decodes
  2. `cube reencode <v>`                codec parity (re-encode == stored bytes)
  3. `cube verify-source <v> <hf_dir>`  every tensor == source checkpoint (when the checkpoint exists)
  4. serve-protocol parity vs the pre-step vault: LOGITS + greedy GEN text identical (Rust vs Rust)
  5. `cube gpu-check` on the user's GPU (GPU vs CPU relL2 ~1e-6, greedy N/N) for GPU-run vaults
A step that fails any gate is rolled back; the pre-step vault is kept until 1-4 pass.

### Lossless headroom in bf16 weight streams (measured, Qwen3-0.6B, 182.8 M weights)
| bits/weight | order-0 | given left | given up |
|---|---|---|---|
| exponent | 2.609 | 2.603 | 2.605 |
| sign+mantissa | raw 8.000, entropy 7.973, given exponent 7.927 |
huff4/rans4 now ~10.609 b/w; best context model ~10.530 b/w -> headroom 0.75% BEFORE model-table
and decode cost. Confirms VAULT_V8.md: the weight codecs are at their lossless floor.
=> No new lossless weight codec step. Vault-side steps that pay are:
   - codec choice per drive (huff4 fast decode vs rans4) -- a speed/IO trade, bytes ~equal
   - container steps already in the harness: v3-7 -> v8 (`convert`), folder <-> single (`convert --single/--folder`)
   - collection steps: redundant HF checkpoints next to verified vaults, duplicate/parked vaults
     (NOT reversible without a vault -> safetensors export edge; must not delete without it)
   - lossy steps (quantization, sub-1-bit) only as explicit opt-in, gated on quality, never on hash parity


## Phase 3 applied (2026-11-28)
37 knowledge_* cubes migrated S0 -> S1 (ccs_v1_min): 4,382,643 -> 1,351,257 B. verify_applied.py: 37/37
live sha, backup == original, canonical equal, real Hermes decompress_all lossless, integrity_check
unchanged. Backups: backup\<date>\, manifest: translate_manifest.jsonl, undo: migrate.bat revert.

## Phase 4 -- Hermes cube_context_store.py patch (staged; install_hermes_patch.bat installs + tests)
Only copy on the machine: Hermes\skills\cube-context-store\scripts (AppData\Local\hermes\skills has none;
cube-cognitive modules hard-code SKILLS_ROOT to that empty AppData path -- pre-existing, not changed).
Fixes, each reproduced on the ORIGINAL first (test_hermes_patch.py, 22/22):
  1. decompress() trimmed with snapshots.pop() -> wrong depth after batch_* duplicates. Now trims with the
     snapshot AT depth k. Original lossless on 0/37 S0 files, patched 37/37.
  2. integrity_check() compared current to the previous depth's hash -> always False. Now checks the recorded
     current hash; deep=True verifies every layer. Patched True on 74/74, detects a flipped cell.
  3. restore_snapshot() missing (integrity_verifier.recover_from_snapshot always None). Added; 37/37 recover.
  4. CubeIntegrityError missing -> integrity_verifier silently ran with CubeContextStore = None. Added.
  5. snapshot_current() stored duplicate layers on the ingestion path. Deduped (same depth + hash);
     ingestion file 111,299 -> 63,029 B; ORIGINAL reader still lossless on it.
  + load_skill() reads text_cube_compact files with cube_context_store lineage (S4): state identical to the
    original v1 load on 37/37 (every layer, every snapshot). save_skill() bytes unchanged (43/43).
Next: once installed, S4 is Hermes-readable -> cube_translate TARGET_READER for text_compact_v3 can move
to 'hermes' (gate with the real reader) -- Phase 4b, together with the S5 bundle writer + reader.


## Phase 4b -- S5 bundle + Hermes as the S4 gate (2026-11-28)
S5 = one `_bundle.cvb` per folder + a stub (JSON `cube_bundle_ref`, ~274 B) at every original cube path,
so every Hermes path stays valid. Bundle: b'CUBEBND1' | u32 | header JSON | lzma(texts + v1 skeletons).
Hermes (staged v2): load_skill follows stubs; payload, stream, member and every layer verified;
one decode per bundle per process (cache: path, size, mtime). S4 and S5 share _from_lineage().
cube_translate: S4 consumer gate = real Hermes AND cte once Hermes reads S4.
Tests (copy of the cubes folder, staged module): 28/28. 43/43 members pass; stub load == original v1
state 43/43; revert -> exact original v1 bytes 43/43; original Hermes cannot read a stub.
Cubes folder: 1,417,917 B (S1 + depth-0 files) -> 56,780 B (bundle 44,995 + stubs 11,785).
Correction: Phase 2's 32,116 B S5 figure excluded the v1 skeletons the byte-exact inverse needs.
Order to run: hermes_patch\install_hermes_patch.bat -> bundle.bat -> bundle.bat apply (audits after).


## Phase 4b applied + Phase 4c (2026-11-28)
Applied: cubes folder = 43 stubs + _bundle.cvb + quarantined polykv = 84,474 B. Audit 43/43.
4c rebundle: a bundled folder with new cube files (ingestion) gets a new bundle holding every member;
stubs carry no offsets, so existing stubs stay byte-identical and only new files get stubs. Old bundle
backed up, new one replaced atomically; Hermes' bundle cache (path, size, mtime) picks up the swap.
bundle.bat apply now rebundles automatically ("nothing to rebundle" when up to date).
Planner: stubs = BUNDLED (verified through the bundle); bundle counted once per folder; loose cubes in a
bundled folder -> next_step 'rebundle'; unbundled folders with >= 2 cubes -> S5 CANDIDATE, measured by a
real in-memory build (Hermes\compressed_skills: 66,660 -> 9,294 B). S4 counted as Hermes-readable.
Tests: test_rebundle.py 11/11 (2 cubes ingested exactly as knowledge_ingestion does; 45/45 gates;
43 stubs unchanged; same-process Hermes reads all 45 == original v1; revert exact 45/45).
Fixture fix: suites now rebuild the ORIGINAL folder from manifest backups (make_fixture.py) instead of
reading the live folder, which is now stubs. run_tests.bat runs all three suites: 28/28, 11/11, 3x 44/44.
