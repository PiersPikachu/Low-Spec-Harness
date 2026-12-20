# Cube Harness (Rust)

A Rust rewrite of the Low-Spec Harness: run large language models on a modest PC straight from **lossless compressed vaults**,
streaming weights from the SSD, with a native window (egui) for chat, tools, artifacts, skills and model installs.

## Install (fresh download)

1. Windows 10/11. What each tool is for:

   | Tool | Needed for | Without it |
   |---|---|---|
   | Rust (https://rustup.rs; say yes to the Visual Studio C++ build tools it asks for) | building the harness | nothing runs |
   | NVIDIA driver + CUDA 12 toolkit (https://developer.nvidia.com/cuda-downloads; it puts NVRTC, `nvrtc64_120_0.dll`, on PATH) | the GPU: experts and the output layer in VRAM, decode attention on the GPU, fast reload, GPU engines for dense models | models run on the CPU |
   | Python 3.10+ (https://python.org) | plugins (the web tool, plugins the model writes), MCP-enabled artifacts, the Optimizer and Skill compressor tabs | those features are off |
   | WSL (optional) | your own SearXNG search engine, the artifact sandbox | web search uses keyless pages; artifact code runs on this PC |

2. Clone or unzip this repository anywhere: `git clone https://github.com/PiersPikachu/Low-Spec-Harness.git`.
3. Double-click **first_time_setup.bat**. It checks the tools (and says what is missing and what that turns off),
   builds (several minutes the first time), creates `data\` and makes every setting fit the folder it is in. After a
   `git pull` run it again: it rebuilds when the source changed since the last build (`build.bat` records the commit it
   built in `data\build_rev.txt`). Moved or copied the folder later? Run it again - the window also does it by itself
   when it starts in a new place (settings that pointed inside the old folder are moved to the new one; ones that point
   at things that do not exist here go back to their defaults; nothing outside the folder is written).
4. **run.bat** starts the window. Models tab: find a model and install it (converted into a lossless vault in
   `data\vaults`). Models, conversations, chat ledgers, skills, artifacts and logs live in `data\`, which is never in git.

```
first_time_setup.bat       after downloading, pulling or moving the folder (checks, build if needed, `cube setup`) (log: data\logs\first_time_setup_log.txt)
build.bat                  build everything (cargo) + unit tests        (log: data\logs\build_log.txt); CUBE_NVCC=1: GPU kernels by nvcc (no fast reload)
run.bat                    start the window (target\release\cube-harness.exe)
target\release\cube.exe     command line (below)
scripts\searxng\           your own SearXNG search engine in WSL for the web plugin: searxng_setup / _start / _stop /
                           _uninstall .bat (also the two buttons in Config > Web search); setup.sh runs inside WSL
scripts\sandbox\           sandbox_setup.bat: WSL sandbox 'cube-sandbox' for artifact code (no Windows drives or programs)
scripts\checks\            checks you run on your machine, each writing data\logs\<name>_log.txt:
  gpu_check.bat [V]          GPU engine vs CPU engine on a dense vault
  moe_check.bat [V]          MoE VRAM expert tier vs CPU, prefetch off / on
  spec_check.bat T D [N]     speculative decoding: target alone vs with draft (greedy identical, speed)
  patch_check.bat V          rank-1 weight patches, GPU vs CPU
  single_check.bat V         single-file vault: convert, check, gpu-check
  web_check.bat              live test of the web plugin: search, read, loop protection, unsafe-site blocking
  bench_gptoss.bat [V]       gpt-oss on real chat replies: output layer on the CPU vs on the GPU
  qwen4_check.bat            Qwen4-MoE on the tiny fixture: pack, verify-source, engine vs transformers' logits
  qwen4_install.bat [DL] [V] Qwen/Qwen4-35B-A3B: download (resumable), pack, verify-source, a first reply
  qwen4_answer.bat [V]       one short greedy reply from a packed Qwen4 vault (sanity check)
  qwen4_bench.bat [V] [N]    Qwen4 speed: CPU only vs VRAM tiers, with expert hit rates and disk reads per token
  qwen4_routes.bat [V] [N]   measurement only: how often each layer's experts can be guessed before its router runs
  qwen4_overlap.bat [V] [N]  Qwen4 speed A/B: compute during expert reads on/off, 8 vs 1 reads at once
  qwen4_hot_setup.bat [V] [N] [GB]  record expert disk reads on 5 chats, build the NVMe expert file (default 5 GB)
  qwen4_hot_bench.bat [V] [N]  Qwen4 speed with / without the NVMe expert file (twice each)
  qwen4_hot_more.bat [V] [N] [GB]  four more counted chats, then rebuild the NVMe expert file (default 8 GB)
  swa_check.bat              sliding-window attention vs transformers: use_sliding_window variants, the KV ring
  qwen4_verify_cost.bat [V]  Qwen4: cost of checking a block of 8 drafted tokens vs one token (speculative decoding)
  adapter_check.bat [CK] [V] [A] an architecture file on a real model: pack --arch, verify-source, vs the native vault
  adapter_gates.bat [TYPE]   parity gates of the architecture files against transformers (needs .venv)
  keel_recall.bat [V [HD [N]]]  KEEL's query-hidden recall test on real vaults (gpt-oss-20b, Qwen4-35B-A3B)
  kv_bench.bat [V [CTXS]]    the KV device (decode attention on the GPU, fp16 rows or KEEL codes) vs the CPU
  qwen4_mlx_check.bat        Qwen4 MLX affine releases (MLXA) on the tiny fixture: pack, byte-exact, engine vs float64
  qwen4_serve_check.bat [V] [N]  N greedy tokens from a packed Qwen4 vault over the serve protocol, then through chat
  qwen4_ctx_bench.bat [V]    the same Qwen4 chat at context 50000 / 16384 / 4096: KV RAM vs expert-cache RAM
scripts\qwen4_mlx_get.bat  Qwen4-35B-A3B as unsloth's MLX 4-bit release: download, pack (byte-exact), verify, 64 tokens
scripts\adapter\           venv_setup.bat: .venv with torch (CPU) + transformers 5.26.0 for the parity gates (~1 GB)
tools\                     developer tools: parity_vs_c.py (bit-exact against the C engine), win_shim.h; keel\ (KEEL
                           recall and KV benches), qwen4\ (fixtures and reference generators)
crates\  docs\             the source and the vault format spec
data\                      everything the harness writes (created on first run; not in git): settings, vaults,
                           conversations, skills, plugins, artifacts, logs\ (app and script logs), searxng\saved\
```
Bat files run from anywhere (double-click, or `.\scripts\checks\gpu_check.bat` in PowerShell): each changes to the
harness folder first. Set `CUBE_NOPAUSE=1` to skip the final pause (the app does when it runs them).

## Crates

| crate | what |
|---|---|
| `cube-vault` | the vault format: v8 manifest (`vault.cv8`, spec in `docs/VAULT_V8.md`) + `vault.bin`; reads v3–v7 vaults (`vault.idx`) directly and converts them in place without touching the weights; huffman4 / rans4 / MXF4 / MXF2 codecs |
| `cube-pack` | lossless packer for Hugging Face checkpoints (dense Qwen2/3, Llama, Mistral; Qwen3-MoE; Qwen4-MoE; gpt-oss with MXF2 experts) |
| `cube-engine` | CPU engine: streaming with pinned-RAM budget and one-ahead prefetch, MoE expert cache (keeps the most-used experts), fp32/fp16 KV, sliding-window rings, the KEEL KV codec, the conversation ledger; AVX2/FMA kernels; the `nvme_engine_u` serve protocol |
| `cube-gpu` | CUDA engine (cudarc, kernels compiled by NVRTC): weights stay compressed in VRAM; GPU-resident mode and split mode (first N layers on the GPU); VRAM expert tiers; the KV device (decode attention on the GPU); the layer-major rebuild (a whole gpt-oss prompt on the GPU) |
| `cube-core` | tokenizer + chat templates, reply parsing (harmony / `<think>` / `<tool_call>`), tools, skills, conversations, the reply loop, Hugging Face hub, model folders |
| `cube-cli` | `cube.exe` |
| `cube-app` | `cube-harness.exe`, the window |

## Command line

```
cube info|check|convert <vault>          describe / verify every checksum / write vault.cv8 next to a v3-v7 vault
cube convert --single <vault> <out.cv8>  one-file vault (streams copied byte for byte); --folder <x.cv8> <dir> back
cube pack <model_dir> <vault> [--rans4] [--mxf4]
cube verify-source <vault> <model_dir>   every tensor of a vault vs its source checkpoint
cube serve <vault> [--ctx N] [--kv16] [--gpu | --gpu-layers N] ...   nvme_engine_u protocol on stdin/stdout
cube chat <vault> [--prompt TEXT] [--tools a,b] [--think] [--ctx N] [--max-new N] [--continues N] [--conv ID]
          [--fast-reload auto|off] [--keel auto|off|LK,LV[,S,W][,post]] [--kv-dev auto|on|off] [--greedy on|off|auto]
cube bench <vault> [--prompt N] [--tokens N]
cube gpu-check <vault>
cube ledger-check <vault> [--keel SPEC] [--kv16] [--n N] [--corrupt] [--expert-mb MB] [--dev-experts-cpu N]
                                         save -> reset -> load the KV cache: next-token logits bit-identical, warm-up placement
cube memory-check <vault>                conversation memory on a small context: a summary replaces the oldest batch
cube rebuild <vault> [--tokens 4096,32768] [--check N]   the GPU layer-major rebuild (gpt-oss): speed, logits vs the CPU
```

## Long conversations: KV cache, ledger, memory

In Settings (Config keys in brackets; most are under *Memory & KV cache*). Numbers: gpt-oss-20b on an RTX 3060 Laptop (6 GB), 16K
context, a 3,226-token prompt, 48 greedy tokens, unless said otherwise.

* **Decode attention on the GPU** (`kv_dev`, default `auto`): the full-attention layers' KV rows in VRAM, fp16. `auto`
  turns it on with a CUDA device when it takes at most a third of the VRAM (gpt-oss-20b on 6 GB: up to about 64K
  tokens of context). Measured with a 3,397-token prompt: 5.81 tok/s and 147 s to read the prompt, against 3.69 tok/s
  and 246 s with attention on the CPU, the same answer word for word. At 64K context (2,055 MB of VRAM, 149 instead of
  309 VRAM expert slots) still 4.07 against 3.65 tok/s.
* **KEEL KV codec** (`keel`, default `auto` = off): K and V coded with Lloyd-Max levels (`LK,LV[,S,W][,post]`, e.g.
  `8,3,post` for gpt-oss: post-RoPE keys), decode attention from the codes on the GPU. Off by default: with
  `8,3,post` decode was 5.62 / 4.91 tok/s and the answers changed between runs, while fp16 attention is as fast and
  exact; the KV device takes the same VRAM either way.
* **Chat ledger** (`kv_ledger` on, `ledger_mb` 20000): after every reply the chat's KV cache is saved to
  `data\kv_ledger\<chat>` in batches of 32,000 tokens (only changed batches are rewritten; KEEL-coded rows stored coded,
  5.8x smaller). On the chat's next prompt - after a restart, a model reload or another chat - it is loaded instead of
  read again: the 3,226-token prompt in 0.1-0.2 s, the whole 48-token turn in 9.0 s instead of 148-152 s, the same
  answer word for word. Restores are bit-identical (`cube ledger-check`); sliding-window layers and KEEL rows come back
  at the restore points saved at the end of each prompt. The oldest chats' ledgers go first past `ledger_mb`.
* **Expert warm-up** after a ledger load or fast reload (MoE): the experts this chat uses most go into VRAM first
  (3.4 GB in 1.4 s), RAM's share is read in the background, most-used first, while decoding starts (3.2-3.3 s). A
  restored chat decoded at 6.8-6.9 tok/s (6.55 tok/s after reading the prompt on the CPU at the end of the same run), with 79-80%
  of expert uses in VRAM. The drive sets the pace (2.4 GB/s here, 8 or 16 reading threads alike). `CUBE_WARM=bg=0`
  fills RAM before decoding instead (7.69 tok/s, but the turn took 10.4 s instead of 9.0 s).
* **Fast reload** (`fast_reload`, default `auto`): more than 512 new prompt tokens on gpt-oss are read by the GPU
  layer-major rebuild: 3,225 tokens in 5.3-6.0 s instead of 139-162 s. It rounds activations to fp16, so the answer
  can be worded differently from a CPU read (a ledger restore is exact).
* **Conversation memory** (`memory_batch` 32000, `memory_tokens` 1200): when a chat outgrows the context, the model
  summarises its oldest batch of up to 32,000 tokens into a running summary that rides in the system prompt; batches
  are summarised one after another, the messages stay in the chat below a divider, the full text is archived.
  Checked on a tiny model (`cube memory-check`), not yet on a real one.
* **Auto-continue** (`max_continues`, default 3): a reply cut at the token limit continues by itself up to N times.
  32 tokens + 2 continues gave exactly the same text as one 96-token reply.

## Plugins the model writes, MCP-enabled artifacts

* `harness_dev write_plugin` (a Python module with NAME, DESCRIPTION, PARAMETERS and `run(**args)`) follows
  *Model may run artifact code* (`artifact_run_by_model`): `ask` shows the code in an approval card, `auto` installs it,
  `off` saves it for review in the Plugins tab. An allowed plugin can be called in the same reply and stays on.
* An artifact whose main file is an MCP server (Python: `from cube_mcp import tool, serve`) becomes a set of tools:
  `artifact(action='mcp_enable')` declares and starts it; its tools are `mcp__art-<artifact>__<tool>`, called one after
  another. A skill with `artifact: <name>` in its front matter starts the server whenever the skill is used.

## What is verified

* **Vault codecs and packer**: byte-identical to the Python packers on every stream; `verify-source` 0 mismatches.
* **CPU engine**: bit-identical to `nvme_engine_u.c` (logits and the hidden state after every layer) on huffman4, rans4,
  Qwen3-MoE, gpt-oss MXF2/MXF4, fp32 and fp16 KV, sliding-window rings, batch sizes 7/16/32, with and without AVX2
  (`tools/parity_vs_c.py`); passes `verify_engine.py synth` and `real` (Qwen3-0.6B) against the numpy reference.
* **Chat templates**: token-identical to `transformers.apply_chat_template` (Qwen3, Qwen3-MoE, gpt-oss; tools, tool calls, thinking).
* **Window**: chat with tool calls and artifact creation end to end on Qwen3-0.6B.
* **GPU engine** (RTX 3060 Laptop): Qwen3-0.6B GPU-resident logits relL2 1.9e-6, greedy 32/32 identical, 47.5 tok/s;
  Qwen3-4B split relL2 1.4e-6.
* **gpt-oss VRAM expert tier**: experts evicted from the RAM cache drop into VRAM (stored as in the vault, MXF4/MXF2) and run there.
  Tiering logic checked without a GPU (`--dev-experts-cpu N`: same tiers, host memory): serve output bit-identical to
  `nvme_engine_u` with 3 and 1000 device slots. On the RTX 3060 (gpt-oss-20b, every expert from the device tier): prompt logits relL2 3.1e-7, greedy 16/16 identical.
  Real chat (`cube chat-bench`, warm): 3.64 tok/s CPU-only -> 4.81 tok/s with the VRAM tier (cache hits 85% -> 99%).
* **Output layer on the GPU** (gpt-oss, with the expert tiers): its pinned RAM goes to the expert cache, so the number of
  cached experts stays about the same (345 RAM + 371 VRAM -> 431 RAM + 309 VRAM). Real chat, warm: 4.65 -> 5.92 tok/s;
  gpu-check logits relL2 3.7e-7, greedy 16/16. Host stand-in (`--dev-head-cpu`) bit-identical to `nvme_engine_u` on every test vault.

## Artifacts that run

An artifact's type (one JSON file each in `data/artifact_types/`, written by the app; edit them or add your own) gives
its main file, starter files, how to tell its toolchain is installed, and its commands. Built in: note, page, site,
code, data (files only) and python, node, rust, go, java, csharp, c, cpp, cuda, shell (Linux), latex, mermaid,
graphviz, document (pandoc). The Artifacts tab shows a button per command (Run, Build, Test, ...) when the toolchain
is found - else what to install - and the output below the editor; `Open <file>` opens what a build made (PDF, SVG, ...).

* Where: on this PC (`cmd /C` in the artifact's folder), or in the WSL sandbox `cube-sandbox` (`scripts\sandbox\sandbox_setup.bat`):
  the files are copied in, the command runs as an unprivileged user with no Windows drives mounted and no way to start
  Windows programs, and new or changed files are copied back. Linux-only types always run there; CUDA only here.
* The model: Config > *Model may run artifact code*: `off` (only you), `ask` (a dialog per run), `auto`. It uses
  `artifact(action='run', name=..., command='build'|'run'|'test')`, gets the output (compiler errors included) and
  the files the run made, and can fix and run again. `artifact(action='types')` lists the types and what is installed.
* Every run has a time limit (per type), can be stopped (Stop, or Stop / Force stop in Messages), output is capped.

## Web plugin and skill

`data/plugins/web.py` (tool `web`) and `data/skills/web-research.md` are installed by the app (and updated with it,
unless you edit them). Turn the tool on in the Plugins tab; the skill is added automatically while it is on.

* `search` -> results S1.. from a configured API first (`searxng_url`, `tavily_api_key` or `brave_api_key` in
  `data/plugins/web_config.json`), else keyless pages: DuckDuckGo HTML, DuckDuckGo lite, Bing. An engine that
  answers with a bot check is left alone for 30 minutes. Keyless search is best effort (DuckDuckGo challenges
  automated clients often); an API or your own SearXNG is the reliable route. Config > *Web search: your own
  SearXNG* has two buttons: **Install and start** (`scripts\searxng\searxng_setup.bat`, then `searxng_start.bat`) and
  **Stop and uninstall** (`searxng_stop.bat`, then `searxng_uninstall.bat`, after a Yes/No). Uninstalling copies
  settings.yml, the secret key and limiter.toml to `data\searxng\saved` (every setup run does too) and clears only
  `searxng_url` / `searxng_wsl` in web_config.json; the next install on a fresh distro gets the saved settings back.
  `searxng_setup.bat` installs SearXNG
  in a WSL distro named `searxng` (127.0.0.1:8888, this PC only, JSON output on) and sets `searxng_url` /
  `searxng_wsl`; the plugin then starts it on demand. SearXNG's Tor engines (ahmia, torch) are removed; its
  wikipedia / wikidata / openstreetmap engines need a contact for those services - add `"searxng_contact_url":
  "mailto:you@example.com"` (or a web page) to web_config.json and re-run searxng_setup.bat (Install and start) to enable them. Your own SearXNG address is exempt from the address checks;
  its results are not.
  `open` (target S#/L#/URL + a required `why`) -> page P# with its links L#, `more` -> another part of a page read,
  `status` -> what was read.
* Safety: http/https only, no credentials in URLs, no private / local / reserved addresses (checked again after DNS
  and after every redirect), no unusual ports or raw-IP hosts, look-alike (mixed-script) domains blocked, no file
  downloads (by extension, content type and Content-Disposition), URLhaus malware and phishing-filter domain lists
  (refreshed daily), your own `web_blocklist.txt`. Page text is fenced as data, not instructions.
* No loops: a research session keeps a ledger - pages read are never fetched again (normalized URLs: www, tracking
  parameters, fragments, slashes) and mirrors with identical text are recognised; repeated revisits tell the model to
  answer. Searching again is fine: the same query shows the next results (8 at a time from what was fetched, then the
  engine's next page). Budgets per session: 10 engine requests, 8 pages, 3 per site, 6 'more' (web_config.json:
  max_searches, results_per_search, max_results, max_opens, max_per_site, max_more).
* Context: older web results keep only their header and matched passages (`TOOL_DETAILS` marker in the harness).
* With the web tool on, a reply may make at least 12 tool calls.

## Speculative decoding

A small model with the same vocabulary (the draft) proposes k tokens; the target checks them all in one weight pass and
keeps the longest prefix it agrees with plus one token of its own. Greedy: the output is the target's own greedy output,
token for token. Sampling: speculative sampling (accept with min(1, p/q), else draw from max(0, p - q)), so every token
is distributed exactly as the target alone would sample it. It pays off when the target streams weights from the SSD:
one pass costs about the same for 1 or 9 tokens.

* Config > *Speculative draft*: `auto` (default) picks, for a dense target that streams from the SSD and is not
  GPU-resident, the largest dense vault with the same vocabulary and end tokens, at most 1/4 of the target's size (measured: 0.6B draft, 4B target on a USB disk, x1.76; on the 14B, Qwen3-1.7B beat Qwen3-0.6B),
  that fits in free VRAM; `none`; or a vault name / path (then on the CPU if it does not fit in VRAM). *Draft tokens
  per round (k)*: 8. Draft vaults outside the model folders can be listed in `data/drafts.txt`. The draft is opened
  before the target, so a split target gets the VRAM that is left.
* The reply stats line shows tokens per target pass and drafts kept (or the tree size).

### GPU matrix products for streamed models

A dense model that streams from the SSD can still use the GPU for its arithmetic: each layer's compressed stream is copied
to VRAM as it arrives and the GPU engine's kernels decode it there and compute the layer's seven matrix products (16
tokens per weight decode); norms, RoPE, attention over the KV cache and tree masks stay on the CPU. VRAM: the largest
layer plus buffers (~0.5 GB for the 14B), so it runs next to a GPU draft.

* Config *gpu_offload* `auto` (default: on for a dense model that streams when the VRAM left after the draft fits it),
  `on`, `off`. With it, prompts are read 512 tokens per pass; each matrix is decoded once into bf16 in VRAM and the
  tokens run over it (`tile32r64`: the fused kernel's arithmetic step for step, bit-identical - `cube kvcheck`), and
  attention runs on the GPU too. `cube gpubench <vault>` times the kernels. `cube ... --gpu-offload` on serve, bench, spec, treecheck;
  `cube offloadcheck <vault>` compares it with the CPU engine.
* The GPU's arithmetic is not the CPU's bit for bit (Qwen3-0.6B: logits relL2 5.4e-6, greedy 24/24 identical); each
  token's result does not depend on how many tokens share a launch, so on this path a tree pass equals plain passes bit
  for bit (`treecheck --gpu-offload` PASS) and speculative output equals the target alone (MATCH).
* Measured, lossless Hermes 14B + Qwen3-1.7B draft, RTX 3060 Laptop: 24-node tree pass 5.83 s (CPU 7.37 s), 1.01 tok/s,
  x5.7 vs the target alone, MATCH. Prompts: 512 tokens 21.2 s (CPU: 256 tokens 49.4 s); the 3389-token prompt of six
  tools 175.8 s (CPU attention and the fused kernel: 541.6 s). Copies to VRAM run at ~6.5 GB/s (the link; page-locked
  memory measured no faster) and overlap the SSD reads; decoding is bound by the SSD (~0.36 s per pass for every GB of
  the model not held in RAM).
* Layers resident in VRAM (Config *gpu_hold*, default `auto`): the VRAM left after the draft and the offload holds whole
  layer streams, compressed as stored, with their decode tables. The same kernels read them from there, so the products
  are bit-identical; the engine never reads those layers from disk, and their RAM pins move to other layers, so RAM and
  VRAM together hold more of the model. `auto` keeps 400 MB plus the attention buffers free; a number caps the layers;
  `off` holds none. `cube offloadcheck <vault> --host-offload --hold N` (no GPU) and `--gpu-offload --hold auto` compare
  it with the same offload holding nothing. Checked (container, host stand-in, Qwen3-0.6B, 14 of 28 layers held, 150 MB
  pinned): prompt logits and 24 greedy tokens bit-identical, 655.2 -> 357.9 MB read per token (297 MB held), tree
  check PASS; a stand-in holding the wrong layer's bytes fails the check. Measured (RTX 3060 Laptop, `gpu_hold_check.bat`):
  Qwen3-0.6B all 28 layers held 4.36 -> 16.45 tok/s, bit-identical; lossless 14B + 1.7B draft, 24-node trees: 3 layers
  (1.31 GB) held, 6.17 -> 5.33 s per pass, 0.96 -> 1.09 tok/s, MATCH.
* Memory plan ("model cube", Optimizer tab > Model cubes > Plan memory, or `scripts\checks\cube_plan.bat`): for a dense
  model that streams with a GPU the Models-tab tuner tries each draft that fits with layers held in VRAM (the largest
  also at draft depth k=12: measured 0.78 -> 1.10 tok/s on a code reply, 1.00 -> 0.70 on a short explanation), then the
  largest draft with none held (baseline); every candidate must give the same greedy text or it is rejected; the fastest
  goes to the vault's `tuned.json` with the baseline and gain, and selecting the model applies it. Weights unchanged.
  Mixture-of-experts models (with a GPU): the candidates are the output layer on the GPU vs on the CPU (Config
  *cpu_head*: on the CPU it leaves its VRAM to the expert tier) and the expert prefetch depth (*moe_prefetch*: auto,
  then 0 and auto + 1 for gpt-oss, 1 for Qwen3-MoE), against no VRAM tiers (mode cpu) as the baseline; the same
  identical-greedy-text rule. The VRAM expert tier is not bit-identical to the CPU (gpt-oss-20b: logits relL2 3.1e-7),
  so a candidate whose text differs is rejected, not hidden. The Models tab log has a Clear button next to Stop.
  Measured (gpt-oss-20b mxf2, `cube_plan.bat`): output layer + 309 experts (4.0 GB) in VRAM 5.54 tok/s; prefetch 0 / 3
  5.57 / 5.59 (within the 1.7% noise); output layer on the CPU (371 experts, 4.8 GB in VRAM) 4.01; no VRAM tiers 2.41
  (one prompt, stopped early). Every reply identical. The defaults were already the fastest: +130% over CPU only.

### Saved prompt cache

The part of the prompt every conversation shares - system prompt and tool descriptions (3389 tokens with six tools on
the 14B, ~5.5 min to read) - is saved after its first reading: its KV cache goes to `data/kv_cache/<key>.ckv` (~1.1 GB
for the 14B) and a later session (another chat, the app reopened) loads it instead of reading it again. The key covers
the vault (path, file sizes and dates), the compute path (CPU, or the GPU device for the matrix offload; f32 / f16 KV;
patches) and the exact tokens; a file is used only if it holds exactly those tokens. The draft's cache of the prefix is
saved and loaded the same way (on the GPU, or the CPU engine); without one the draft reads the prefix itself.
The loaded cache is a byte copy, so the reply is the same as without it (`cube kvcheck <vault>`: logits bit-identical
to one pass; checked here on Qwen3-0.6B with three tools, 1031 tokens: 41.7 s -> 1.5 s, the same reply). Measured, the
14B with six tools (RTX 3060 draft): 3374 shared tokens saved in 0.8 s; a new session loads the 14B's and the draft's
caches in 0.9 s instead of reading for 337 s - the whole 23-token reply 42.4 s instead of 428.7 s, the same reply.

* Config *kv_cache_mb* (4096): the least recently used files beyond it are removed after a save; 0 = off. Dense
  models on the CPU engine (with or without the GPU matrix offload); not MoE, rings, GPU-resident or split.

### Draft trees

On the CPU engine (not GPU-resident, not split, no sliding-window ring) the draft proposes a tree, not a chain, and the
target checks every node in one weight pass (each node attends to the cache plus its own ancestors; the KV of the kept
branch is compacted afterwards). A tree pass gives bit-identical logits to plain passes along each branch (`cube treecheck`).

* Config *Draft tree: candidates per node* (`tree_w`, 3; 1 = chain), *nodes per pass* (`tree_budget`, 24; 0 = the
  chain with w-1 side leaves per depth): best-first, the node the draft rates most likely to be reached is expanded next,
  side branches included, every branch at most k deep (uncapped, the 14B kept 3.22 tokens per pass instead of 5.80:
  the draft rates its own long chains too likely). Up to 128 nodes (and at most the target's prompt batch: 512 with GPU
  products). Measured (`tree_size_bench.bat`, 14B + 1.7B): 48 and 64 nodes are slower than 24 (0.69 / 0.61 vs 1.00
  tok/s): from 33 nodes the GPU unpacks every matrix of the pass first (+2-3 s per pass) and the draft's cost doubles,
  for at most +0.9 tokens per pass.
* Greedy: the target's argmax picks the branch - output identical to the target alone.
* Sampling, `tree_verify`: `match` (default) - children are the draft's top tokens and the target draws each token with
  its own sampler and random numbers: the same output as the target alone for the same seed. `rrs` - children drawn from
  the draft without replacement, recursive rejection sampling over them (SpecInfer's multi-candidate speculative
  sampling); every token distributed exactly as the target's sampler. 14B at temp 0.7, 24 nodes: match 4.43 tokens per
  pass, rrs 3.22.
* `cube spec ... --tree W[,..] [--tree-budget N[,..]] [--tree-verify match,rrs]`; `--dist N` with `--tree` tests a tree's
  distribution.
* Measured, lossless Hermes 14B (C: NVMe) + Qwen3-1.7B draft on the RTX 3060, greedy, k=8: target alone 0.19 tok/s; chain
  2.90 tokens per pass, 0.51 tok/s; static tree w=3 4.14 per pass, 0.58 tok/s; best-first tree w=3, 24 nodes 5.80 per
  pass, 0.81 tok/s (x4.3), output identical. A 24-node pass costs ~7.3 s vs ~5.4 s for the chain (CPU arithmetic: about
  80 ms per extra node).
* Checked here: greedy and `match` identical to the target alone (Qwen3-0.6B, SmolLM2-135M, q4 and patched drafts,
  static and best-first); `rrs --dist 400` (temp 1, w=3, static and 16 nodes): TV to the target within sampling noise,
  the draft alone 2-3x noise.
* `cube spec <target> <draft>` (`scripts\checks\spec_check.bat <target> <draft> [tokens]`): the target alone vs with the draft, same prompt: identical greedy
  output (else it fails), speed, tokens per pass. `--dist N --temp T`: N sampled runs each way, total variation
  distance per position against the sampling noise and against the draft alone (a control the test must tell apart).
* Checked here (CPU): greedy identical with 100% and 0% of drafts kept (Qwen3-0.6B), 100%, 73%, 25%, 2% and 0%
  (tiny gpt-oss, draft weakened by random patches, 200 tokens); the app's reply loop (2 turns, KV reuse) identical; sampled at temp 1 with 22% kept, 1600 runs: TV to the target 0.12-0.23 = noise 0.11-0.22, the draft
  alone 0.52-0.60.

## Weight patches

A `.wpat` file (the C engine's format: `WPAT`, count, then per patch layer, matrix 0-6 = q k v o gate up down,
out dim, in dim, u[out], w[in]) changes matrices without touching the vault: each patch makes `W - u w^T`
(dot product in f64, as in C). Config > *Weight patch file*, or `cube serve|bench|gpu-check ... --patch FILE.wpat`;
CPU and GPU engines, split mode too. Expert matrices (MoE) are not patchable. `cube patch-test-file <vault> <out>`
writes a random test patch; `scripts\checks\patch_check.bat <vault>` checks that the GPU engine applies it like the CPU engine.

## MoE: VRAM expert tier and next-layer prefetch

* **Expert caches keep the most-used experts, not the most recent ones.**
  - **Why:** each expert's uses are counted, and the counts halve every ~32 tokens. RAM and the VRAM tier evict the
    least used expert (then the least recent). A newcomer used less often than everything cached is not admitted.
    Plain LRU keeps nothing once a token needs more experts than there are slots: the Qwen4 35B with 83 RAM slots
    served 0% from RAM.
  - **Tiny Qwen4 fixture, same budgets, LRU → frequency, parity PASS in every case:**

    | Slots | RAM hits | Disk reads |
    |---|---|---|
    | 4 | 0 → 143 | |
    | 16 | 0 → 621 | |
    | 40 | 1449 → 1697 | 1362 → 1114 |
    | 16 RAM + 8 device | | 2099 → 1842 |

  - Results do not change, only which experts are re-read.
* The RAM expert cache is filled by bytes: experts of different stored sizes share its budget. It used to count slots
  sized for the largest expert. `cube info <vault>` shows the min / mean / max stored expert size. For Qwen4-35B the
  sizes are 4.21 / 4.23 / 4.29 MB, so the change gains only about 1.4% there.
  Tiny Qwen4 fixture parity passes with byte budgets of 0.05 / 0.2 / 0.5 MB: at 0.5 MB, 1449 RAM hits and 1362 reads.
  With a device stand-in, 552 experts came from the device tier.

* Qwen3-MoE now has the VRAM tier gpt-oss has: experts evicted from the RAM cache move to VRAM (compressed, as in the
  vault, with their decode tables) and run there on the dense engine's huffman4 / rans4 kernels; the output layer
  goes to VRAM too. On by default when a CUDA device is present (both MoE kinds), `cube serve <moe vault> --gpu`.
* Prefetch: after layer l's attention, layer l+1's post-attention norm and router are applied to the residual (the C
  engine's predictor; 82-84% of used experts on gpt-oss); the top N predicted experts per token that are in neither tier
  are read in the background, starting once layer l's own misses are read, and picked up by layer l+1. Decode only
  (<= 4 tokens), needs layer l+1 pinned. Config > *MoE: next-layer experts to prefetch per token*: -1 = auto (2 for
  gpt-oss, as tuned with the C engine; off for Qwen3-MoE until measured), 0 = off. `cube serve|bench --prefetch [N]`;
  bench prints issued / used.
* Checked here: Qwen3-MoE with a stand-in device tier (`--dev-experts-cpu`, same code path, CPU maths): serve logits
  and greedy tokens identical to RAM-only; prefetch on vs off identical (tiny gpt-oss and Qwen3-MoE, 40-57 prefetches
  issued); parity with nvme_engine_u --prefetch 2 (both). The VRAM kernels run on your GPU only: `scripts\checks\moe_check.bat`.

## Single-file vaults

`cube convert --single <vault> <out>` writes the whole vault as one `vault.cv8` (`flags.EMBEDDED_DATA`, the streams in a
`DATA` section, byte for byte). `<out>` is either `vault_x/vault.cv8` (a folder holding just that file: the app treats it
like any vault) or a bare `x.cv8`, which every command and the model folder scan also accept (its `tuned.json` is kept
as `x.cv8.tuned.json`). `cube convert --folder <x.cv8> <dir>` turns it back. `cube check` also hashes the `DATA` section.

* Checked here: folder -> single -> folder gives byte-identical `vault.bin` and `vault.cv8` (Qwen3-0.6B, tiny gpt-oss,
  tiny Qwen3-MoE); serve logits and greedy tokens identical to the folder vault, all weights pinned and streamed from
  disk (MoE with a 1 MB expert cache); a flipped byte is caught by `check`; a truncated file is refused at open.
* `scripts\checks\single_check.bat <vault>` writes `<vault>_single\vault.cv8` and runs `check --decode` and `gpu-check` on it.

## Uninstalling models

Models tab: **Uninstall checkpoint** (under *Downloaded checkpoints*) deletes the selected Hugging Face download (its
folder: config.json, safetensors, tokenizer); its vault stays. **Uninstall vault** (under *Installed vaults*) deletes
the selected vault folder, or a single-file `x.cv8` with the files kept beside it (`x.cv8.tuned.json`); its checkpoint,
if still downloaded, stays and can be compressed again. Both ask first (path, size, what stays), delete permanently
(no Recycle Bin), unload the chat model first (Windows cannot delete files the engine holds open), and clear Config's
chat model when it was the deleted vault. They refuse anything that is not one model inside a folder: a model folder
itself, the harness folder, `data`, a drive root, a vault given as a checkpoint or the reverse.

## NVFP4 and FP8 checkpoints

`cube pack` takes NVFP4 releases as they are, for every built-in model type (dense, Qwen3-MoE, Qwen4-MoE, gpt-oss;
the architecture-file packer takes them too, not checked yet):
* **NVIDIA ModelOpt** (`quant_algo` NVFP4, W4A16_NVFP4, MIXED_PRECISION): `weight` (two FP4 codes per byte),
  `weight_scale` (FP8 E4M3 per 16 weights), `weight_scale_2` (per tensor). gpt-oss stacks: `gate_up_proj` +
  `.weight_scale` (+ `.nvfp4_layout`), or input-major `gate_up_proj_weight_scale`.
* **compressed-tensors** (`nvfp4-pack-quantized`, `mixed-precision`): `weight_packed`, `weight_scale`, `weight_global_scale`.
* **FP8 E4M3 weights** next to them (NVIDIA's Qwen4 n-gram tables, RedHatAI's Qwen4 DeltaNet / shared-expert / indexer
  projections, ModelOpt FP8, compressed-tensors `float-quantized`): one scale per tensor or per output row.
  Block-wise FP8 (`weight_scale_inv`) is refused.
* Codes and scales go into the vault byte for byte (`NVF4` / `F8E4` blobs); `verify-source` compares every byte. Activation
  and KV-cache scales are dropped (the engine computes in f32 and keeps its own KV cache).
* Kernels: CPU (AVX2 + FMA, and portable), GPU matvec / embedding / matrix offload / output layer / Qwen expert tier,
  the gpt-oss VRAM expert tier (`nvf_mv`) and the device forward and KV rebuild (`hgemm_nv` / `hgemv_nv`: tensor-core
  GEMMs that read the NVF4 blob in place; the per-tensor scale goes on the sums).
* Refused: exports whose 16-weight blocks run along the output axis (shanjiaz/gpt-oss-20b-nvfp4-modelopt).

Checked here:
* Headers of 11 public releases: 10 normalize (Llama-3.1-8B, Qwen3-8B, Qwen3-30B-A3B, Qwen4-35B-A3B from NVIDIA and
  RedHatAI, gpt-oss-20b / 120b stacks), 1 refused (output-axis blocks).
* Tiny fixtures in each layout (ModelOpt, compressed-tensors, both gpt-oss stacks, NVIDIA- and RedHatAI-style Qwen4),
  each with a bf16 twin holding exactly the dequantized weights: engine logits relL2 1.4e-7 to 1.9e-6 against the twin,
  greedy tokens identical; against transformers f32 on the twin 1.4e-6 (dense), 3.1e-7 / 2.6e-7 (Qwen4); verify-source
  0 mismatches; the expert-tier stand-in (`--dev-experts-cpu`) bit-identical on NVFP4 experts.
* GPU kernels: every new kernel run in a CPU emulator against float64 references (relL2 ≤ 1.2e-7; embedding and
  unpack bit-exact); a wrong block scale makes it FAIL.
* On the RTX 3060 Laptop (`scripts\checks\nvfp4_check.bat`, low-bit vault on the GPU path vs its bf16 twin on the CPU,
  48-token prompt, 24 greedy tokens): GPU-resident dense 4.7e-6 / 1.8e-6, split mode 4.8e-6, matrix offload 1.9e-6,
  Qwen3-MoE expert tier 3.8e-7, gpt-oss expert tier (`nvf_mv`) 2.3e-7 for both stacks, NVFP4 attention 2.5e-7, Qwen4
  VRAM tiers 1.6e-7 (both layouts), all greedy tokens identical; gpt-oss device forward (fp16 activations) 3.3e-4,
  tokens identical; KV rebuild vs a CPU prefill: logits 3.3e-4 fast / 1.8e-4 precise, K/V rows ≤ 5.9e-4, 0 routing
  flips; kernel check `hgemm_nv` vs `nvf_mv` fp32 8.2e-8. Windows pack + verify-source: 0 mismatches on all 8.

## Qwen4-MoE (Qwen4-35B-A3B, text)

Its layers are a different kind from the other models: hyper-connections, Gated DeltaNet, sparse QSA attention, an n-gram
embedding table of 160 M rows, and 256 experts plus a shared one. `docs/QWEN4_MOE.md` has the maths, the vault layout
and the checks.
* `cube pack` packs it losslessly. A fused expert tensor becomes one stream per expert, and the n-gram table becomes
  row blocks so a token reads 16 small blocks. The vision tower and the MTP head are left out.
* The engine is `Qwen4Engine`, CPU only for now. It uses the same RAM pinning and expert cache as the others, and
  `cube serve`, `cube chat` and the Chat tab use it.
* **Rollback:** DeltaNet state does not grow with the context, so an edited chat turn rolls back to a saved copy of the
  state and runs the tokens after it again.
* **Saved prompt cache:** the system and tools prefix is run as its own pass, so it can be saved and loaded.
* **Prompt batch:** 1024 tokens a pass, because every pass reads nearly all the experts.
* **Chat template:** the `tokenizer-compat` Jinja template; `{% generation %}` tags render their body.
  - Prompts and token ids are identical to `transformers.apply_chat_template` on 5 conversations: thinking on and off,
    a system prompt, history with reasoning, and tools with an XML tool call and its result.
  - Replies start inside `<think>`.
  - XML tool calls (`<function=..><parameter=..>`) are parsed.
  - Known difference: the official encoder tokenizes a literal `<think>` typed in a message as text; the compat
    tokenizer makes it the special token.
* Checked here:
  - **Engine vs transformers 5.26** on a tiny random model in the release layout (`tools/qwen4/fixture`): logits relL2
    ≤ 9e-6 for prefill, token by token, decode, and after a rollback; greedy 24/24. The same with rans4, streamed
    weights with a 3-slot expert cache (241 re-reads), and batch 5. The Windows build gives the same (`qwen4_check.bat`).
  - **Negative controls:** with the n-gram embedding off, or full attention in place of QSA selection, the check FAILS.
  - **verify-source** finds exactly the 3 tensors tampered in the source.
  - **Prompt cache:** greedy text identical without a cache, saving it, and loading it twice.
* **VRAM tiers** (mode auto with a GPU): the output layer runs on the GPU, which frees its pinned RAM for experts.
  Experts evicted from the RAM cache move to VRAM and are computed there: the Qwen3-MoE expert tier, since the vault
  uses the same expert layout. The tiny model passes parity with stand-ins for both tiers (2613 experts served from
  the device tier); `qwen4_check.bat` runs the real GPU tiers.
* **n-gram rows:** a token's 16 table blocks are read in parallel; a prompt's blocks are read once each.
* Every chat round reports where the experts came from (RAM / VRAM / disk) and how much of a token's time is reading.
* Not yet: speculative decoding, weight patches, size levels.

## Architecture files (adding a model type without code)

`architectures/*.json` describe a model's forward pass as known blocks: norms, linears, rotary, attention with
windows and soft-caps, activations, residual arithmetic. Each value is an expression over the model's config.json.
`cube pack <checkpoint> <vault> --arch <file>` packs any checkpoint by tensor name and stores the file in the vault.
The graph engine runs it, from `cube serve` and the Chat tab. The packer stops and lists the tensors when the file
and the checkpoint disagree.

In the app, the Models tab shows which architecture file runs a downloaded checkpoint. **Adapter report** lists the
blocks a file is missing; **Parity gate** checks the file against transformers with that checkpoint's config; then
**Compress selected** packs it for the Chat tab. On the command line: `cube adapt`, `cube adapt-list`, `cube adapt-gate`.
A file is checked against transformers on a tiny random model of that type (`tools/adapter/check_arch.py`).
`docs/ADAPTER.md` has the format and the results:
* 19 model types pass at relL2 ≤ 3.1e-6: Llama, Mistral, Qwen2, Qwen3, Gemma2, Gemma3, Phi-3, OLMo2, Granite,
  GPT-NeoX, StableLM, Phi, Cohere, SmolLM3, Qwen2-MoE, Qwen3-MoE, Mixtral, OLMoE and Granite-MoE.
* This includes MoE blocks (expert streams and the RAM expert cache), fused and per-head projections, LayerNorm,
  parallel residuals, YaRN / llama3 / linear rope and soft-caps.
* Each negative control fails.
* Real SmolLM2-135M, Qwen3-0.6B and Llama-3.2-1B weights match transformers at relL2 ≤ 1.5e-5.

## Not ported yet

Nothing from the Python harness's list is left.

## Fixed relative to the Python harness

* Live saving of a file written by a `<tool_call>` model (Qwen3, Hermes) went to an artifact named `artifact`
  (the tool's own name was read as the artifact name).
* A disabled plugin could still be run if the model called it by name.
