# Optimizer tab for cube-harness-rs (Phase 5a design, 2026-11-28)

## Where it plugs in (read from the repo, HEAD 001dcbf, 9 commits ahead of origin/rust)
- `cube-app/src/main.rs`: `enum Tab` (Messages, Artifacts, Models, Folders, Config, Plugins, Skills),
  tab bar list (~line 598), dispatch (~line 619), `enum Job` (background -> window messages).
- `cube-app/src/tabs.rs`: Config tab = generic `FIELDS` table over `a.cfg`; `searxng_panel` is the precedent
  for buttons -> `std::thread::spawn` -> `Job::Log/Status/Done` -> scrolling log; `a.ask(..., Confirm::X)` for
  destructive actions.
- `cube-core/src/paths.rs`: `defaults()` + `harness_config.json` (paths inside ROOT stored relative -> movable).
- `cube-core/src/searxng.rs::run_bat`: cmd /D /C, CREATE_NO_WINDOW, CUBE_NOPAUSE=1, lines streamed to a log.
- Name clash avoided: `cube-core/src/storage.rs` already exists (model folders, check_vault, move_vault).
  New code: `cube-core/src/optimizer.rs`, `Tab::Optimizer`.

## Config keys (paths.rs defaults; all in harness_config.json)
| key | default | meaning |
|---|---|---|
| `optimizer_enabled` | `false` | master switch. Off: tab shows the switch + one line, nothing runs, no scans |
| `optimizer_dir` | `tools\storage_optimizer` (in ROOT, relative) | where the scripts live |
| `optimizer_python` | `""` -> `python` on PATH | interpreter (yours: Cubellm venv) |
| `optimizer_roots` | `[]` | folders to scan for cubes |
| `optimizer_hermes_dir` / `optimizer_cte_dir` | `""` | Hermes cube_context_store + cube_text_encoder dirs (scripts read env) |
| `optimizer_compat` | `"hermes"` | hermes / cte / any |
| `optimizer_min_gain` | `0.10` | per-step minimum saving |
| `optimizer_plan_on_open` | `false` | plan (read-only) when the tab opens, only if enabled |

## Tab layout (enabled)
1. **Switch** "Storage optimizer: enabled" + paths check (python found, scripts found, Hermes reader version:
   reads S4 / S5).
2. **Status** from `optimizer_status.py --json`: per folder (BUNDLED / CANDIDATE / loose), files by step,
   bytes now -> best, quarantine list, last manifest entries, last test result.
3. **Actions** (each a background job with a live log; apply/revert behind a Confirm dialog):
   Plan (read-only) | Migrate S1: dry / apply / revert | Bundle S5: folder picker, dry / apply(+rebundle) /
   revert | Audit (verify_applied) | Run tests (run_tests.bat).
4. **Vaults** section reserved for Phase 6 (vault step planner, 5-gate contract).
Disabled: no thread spawned, no file read beyond the config; existing cubes/bundles keep working because the
readers (patched Hermes) do not depend on the tab.

## Python side changes needed (Phase 5b)
- Hard-coded paths -> env with today's values as defaults: CUBE_OPT_PYTHON, CUBE_OPT_HERMES_DIR,
  CUBE_OPT_CTE_DIR, CUBE_OPT_ROOTS.
- `optimizer_status.py --json`: one machine-readable summary (the tab parses JSON, never scrapes text).
- Scripts exit codes: 0 ok, 1 gate failure, 2 refused (policy), 3 error.

## Phases
- 5b Python: env-configurable paths, optimizer_status.py --json, exit codes; re-run run_tests.bat.
- 5c Rust: optimizer.rs (config, command building, JSON parse, unit tests), Tab::Optimizer UI, Confirm
  variants, defaults; build + tests in container (synced from Windows by git bundle), patch -> git am.
- 5d You: build.bat, open the tab, toggle, Plan, paste data\logs\optimizer_log.txt.


## Phase 5b done (2026-11-28)
- `optimizer_env.py`: every path from env (CUBE_OPT_CTE_DIR, CUBE_OPT_HERMES_SKILLS, CUBE_OPT_ROOTS,
  CUBE_OPT_CUBES, CUBE_OPT_STATE; CUBE_TRANSLATE_STATE still honoured); defaults = this machine, so all
  existing bats run unchanged. No hard-coded machine path left in any other .py (scanned).
- State (plan, reports, manifest, backups) goes to CUBE_OPT_STATE -> the tab will set data\optimizer
  (or point it at JEPA\storage_optimizer to keep today's manifest + backups).
- `optimizer_status.py --json`: schema v1 {version, ok, generated, paths, checks{cte_found, hermes{found,
  reads_s4, reads_s5, restore_snapshot, integrity_error}, roots_found}, plan{generated, policy, min_gain, files,
  status_counts, step_counts, disk_bytes, planned_bytes, collection[], quarantine[], next_steps}|null,
  manifest{entries, paths, latest_step, last_applied, bundles[]}, tests{ran, pass, lines}|null, errors[]}.
  Read-only, file reads only. Overrides verified (state + roots switch with env).
- Exit codes verified: 0 ok, 1 gate failure, 2 refused (stub without bundle -> 2), 3 error (missing folder -> 3).
- Fix: e2e test set its STATE before building the fixture -> 0/0 files reported like a pass. Fixture now built
  first; zero files is now a FAIL everywhere (fixture, round trip, Hermes check).
- Regression: run_tests.bat 28/28, 11/11, 3x 44/44, Hermes 37/37 x2. Live: verify_applied 43/43.
