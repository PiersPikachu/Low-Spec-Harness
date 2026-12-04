"""optimizer_env.py -- every path the storage optimizer uses, in one place.

The cube-harness Optimizer tab sets these env vars from harness_config.json. Run by hand, the defaults come from where
the harness folder is (no machine-specific paths): its own data folder, plus a Hermes folder when the harness sits
inside one (<Hermes>/cube-harness-rs next to <Hermes>/skills/cube-context-store).

  CUBE_OPT_CTE_DIR        folder holding cube_text_encoder.py (default: ./vendor, filled by vendor_cte.py)
  CUBE_OPT_HERMES_CCS_DIR folder of the cube_context_store module the gates use (default: the installed Hermes one,
                          else hermes_patch/staging)
  CUBE_OPT_HERMES_SKILLS  Hermes skills folder (cube-context-store, cube-cognitive, ...)
  CUBE_OPT_ROOTS          folders to scan, separated by os.pathsep (';' on Windows)
  CUBE_OPT_CUBES          the bundled Hermes cubes folder (tests rebuild its originals)
  CUBE_OPT_STATE          backups, manifest, plan, logs (CUBE_TRANSLATE_STATE, a test redirect, wins);
                          default inside the harness: <harness>/data/optimizer

Exit codes for every command: 0 ok, 1 a gate failed, 2 refused by policy, 3 error.
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def _p(name, default):
    return os.path.abspath(os.environ.get(name) or default)


# inside the harness (tools\storage_optimizer): a vendored encoder copy and the harness data folder come first
VENDOR = os.path.join(HERE, 'vendor')
IN_HARNESS = os.path.basename(HERE) == 'storage_optimizer' and os.path.basename(os.path.dirname(HERE)) == 'tools'
HARNESS = os.path.dirname(os.path.dirname(HERE)) if IN_HARNESS else None
HARNESS_DATA = os.path.join(HARNESS, 'data') if HARNESS else None
# No machine-specific paths: the defaults come from where the harness folder sits. If it sits inside a Hermes folder
# (<Hermes>\cube-harness-rs, next to <Hermes>\skills), that Hermes is used; otherwise only the harness's own files.
_parent = os.path.dirname(HARNESS) if HARNESS else os.path.dirname(HERE)
HERMES_HOME = _parent if os.path.isdir(os.path.join(_parent, 'skills', 'cube-context-store')) else None
STAGED_READER = os.path.join(HERE, 'hermes_patch', 'staging')
CTE_DIR = _p('CUBE_OPT_CTE_DIR', VENDOR)
HERMES_SKILLS = _p('CUBE_OPT_HERMES_SKILLS', os.path.join(HERMES_HOME, 'skills') if HERMES_HOME else
                   os.path.join(HARNESS_DATA or HERE, 'no_hermes_skills'))
# CUBE_OPT_HERMES_CCS_DIR: the folder of the cube_context_store module to gate on: the installed Hermes one, else the
# reader shipped in hermes_patch\staging (e.g. a fresh install with no Hermes next to it)
_installed = os.path.join(HERMES_SKILLS, 'cube-context-store', 'scripts')
HERMES_CCS_DIR = _p('CUBE_OPT_HERMES_CCS_DIR', _installed if os.path.exists(os.path.join(_installed, 'cube_context_store.py'))
                    else STAGED_READER)
IV_PATH = os.path.join(HERMES_SKILLS, 'cube-cognitive', 'cube-integrity-verifier', 'scripts', 'integrity_verifier.py')
CUBES_DIR = _p('CUBE_OPT_CUBES', os.path.join(HERMES_HOME, 'cube_knowledge_base', 'cubes') if HERMES_HOME else
               os.path.join(HARNESS_DATA or HERE, 'skill_cubes'))
# A test's own redirect wins: e2e_translate_test.bat sets CUBE_TRANSLATE_STATE while the Optimizer tab
# has CUBE_OPT_STATE set; the other order let tab-run tests write into the real manifest (fixed 5f).
STATE = _p('CUBE_TRANSLATE_STATE', os.environ.get('CUBE_OPT_STATE') or
           (os.path.join(HARNESS_DATA, 'optimizer') if HARNESS_DATA else HERE))
ROOTS = [os.path.abspath(x) for x in os.environ.get('CUBE_OPT_ROOTS', '').split(os.pathsep) if x.strip()] \
    or ([os.path.join(HARNESS_DATA, 'skill_cubes')] if HARNESS_DATA else [HERE]) + ([HERMES_HOME] if HERMES_HOME else [])

EXIT_OK, EXIT_GATE, EXIT_REFUSED, EXIT_ERROR = 0, 1, 2, 3


def state_path(*parts):
    os.makedirs(STATE, exist_ok=True)
    return os.path.join(STATE, *parts)


def refuse(msg):
    print(f'REFUSED: {msg}')
    sys.exit(EXIT_REFUSED)


def run(main):
    """Run a command's main(); uncaught errors -> exit 3 with the traceback on stderr."""
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
