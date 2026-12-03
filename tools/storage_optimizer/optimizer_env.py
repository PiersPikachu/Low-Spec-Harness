"""optimizer_env.py -- every path the storage optimizer uses, in one place.

The cube-harness Optimizer tab sets these env vars from harness_config.json; run by hand, the defaults are
this machine's current layout, so the existing .bat files keep working unchanged.

  CUBE_OPT_CTE_DIR        folder holding cube_text_encoder.py (default: ./vendor when it has a copy)
  CUBE_OPT_HERMES_CCS_DIR folder of the cube_context_store module the gates use (default: the installed Hermes one)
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
_AI = r'C:\Users\1fred\Desktop\AI'


def _p(name, default):
    return os.path.abspath(os.environ.get(name) or default)


# inside the harness (tools\storage_optimizer): a vendored encoder copy and the harness data folder come first
VENDOR = os.path.join(HERE, 'vendor')
IN_HARNESS = os.path.basename(HERE) == 'storage_optimizer' and os.path.basename(os.path.dirname(HERE)) == 'tools'
HARNESS_DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data') if IN_HARNESS else None
CTE_DIR = _p('CUBE_OPT_CTE_DIR', VENDOR if os.path.exists(os.path.join(VENDOR, 'cube_text_encoder.py'))
             else os.path.join(_AI, 'JEPA', 'scripts'))
HERMES_SKILLS = _p('CUBE_OPT_HERMES_SKILLS', os.path.join(_AI, 'Hermes', 'skills'))
# CUBE_OPT_HERMES_CCS_DIR: the folder of the cube_context_store module to gate on (e.g. hermes_patch\staging, to test
# a reader before it is installed anywhere)
HERMES_CCS_DIR = _p('CUBE_OPT_HERMES_CCS_DIR', os.path.join(HERMES_SKILLS, 'cube-context-store', 'scripts'))
IV_PATH = os.path.join(HERMES_SKILLS, 'cube-cognitive', 'cube-integrity-verifier', 'scripts', 'integrity_verifier.py')
CUBES_DIR = _p('CUBE_OPT_CUBES', os.path.join(_AI, 'Hermes', 'cube_knowledge_base', 'cubes'))
# A test's own redirect wins: e2e_translate_test.bat sets CUBE_TRANSLATE_STATE while the Optimizer tab
# has CUBE_OPT_STATE set; the other order let tab-run tests write into the real manifest (fixed 5f).
STATE = _p('CUBE_TRANSLATE_STATE', os.environ.get('CUBE_OPT_STATE') or
           (os.path.join(HARNESS_DATA, 'optimizer') if HARNESS_DATA else HERE))
ROOTS = [os.path.abspath(x) for x in os.environ.get('CUBE_OPT_ROOTS', '').split(os.pathsep) if x.strip()] \
    or [os.path.join(_AI, 'Hermes'), os.path.join(_AI, 'JEPA')]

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
