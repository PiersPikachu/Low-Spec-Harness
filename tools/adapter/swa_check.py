"""swa_check.py CUBE_EXE -- sliding-window attention checks against transformers (run from the repo root, in .venv):

1. use_sliding_window variants: tiny random Qwen2 / Qwen3 / Qwen2-MoE / Qwen3-MoE / SmolLM3 with sliding windows on, as
   transformers saves them (with layer_types) and stripped of layer_types / no_rope_layers like older checkpoints (the
   architecture file must then work out which layers slide the way transformers does). Packed with `cube adapt --pack`.
2. The ring: the gate vaults of the windowed types (gemma2, gemma3_text, mistral, mixtral, phi3; made by
   adapter_gates.bat) run with NVME_KV_MARGIN=24, so sliding layers keep window + 24 positions (a 40-token prompt in
   chunks, a 15-position rollback), against transformers' logits; KV bytes held vs a full context.
Prints PASS / FAIL per line and `SWA CHECK PASS` when every one passed."""
import json, os, shutil, subprocess, sys

exe = sys.argv[1]
py = sys.executable
work = os.path.join('data', 'swa_check')
os.makedirs(work, exist_ok=True)
fails = 0

def parity(vault, golden, env=None):
    r = subprocess.run([py, 'tools/adapter/parity.py', exe, vault, golden], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    pre = next((l.split()[-1] for l in out.splitlines() if 'prefill (one pass)' in l), '?')
    return ('PARITY PASS' in out), pre

variants = [('qwen2', ['max_window_layers=2']), ('qwen3', ['max_window_layers=2']), ('qwen2_moe', ['max_window_layers=4']),
            ('qwen3_moe', []), ('smollm3', [])]
for mt, sets in variants:
    g = os.path.join(work, mt)
    shutil.rmtree(g, ignore_errors=True)
    args = [py, 'tools/adapter/gate.py', mt, g, '--set', 'use_sliding_window=true'] + sum([['--set', s] for s in sets], [])
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        print(f'{mt}: gate.py failed: {(r.stderr or r.stdout).strip().splitlines()[-1:]} FAIL'); fails += 1; continue
    old = g + '_old'
    shutil.rmtree(old, ignore_errors=True)
    shutil.copytree(g, old)
    c = json.load(open(os.path.join(old, 'config.json')))
    lt = c.pop('layer_types', None)
    c.pop('no_rope_layers', None)
    json.dump(c, open(os.path.join(old, 'config.json'), 'w'), indent=1)
    for d, kind in ((g, 'with layer_types'), (old, 'without')):
        v = d + '_v'
        shutil.rmtree(v, ignore_errors=True)
        r = subprocess.run([exe, 'adapt', d, '--pack', v], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isdir(v):
            print(f'{mt:10} {kind:17} pack failed: {(r.stderr or r.stdout).strip().splitlines()[-1:]} FAIL'); fails += 1; continue
        ok, pre = parity(v, os.path.join(d, 'golden.json'))
        fails += not ok
        print(f'{mt:10} {kind:17} sliding layers {lt}: prompt logits relL2 {pre} {"PASS" if ok else "FAIL"}')

env = dict(os.environ, NVME_KV_MARGIN='24')
for mt in ['gemma2', 'gemma3_text', 'mistral', 'mixtral', 'phi3']:
    v, gold = os.path.join('data', 'adapter_gate', mt + '_vault'), os.path.join('data', 'adapter_gate', mt, 'golden.json')
    if not os.path.isdir(v):
        print(f'{mt:10} ring: no gate vault (run adapter_gates.bat first) FAIL'); fails += 1; continue
    ok, pre = parity(v, gold, env)
    r = subprocess.run([exe, 'serve', v, '--ctx', '256'], input='RAM\nQUIT\n', capture_output=True, text=True, env=env)
    kv = next((int(l.split()[4]) for l in r.stdout.splitlines() if l.startswith('B ')), -1)
    fails += not ok
    print(f'{mt:10} ring (window + 24 of 256 positions): prompt logits relL2 {pre}, KV held {kv} bytes {"PASS" if ok else "FAIL"}')
print('SWA CHECK PASS' if fails == 0 else f'SWA CHECK FAIL ({fails})')
