"""arch_check.py --cube <cube.exe> [--work DIR] [--quick]
Every architecture the packer accepts, end to end, against Hugging Face transformers (float32):
  make_hf_fixture -> cube pack -> cube_vault compare (bit-identical) -> hf_reference (logits + greedy tokens)
Engine options per model: CPU defaults; MoE models also a 1-slot RAM cache + prefetch and the host stand-in expert
tier; every model also --gpu (skipped, not failed, on a machine without CUDA).
Size levels (q8, q4; not gpt-oss): the engine on the level vault vs transformers on the vault's dequantized weights
(cube_vault export), with the same engine options. On --gpu a level vault runs on the CPU (no GPU kernels until P4).
Needs torch + transformers. Exit 0 = every step passed."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, 'storage_optimizer')
sys.path.insert(0, SO)
import make_hf_fixture  # noqa: E402

MOE = ('qwen3_moe', 'qwen3_moe_mixed', 'gpt_oss', 'gpt_oss_bf16_tied')


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cube', required=True)
    ap.add_argument('--work', default=None)
    ap.add_argument('--quick', action='store_true', help='CPU defaults only')
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix='cube_arch_check_')
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    names = make_hf_fixture.main(os.path.join(work, 'hf'))
    res = []
    for n in names:
        src, v = os.path.join(work, 'hf', n), os.path.join(work, 'vaults', n)
        rc, out = run([a.cube, 'pack', src, v])
        if rc:
            print(f'FAIL  {n:<20} pack: {out.strip()[-300:]}', flush=True)
            res.append(False)
            continue
        rc, out = run([sys.executable, os.path.join(SO, 'cube_vault.py'), 'compare', v, src])
        line = next((l for l in out.splitlines() if l.startswith('compare')), out.strip()[-200:])
        print(f'{"PASS" if rc == 0 else "FAIL"}  {n:<20} {line}', flush=True)
        res.append(rc == 0)
        opts = [''] if a.quick else [''] + (['--expert-mb 0.01 --prefetch 2', '--dev-experts-cpu 3 --expert-mb 0.01']
                                            if n in MOE else []) + ['--gpu']
        for o in opts:
            rc, out = run([sys.executable, os.path.join(HERE, 'hf_reference.py'), a.cube, v, src, '--prompts', '3',
                           '--gen', '10', f'--engine-args={o}'])
            worst = max((float(l.split('relL2 ')[1].split()[0]) for l in out.splitlines() if 'relL2' in l), default=None)
            greedy = sum(1 for l in out.splitlines() if 'tokens identical' in l)
            if rc and o == '--gpu' and 'no CUDA device' in out:
                print(f'SKIP  {n:<20} engine [{o}]: no CUDA device here', flush=True)
                continue
            ok = rc == 0
            res.append(ok)
            detail = (f'worst logits relL2 {worst:.1e}, greedy identical {greedy}/3' if worst is not None
                      else out.strip()[-300:])
            print(f'{"PASS" if ok else "FAIL"}  {n:<20} engine [{o or "defaults"}] vs transformers: {detail}', flush=True)
    # size levels (P2): the engine on a q8 / q4 vault vs transformers on the same dequantized weights (cube_vault export)
    for n in names:
        if n.startswith('gpt_oss'):
            continue                                      # levels are not offered for gpt-oss
        for lv in ('q8', 'q4'):
            src, v = os.path.join(work, 'hf', n), os.path.join(work, 'vaults', f'{n}_{lv}')
            ex = os.path.join(work, 'export', f'{n}_{lv}')
            rc, out = run([a.cube, 'pack', src, v, '--level', lv])
            if rc == 0:
                rc, out = run([sys.executable, os.path.join(SO, 'cube_vault.py'), 'export', v, ex])
            if rc:
                print(f'FAIL  {n + "_" + lv:<20} pack/export: {out.strip()[-300:]}', flush=True)
                res.append(False)
                continue
            opts = [''] if a.quick else [''] + (['--expert-mb 0.01 --prefetch 2', '--dev-experts-cpu 3 --expert-mb 0.01']
                                                if n in MOE else []) + ['--gpu']
            for o in opts:
                rc, out = run([sys.executable, os.path.join(HERE, 'hf_reference.py'), a.cube, v, ex, '--prompts', '3',
                               '--gen', '10', f'--engine-args={o}'])
                worst = max((float(l.split('relL2 ')[1].split()[0]) for l in out.splitlines() if 'relL2' in l), default=None)
                greedy = sum(1 for l in out.splitlines() if 'tokens identical' in l)
                if rc and o == '--gpu' and 'no CUDA device' in out:
                    print(f'SKIP  {n + "_" + lv:<20} engine [{o}]: no CUDA device here', flush=True)
                    continue
                if rc and o == '--gpu' and 'no GPU kernels yet' in out:
                    print(f'SKIP  {n + "_" + lv:<20} engine [{o}]: refused as designed (GPU kernels for levels: P4)', flush=True)
                    continue
                res.append(rc == 0)
                detail = (f'worst logits relL2 {worst:.1e}, greedy identical {greedy}/3' if worst is not None
                          else out.strip()[-300:])
                print(f'{"PASS" if rc == 0 else "FAIL"}  {n + "_" + lv:<20} engine [{o or "defaults"}] vs transformers '
                      f'on the dequantized weights: {detail}', flush=True)
            shutil.rmtree(ex, ignore_errors=True)
    print(f'ARCH CHECK {"PASS" if all(res) else "FAIL"}: {sum(res)}/{len(res)}')
    if all(res) and not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())
