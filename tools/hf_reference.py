"""hf_reference.py <cube> <vault> <hf_model_dir> [--prompts N] [--len L] [--gen G] [--threads T] [--engine-args "..."]
The engine against Hugging Face transformers (PyTorch, float32) on the checkpoint the vault was packed from:
  * last-position logits for N random prompts: relative L2 error, max abs error, same argmax
  * greedy generation of G tokens: identical token ids
The vault is lossless, so any difference is the engine's arithmetic (f32 accumulation order) - small and the same
argmax - or a real bug (large, different tokens). Needs torch + transformers. Exit 0 = every check within tolerance."""
import argparse
import subprocess
import sys

import numpy as np


def engine(cube, vault, prompts, gen, threads, extra=()):
    p = subprocess.Popen([cube, 'serve', vault, '--ctx', '512', '--threads', str(threads), *extra], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    def line():
        l = p.stdout.readline()
        if not l:
            raise RuntimeError('engine exited: ' + p.stderr.read()[-2000:])
        return l.rstrip('\n')

    while line() != 'READY':
        pass
    logits, toks = [], []
    for ids in prompts:
        p.stdin.write('RESET\n')
        assert line() == 'OK'
        p.stdin.write(f'LOGITS {len(ids)}\n{" ".join(map(str, ids))}\n')
        row = None
        while True:
            l = line()
            if l.startswith('L '):
                row = np.array([float(x) for x in l.split()[1:]], np.float64)
            elif l.startswith('ERR'):
                raise RuntimeError(l)
            elif l.startswith('END'):
                break
        logits.append(row)
        p.stdin.write('RESET\n')
        assert line() == 'OK'
        p.stdin.write(f'GEN {gen} 0 1 1 1 {len(ids)}\n{" ".join(map(str, ids))}\n')
        out = []
        while True:
            l = line()
            if l.startswith('T '):
                out.append(int(l.split()[1]))
            elif l.startswith('ERR'):
                raise RuntimeError(l)
            elif l.startswith('END'):
                break
        toks.append(out)
    p.stdin.write('QUIT\n')
    p.wait(timeout=60)
    return logits, toks


def reference(hf, prompts, gen):
    import torch
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    import json
    import os
    kw = {}
    q = json.load(open(os.path.join(hf, 'config.json'))).get('quantization_config') or {}
    if q.get('quant_method') == 'mxfp4':                     # gpt-oss as released: dequantize the MXFP4 experts exactly
        from transformers import Mxfp4Config
        kw['quantization_config'] = Mxfp4Config(dequantize=True)
    m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, **kw)
    # transformers < 5.2x dequantizes MXFP4 experts to bf16 on CPU and runs them in bf16 (relL2 ~5e-3 on its own);
    # MXFP4 values are exact in bf16 and in f32, so casting back to f32 gives the exact float32 reference
    m = m.float()
    m.eval()
    logits, toks = [], []
    with torch.no_grad():
        for ids in prompts:
            x = torch.tensor([ids])
            logits.append(m(x).logits[0, -1].double().numpy())
            out = []
            for _ in range(gen):                                # plain greedy loop (no generation_config surprises)
                nxt = int(m(x).logits[0, -1].argmax())
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], 1)
            toks.append(out)
    return logits, toks, m.config.vocab_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cube')
    ap.add_argument('vault')
    ap.add_argument('hf')
    ap.add_argument('--prompts', type=int, default=4)
    ap.add_argument('--len', type=int, default=12)
    ap.add_argument('--gen', type=int, default=12)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--tol', type=float, default=1e-3, help='max relative L2 error of the logits')
    ap.add_argument('--engine-args', default='', help='extra serve options, e.g. "--expert-mb 1 --prefetch 2"')
    a = ap.parse_args()
    rl, rt, vocab = None, None, None
    rng = np.random.default_rng(3)
    import json
    import os
    v = json.load(open(os.path.join(a.hf, 'config.json'))).get('vocab_size') or 1000
    v = (json.load(open(os.path.join(a.hf, 'config.json'))).get('text_config') or {}).get('vocab_size', v)
    prompts = [rng.integers(10, min(v, 30000), a.len).tolist() for _ in range(a.prompts)]
    rl, rt, vocab = reference(a.hf, prompts, a.gen)
    el, et = engine(a.cube, a.vault, prompts, a.gen, a.threads, a.engine_args.split())
    ok = True
    for i, (r, e) in enumerate(zip(rl, el)):
        r = r[:len(e)]
        rel = float(np.linalg.norm(e - r) / max(np.linalg.norm(r), 1e-30))
        same = int(np.argmax(e)) == int(np.argmax(r))
        good = rel <= a.tol and same
        ok &= good
        print(f'prompt {i}: logits relL2 {rel:.2e}  max|d| {float(np.max(np.abs(e - r))):.2e}  argmax '
              f'{"same" if same else f"DIFFERENT {int(np.argmax(e))} vs {int(np.argmax(r))}"}  {"ok" if good else "FAIL"}')
    for i, (r, e) in enumerate(zip(rt, et)):
        n = next((j for j in range(min(len(r), len(e))) if r[j] != e[j]), None)
        ok &= n is None and len(r) == len(e)
        print(f'prompt {i}: greedy {len(e)} tokens ' + ('identical' if n is None and len(r) == len(e)
                                                          else f'DIFFER at token {n}: engine {e} vs reference {r}'))
    print('HF REFERENCE PASS' if ok else 'HF REFERENCE FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
