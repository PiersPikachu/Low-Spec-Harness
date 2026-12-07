"""verify_cost.py CUBE_EXE VAULT [serve options...] -- what checking a block of 8 drafted tokens costs against generating
one, on a mixture-of-experts model streamed from disk (speculative decoding pays off only if a block is cheap enough).

1. A first engine process writes a greedy continuation of a prompt (48 tokens).
2. A fresh engine process (empty caches) reads the prompt, then feeds that continuation in turns: 8 tokens one at a
   time, then the next 8 as one block, three times over, each token fed once (as in speculative decoding where every
   draft is accepted). Each forward is timed inside the engine (serve FWD).
Prints the mean time of one token and of one block of 8, their ratio, and the speedup a drafter would give at a few
acceptance lengths (tokens kept per check) before the drafter's own time."""
import json, os, subprocess, sys, time

exe, vault = sys.argv[1], sys.argv[2]
opts = sys.argv[3:]
from tokenizers import Tokenizer
tok_file = os.path.join(vault, 'tokenizer.json')
if not os.path.exists(tok_file):
    # kept inside the vault file
    tok_file = os.path.join('data', 'logs', 'verify_cost_tokenizer.json')
    subprocess.run([exe, 'vault-file', vault, 'tokenizer.json', tok_file], check=True, capture_output=True)
tk = Tokenizer.from_file(tok_file)
prompt = tk.encode('<|im_start|>user\nExplain how a refrigerator keeps food cold, step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False).ids

def start():
    p = subprocess.Popen([exe, 'serve', vault, '--ctx', '4096', '--resident-mb', 'auto'] + opts, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    while True:
        l = p.stdout.readline()
        if not l:
            sys.exit('engine exited: ' + p.stderr.read()[-2000:])
        if l.strip() == 'READY':
            return p

def send(p, c, toks=None):
    p.stdin.write(c + '\n' + (' '.join(map(str, toks)) + '\n' if toks is not None else ''))
    p.stdin.flush()
    out = []
    while True:
        l = p.stdout.readline()
        if not l:
            sys.exit('engine exited: ' + p.stderr.read()[-2000:])
        out.append(l.rstrip('\n'))
        if l.startswith(('END', 'ERR', 'OK')):
            if l.startswith('ERR'):
                sys.exit(l)
            return out

N = 48
print(f'prompt {len(prompt)} tokens; engine options: {" ".join(opts) or "(none)"}', flush=True)
t0 = time.time()
p = start()
cont = [int(l.split()[1]) for l in send(p, f'GEN {N} 0 1 0 0 {len(prompt)}', prompt) if l.startswith('T ')]
p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait()
print(f'1. continuation: {len(cont)} tokens ({time.time() - t0:.0f} s): {tk.decode(cont)[:160]!r}', flush=True)
if len(cont) < N:
    sys.exit('the continuation ended early (end of text): use a longer prompt')

p = start()
ms = float(send(p, f'FWD {len(prompt)}', prompt)[0].split()[1])
print(f'2. fresh engine: prompt read in {ms / 1e3:.1f} s', flush=True)
one, blk = [], []
for r in range(3):
    seg = cont[r * 16: r * 16 + 16]
    for t in seg[:8]:
        one.append(float(send(p, 'FWD 1', [t])[0].split()[1]))
    blk.append(float(send(p, 'FWD 8', seg[8:])[0].split()[1]))
    print(f'   round {r + 1}: 8 single tokens {sum(one[-8:]) / 8 / 1e3:.2f} s each; a block of 8 {blk[-1] / 1e3:.2f} s', flush=True)
p.stdin.write('TIERS\nHOT\n'); p.stdin.flush()
x, h = p.stdout.readline().split(), p.stdout.readline().split()
print(f'   experts: {x[1]} RAM hits, {x[2]} VRAM hits, {x[3]} read ({h[2]} of them from the NVMe file of {h[1]} experts)', flush=True)
p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait()
t1, t8 = sum(one) / len(one), sum(blk) / len(blk)
print(f'one token {t1 / 1e3:.2f} s; block of 8 {t8 / 1e3:.2f} s = {t8 / t1:.2f} single tokens')
for al in (3.0, 4.0, 4.66, 5.8):
    print(f'   if {al} tokens were kept per check: x{al * t1 / t8:.2f} (before the drafter\'s own time)')
