"""compare_vaults.py -- two vaults of the same model through `cube serve`: logits token by token over a fixed prompt
and a greedy continuation. For an architecture-file vault against the native vault of the same checkpoint (no
transformers needed). Standard library only.

  python compare_vaults.py CUBE_EXE VAULT_A VAULT_B [N_PROMPT] [N_GEN]"""
import sys, subprocess, math

exe, va, vb = sys.argv[1:4]
npr = int(sys.argv[4]) if len(sys.argv) > 4 else 48
ngen = int(sys.argv[5]) if len(sys.argv) > 5 else 24
prompt = [(i * 7919 + 13) % 30000 + 100 for i in range(npr)]


def run(v):
    p = subprocess.Popen([exe, 'serve', v, '--ctx', '512'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    while True:
        l = p.stdout.readline()
        if not l:
            raise SystemExit(f'{v}: engine exited: ' + p.stderr.read()[-1500:])
        if l.strip() == 'READY':
            break
    lg = []
    for t in prompt:
        p.stdin.write(f'LOGITS 1\n{t}\n')
        p.stdin.flush()
        lg.append([float(x) for x in p.stdout.readline().split()[1:]])
        p.stdout.readline()
    p.stdin.write(f'RESET\nGEN {ngen} 0 1 0 0 {npr}\n' + ' '.join(map(str, prompt)) + '\n')
    p.stdin.flush()
    p.stdout.readline()
    g = []
    while True:
        l = p.stdout.readline()
        if l.startswith('T '):
            g.append(int(l.split()[1]))
        elif not l or l.startswith('END') or l.startswith('ERR'):
            break
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    return lg, g


la, ga = run(va)
lb, gb = run(vb)
rel = max(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / math.sqrt(sum(y * y for y in b)) for a, b in zip(la, lb))
same = sum(x == y for x, y in zip(ga, gb))
print(f'logits over {npr} prompt tokens: worst relL2 {rel:.2e}; greedy {same}/{len(gb)} tokens identical')
ok = rel < 1e-4 and same == len(gb) and len(ga) == len(gb)
print('COMPARE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
