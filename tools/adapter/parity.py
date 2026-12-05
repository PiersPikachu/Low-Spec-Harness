"""parity.py -- an engine (`cube serve`) against transformers' golden outputs of a tiny model (Qwen4 fixture, adapter gate).

  python parity.py CUBE_EXE VAULT GOLDEN_JSON [extra serve args]

  1. prefill the whole prompt in one pass (batched: chunked DeltaNet path, indexer over the prompt) -> last logits
  2. RESET, then the prompt one token at a time (decode path)            -> logits at every prompt position
  3. greedy GEN of the golden continuation's length                     -> tokens must equal transformers' greedy
  4. the golden continuation fed token by token                          -> step logits
  5. SETPOS back into the continuation and on again (snapshot + re-run) -> the same logits as the first time
PASS: every compared logits vector within relL2 2e-4 of transformers, greedy identical."""
import sys, json, subprocess, math

exe, vault, gold_path = sys.argv[1:4]
extra = sys.argv[4:]
gold = json.load(open(gold_path))
p = subprocess.Popen([exe, 'serve', vault, '--ctx', '256', *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, bufsize=1)


def line():
    s = p.stdout.readline()
    if not s:
        raise SystemExit('engine exited: ' + p.stderr.read()[-2000:])
    return s.rstrip('\n')


while line() != 'READY':
    pass


def cmd(c, toks=None):
    p.stdin.write(c + '\n' + (' '.join(map(str, toks)) + '\n' if toks is not None else ''))
    p.stdin.flush()


def logits(toks):
    cmd(f'LOGITS {len(toks)}', toks)
    l = line()
    if not l.startswith('L '):
        raise SystemExit(f'LOGITS: {l}')
    v = [float(x) for x in l.split()[1:]]
    assert line().startswith('END')
    return v


def rel(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / math.sqrt(sum(y * y for y in b))


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])


worst = {}
prompt, P = gold['prompt'], gold['prompt_logits']
worst['prefill (one pass)'] = rel(logits(prompt), P[-1])
cmd('RESET'); line()
w = 0
for i, t in enumerate(prompt):
    w = max(w, rel(logits([t]), P[i]))
worst['prompt token by token'] = w

cmd('RESET'); line()
cmd(f'GEN {len(gold["greedy"])} 0 1 0 0 {len(prompt)}', prompt)
got = []
while True:
    l = line()
    if l.startswith('T '):
        got.append(int(l.split()[1]))
    elif l.startswith('END') or l.startswith('ERR'):
        break
same = sum(a == b for a, b in zip(got, gold['greedy']))

cmd('RESET'); line()
logits(prompt)
steps = []
for t in gold['greedy']:
    steps.append(logits([t]))
worst['decode steps'] = max(rel(a, b) for a, b in zip(steps, gold['step_logits']))

# roll back to the middle of the continuation (a snapshot exists after the prompt) and run on again
back = len(prompt) + 9
cmd(f'SETPOS {back}')
r = line()
assert r.startswith('OK'), r
w = 0
for i, t in enumerate(gold['greedy'][9:]):
    w = max(w, rel(logits([t]), gold['step_logits'][9 + i]))
worst['after SETPOS back'] = w
cmd('TIERS')
tiers = line().split()
cmd('QUIT')
dev_ok = True
if len(tiers) == 6 and tiers[0] == 'X':
    r, d, m = map(int, tiers[1:4])
    if '--dev-experts-cpu' in extra or '--gpu' in extra:
        dev_ok = d > 0       # a device tier that never served an expert was not tested

for k, v in worst.items():
    print(f'  {k:<24} worst logits relL2 {v:.2e}')
print(f'  greedy tokens            {same}/{len(gold["greedy"])} identical to transformers')
if len(tiers) == 6:
    print(f'  experts                  {tiers[1]} RAM hits, {tiers[2]} device hits, {tiers[3]} disk reads '
          f'({tiers[4]} RAM / {tiers[5]} device slots){"" if dev_ok else "  <- device tier never used: NOT TESTED"}')
ok = all(v < 2e-4 for v in worst.values()) and same == len(gold['greedy']) and dev_ok
print('PARITY', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
