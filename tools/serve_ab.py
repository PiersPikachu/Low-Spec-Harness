"""serve_ab.py <vault> <exe_A> <exe_B> [--b-args "..."] ... - drive two engines over the serve line protocol with the
same requests and require identical answers: full LOGITS text (every logit, %.9g), greedy GEN tokens, a sampled GEN
(temp 1, fixed seed) and the MoE hit/miss counts. Timing (S lines, read_ms) is ignored.
Each --b-args adds one run of exe_B with those extra options (default: one run without extra options)."""
import random, subprocess, sys


def session(exe, vault, extra):
    p = subprocess.Popen([exe, 'serve', vault, '--ctx', '256', '--threads', '2'] + extra, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def line():
        l = p.stdout.readline()
        if not l:
            raise RuntimeError(f'{exe} {extra}: engine exited')
        return l.rstrip('\n')

    def until_end():
        out = []
        while True:
            l = line()
            out.append(l)
            if l.startswith('END') or l.startswith('ERR'):
                return out

    while line() != 'READY':
        pass
    random.seed(11)
    prompt = [random.randrange(100, 5000) for _ in range(20)]
    ids = ' '.join(map(str, prompt))
    res = {}
    p.stdin.write(f'LOGITS {len(prompt)}\n{ids}\n')
    res['logits'] = [l for l in until_end() if l.startswith(('L', 'END', 'ERR'))]
    for name, gen in (('greedy', 'GEN 24 0 1 1 1'), ('sampled', 'GEN 24 1 0.95 40 7')):
        p.stdin.write('RESET\n')
        assert line() == 'OK'
        p.stdin.write(f'{gen} {len(prompt)}\n{ids}\n')
        res[name] = [l for l in until_end() if l.startswith(('T ', 'END', 'ERR'))]
    p.stdin.write('MOESTATS\n')
    m = line().split()
    res['moe_hits_misses'] = m[:3] if m and m[0] == 'M' else m
    p.stdin.write('QUIT\n')
    p.wait(timeout=60)
    return res


def main():
    vault, a, b = sys.argv[1:4]
    rest = sys.argv[4:]
    runs = [rest[i + 1].split() for i in range(len(rest)) if rest[i] == '--b-args'] or [[]]
    ok, refs = True, {}
    for extra in runs:
        # A gets the same options except the --io-* ones (an engine without them rejects --io-direct / --io-buffered) and
        # the matrix offload ones (where the products run must not change a result: A is the plain engine)
        ax, i = [], 0
        while i < len(extra):
            if extra[i] in ('--io-threads', '--io-chunk', '--io-ahead'):
                i += 2
                continue
            if extra[i] not in ('--io-direct', '--io-buffered', '--host-offload', '--gpu-offload'):
                ax.append(extra[i])
            i += 1
        key = ' '.join(ax)
        if key not in refs:
            refs[key] = session(a, vault, ax)
            r = refs[key]
            print(f'A [{key or "defaults"}]: {len(r["logits"][0].split()) - 1} logits, greedy {len(r["greedy"]) - 1}, '
                  f'sampled {len(r["sampled"]) - 1}, moe {r["moe_hits_misses"]}')
        ref = refs[key]
        got = session(b, vault, extra)
        same = {k: got[k] == ref[k] for k in ref}
        ok &= all(same.values())
        print(f'B {" ".join(extra) or "(defaults)":<40} ' + '  '.join(f'{k}:{"same" if v else "DIFFERENT"}' for k, v in same.items()))
    print('SERVE A/B PASS' if ok else 'SERVE A/B FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
