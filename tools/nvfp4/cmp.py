"""Compare two `cube serve` runs on one prompt (standard library only).

    python cmp.py CUBE_EXE VAULT_A "ARGS_A" VAULT_B "ARGS_B" [--tol 1e-4] [--name TEXT] [--nogreedy]

Prints the last-position logits rel L2 (B is the reference), greedy tokens matched and PASS / FAIL (--nogreedy: the
tokens are reported, only the logits decide - for the fp16 device forward, where near-ties may break differently).
Used by scripts/checks/nvfp4_check.bat: A = an NVFP4 / FP8 vault on a GPU path, B = its bf16 twin on the CPU."""
import math, subprocess, sys

def run(exe, v, extra, toks, ngen):
    p = subprocess.Popen([exe, "serve", v, "--ctx", "512"] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    def line():
        l = p.stdout.readline()
        if not l:
            raise RuntimeError(f"{v} {' '.join(extra)}: serve ended: " + p.stderr.read()[-1500:])
        return l
    while not line().startswith("READY"):
        pass
    ids = " ".join(map(str, toks))
    p.stdin.write(f"LOGITS {len(toks)}\n{ids}\n"); p.stdin.flush()
    lg = None
    while True:
        l = line()
        if l.startswith("ERR"):
            raise RuntimeError(l.strip())
        if l.startswith("L "):
            lg = [float(x) for x in l.split()[1:]]
        if l.startswith("END"):
            break
    p.stdin.write(f"RESET\nGEN {ngen} 0 1 1 1 {len(toks)}\n{ids}\n"); p.stdin.flush()
    gen = []
    while True:
        l = line()
        if l.startswith("ERR"):
            raise RuntimeError(l.strip())
        if l.startswith("T "):
            gen.append(int(l.split()[1]))
        if l.startswith("END") and not l.startswith("END dbg"):
            break
    err = ""
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush()
        _, err = p.communicate(timeout=120)
    except Exception:
        p.kill()
    return lg, gen, err

def main():
    a = sys.argv[1:]
    tol, name, greedy = 1e-4, None, True
    if "--nogreedy" in a:
        a.remove("--nogreedy"); greedy = False
    if "--tol" in a:
        i = a.index("--tol"); tol = float(a[i + 1]); del a[i:i + 2]
    if "--name" in a:
        i = a.index("--name"); name = a[i + 1]; del a[i:i + 2]
    exe, va, aa, vb, ab = a[0], a[1], a[2].split(), a[3], a[4].split()
    # 48 tokens: past the 16-row decode kernels, so the tiled GEMMs run too
    toks = [(5 + 7919 * i) % 400 + 3 for i in range(48)]
    name = name or f"{va} {' '.join(aa)} vs {vb} {' '.join(ab)}"
    try:
        la, ga, ea = run(exe, va, aa, toks, 24)
        lb, gb, _ = run(exe, vb, ab, toks, 24)
    except Exception as e:
        print(f"{name}: ERROR {e} -> FAIL")
        return 1
    e = math.sqrt(sum((x - y) ** 2 for x, y in zip(la, lb)) / max(sum(y * y for y in lb), 1e-30))
    same = 0
    for x, y in zip(ga, gb):
        if x != y:
            break
        same += 1
    tiers = [l.strip() for l in ea.splitlines() if "VRAM" in l or "tier" in l or "device forward" in l][:2]
    ok = e < tol and (not greedy or (same == len(gb) and len(ga) == len(gb)))
    print(f"{name}: logits rel L2 {e:.2e} (tol {tol:g}), greedy {same}/{len(gb)} identical -> {'PASS' if ok else 'FAIL'}")
    for t in tiers:
        print(f"    {t[:200]}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
