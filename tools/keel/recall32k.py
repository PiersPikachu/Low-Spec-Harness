r"""recall32k.py -- KEEL's query-hidden recall at long context, by needle depth, plus the per-layer attention-score error.

Per context: one harmony (gpt-oss) or raw (Qwen4) prompt of --tokens tokens: WikiText with the six "facts said in
passing" (recall_engine.py's cues) at fixed depths (--depths, fraction of the context); the cue-to-depth assignment
rotates with the context index so every cue visits every depth. The prompt is prefilled once with exact rows (prompt
attention on the KV device with --kvdev), then for each arm:
  off           every row exact (decode: KVDEV F16 with --kvdev)
  LK_LV[p[K]]   KEEL SET, MARK, AGE: rows [4, N-64) coded after the prompt ("compress, then ask"); p = keys coded after
                RoPE (arm B), pK = post-RoPE with the key mean kept in its top-K RoPE pairs only (arm E)
  for each fact: FWD the question but its last token, FWD that token (its query is the one that predicts the answer),
  KEEL SCORE (per layer: sd of scale*q.(k_coded - k_exact) over every head and coded row, and relative to sd(score)),
  back one token, GEN the answer greedily (KVDEV KEEL with --kvdev), then REWIND, SETPOS, AGE again for the next fact.
Results per arm and depth (exact 5/5 digits), McNemar against the first KEEL spec (arm A) on the same items, and the
mean per-layer score error. Every item is saved to --json, so an interrupted run keeps what it has (re-run resumes).

  python recall32k.py --cube target\release\cube.exe --vault data\vaults\X --wikitext ...\wikitext2_test.parquet
        --specs 8_3,8_3p,8_3p8 [--contexts 8] [--tokens 32768] [--template harmony|raw] [--gpu] [--kvdev] [--kv16]
        [--depths 0.02,0.2,0.4,0.6,0.8,0.97] [--log recall32k_results.txt] [--json recall32k_items.json]
"""
import argparse, datetime, json, math, os, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_engine import CUES, HARMONY_SYS, QUESTIONS, Serve, spec_bits  # noqa: E402


def keel_spec(spec):
    """8_3 -> 8,3 ; 8_3p -> 8,3,post ; 8_3p8 -> 8,3,post8"""
    a, b = spec.split("_")
    if "p" in b:
        v, k = b.split("p")
        return f"{a},{v},post{k}"
    return f"{a},{b}"


def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    return n10, n01, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--vault", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--specs", required=True, help="KEEL arms; the first is the reference (arm A)")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--depths", default="0.02,0.2,0.4,0.6,0.8,0.97")
    ap.add_argument("--template", choices=["raw", "harmony"], default="harmony")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--kvdev", action="store_true")
    ap.add_argument("--kv16", action="store_true")
    ap.add_argument("--log", default="recall32k_results.txt")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    depths = [float(x) for x in a.depths.split(",")]
    assert len(depths) == len(CUES), "one depth per cue"
    specs = a.specs.split(",")
    arms = ["off"] + specs
    name = os.path.basename(os.path.normpath(a.vault))
    jpath = a.json or a.log.replace(".txt", "") + f"_{name}.json"

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tj = os.path.join(tempfile.gettempdir(), f"r32k_tok_{name}.json")
    subprocess.run([a.cube, "vault-file", a.vault, "tokenizer.json", tj], check=True, capture_output=True)
    tk = Tokenizer.from_file(tj)
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    filler = np.array(enc("\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())), dtype=np.int64)
    if a.template == "harmony":
        pre, post = enc(HARMONY_SYS), enc("<|end|>")
    else:
        pre, post = [], []

    def question(c):
        if a.template == "harmony":
            return enc(f"<|start|>user<|message|>{QUESTIONS[c]} Reply with the five digits only.<|end|>"
                       f"<|start|>assistant<|channel|>final<|message|>")
        return enc(f" By the way, {c}")

    def build(ci):
        rng = np.random.default_rng(777 + ci)
        facts = {c: "".join(str(d) for d in rng.integers(0, 10, 5)) for c in CUES}
        inserts = {c: enc(f" By the way, {c} {facts[c]}.") for c in CUES}
        nfill = a.tokens - len(pre) - len(post) - sum(len(x) for x in inserts.values()) - 8
        start = int(rng.integers(0, len(filler) - nfill - 10))
        fill = filler[start:start + nfill].tolist()
        # cue j sits at depth (j + ci) mod 6
        at = {CUES[j]: int(depths[(j + ci) % len(CUES)] * nfill) for j in range(len(CUES))}
        ids, last = [], 0
        for c in sorted(CUES, key=lambda c: at[c]):
            ids += fill[last:at[c]] + inserts[c]
            last = at[c]
        ids = pre + ids + fill[last:] + post
        depth_of = {c: (j + ci) % len(CUES) for j, c in enumerate(CUES)}
        return ids, facts, depth_of

    res = json.load(open(jpath)) if os.path.exists(jpath) else {}

    def out(s):
        print(s, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    errlog = a.log.replace(".txt", "") + "_engine.txt"
    cmd = [a.cube, "serve", a.vault, "--ctx", str(a.tokens + 512), "--batch", str(a.batch), "--threads", str(a.threads), "--resident-mb", "auto"]
    for flag, on in (("--gpu", a.gpu), ("--kv-dev", a.kvdev), ("--kv16", a.kv16)):
        if on:
            cmd.append(flag)
    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | KEEL recall at {a.tokens} tokens on {name} | {a.contexts} contexts x 6 facts "
        f"at depths {a.depths} | template {a.template} | arms {','.join(arms)} | compress then ask (coded after the prompt), "
        f"sinks 4, hot window 64{' | KV device' if a.kvdev else ''} ===")
    s = Serve(cmd, errlog)
    try:
        def gen(ids, n):
            s.send(f"GEN {n} 0 1 1 1 {len(ids)}")
            s.send(" ".join(map(str, ids)))
            o = []
            while True:
                l = s.line()
                if l.startswith("T "):
                    o.append(int(l.split()[1]))
                elif l.startswith("ERR"):
                    raise RuntimeError(l)
                elif l.startswith("END"):
                    return o

        for ci in range(a.contexts):
            if all(f"{ci}|{arm}" in res for arm in arms):
                continue
            ids, facts, depth_of = build(ci)
            t0 = time.time()
            s.cmd("RESET")
            s.cmd("KEEL OFF")
            if a.kvdev:
                s.cmd("KVDEV PREFILL ON")
                s.cmd("KVDEV OFF")
            pos = 0
            while pos < len(ids):
                step = min(4096, len(ids) - pos)
                if len(ids) - (pos + step) == 1:
                    step += 1   # never leave a 1-token last piece (Qwen4 snapshots sit at multi-token piece ends)
                pos = s.fwd(ids[pos:pos + step])
                print(f"  context {ci + 1}: prefill {pos}/{len(ids)} ({time.time() - t0:.0f} s)", flush=True)
            N = pos
            tp = time.time() - t0
            for arm in arms:
                key = f"{ci}|{arm}"
                if key in res:
                    continue
                items = []
                if arm != "off":
                    s.cmd(f"KEEL SET {keel_spec(arm)}")
                    s.cmd("KEEL MARK")
                    s.cmd("KEEL AGE")
                for c in CUES:
                    q = question(c)
                    sc = None
                    if arm != "off":
                        if a.kvdev:
                            s.cmd("KVDEV KEEL")
                        s.fwd(q[:-1])
                        s.fwd(q[-1:])
                        sc = s.cmd("KEEL SCORE")
                        s.cmd(f"SETPOS {N + len(q) - 1}")
                        got = tk.decode(gen(q[-1:], a.max_new))
                        if a.kvdev:
                            s.cmd("KVDEV OFF")
                        s.cmd("KEEL REWIND")
                        s.cmd(f"SETPOS {N}")
                        s.cmd("KEEL AGE")
                    else:
                        if a.kvdev:
                            s.cmd("KVDEV F16")
                        got = tk.decode(gen(q, a.max_new))
                        if a.kvdev:
                            s.cmd("KVDEV OFF")
                        s.cmd(f"SETPOS {N}")
                    d = "".join(ch for ch in got if ch.isdigit())[:5]
                    score = {}
                    if sc:
                        for part in sc.split()[2:]:
                            l, sd, rl = part.split(":")
                            score[l] = [float(sd), float(rl)]
                    items.append(dict(cue=c, depth=depth_of[c], ok=d == facts[c], digits=sum(x == y for x, y in zip(d, facts[c])),
                                      got=got, score=score))
                if arm != "off":
                    s.cmd("KEEL REWIND")
                    s.cmd("KEEL OFF")
                res[key] = items
                json.dump(res, open(jpath, "w"))
            ok = {arm: sum(i["ok"] for i in res[f"{ci}|{arm}"]) for arm in arms}
            print(f"  context {ci + 1}/{a.contexts} done: prefill {tp / 60:.0f} min, total {(time.time() - t0) / 60:.0f} min | "
                  + " ".join(f"{arm} {ok[arm]}/6" for arm in arms), flush=True)
    finally:
        s.quit()

    # report
    done = sorted({int(k.split("|")[0]) for k in res if all(f"{k.split('|')[0]}|{arm}" in res for arm in arms)})
    if not done:
        return
    out(f"{len(done)} contexts x 6 facts = {6 * len(done)} items per arm; per depth {len(done)} items")
    hdr = "arm        | b/elem | exact  | digits | " + " | ".join(f"d={d:<4}" for d in depths) + " | vs A (pts) | A-only/X-only | p"
    out(hdr)
    ref = specs[0]
    items = {arm: [it for ci in done for it in res[f"{ci}|{arm}"]] for arm in arms}
    for arm in arms:
        it = items[arm]
        ex = [i["ok"] for i in it]
        per = []
        for di in range(len(depths)):
            sub = [i["ok"] for i in it if i["depth"] == di]
            per.append(f"{sum(sub)}/{len(sub)}")
        b = spec_bits(arm.split("p")[0] if "p" in arm else arm, 64 if "gpt" in name else 256)
        vs = ""
        if arm not in ("off", ref):
            n10, n01, p = mcnemar([i["ok"] for i in items[ref]], ex)
            vs = f"{(np.mean(ex) - np.mean([i['ok'] for i in items[ref]])) * 100:+10.1f} | {n10:6d}/{n01:<6d} | {p:.3f}"
        out(f"{arm:<10} | {b:6.2f} | {np.mean(ex):6.3f} | {np.mean([i['digits'] for i in it]) / 5:6.3f} | "
            + " | ".join(f"{x:<6}" for x in per) + f" | {vs}")
    # per-depth paired tests
    for arm in specs[1:]:
        cells = []
        for di in range(len(depths)):
            ra = [i["ok"] for i in items[ref] if i["depth"] == di]
            rb = [i["ok"] for i in items[arm] if i["depth"] == di]
            n10, n01, p = mcnemar(ra, rb)
            cells.append(f"d={depths[di]}: {(np.mean(rb) - np.mean(ra)) * 100:+.0f} ({n10}/{n01})")
        out(f"  {arm} vs {ref} by depth (pts, A-only/X-only): " + "; ".join(cells))
    # score error per layer
    layers = sorted({int(l) for arm in specs for i in items[arm] for l in i["score"]})
    if layers:
        out("attention-score error per layer: sd of scale*q.(k_coded - k_exact) [relative to sd(score)], mean over items")
        out("layer | " + " | ".join(f"{arm:<17}" for arm in specs) + " | " + " | ".join(f"{arm}/{ref}" for arm in specs[1:]))
        for l in layers:
            m = {arm: np.mean([i["score"][str(l)][0] for i in items[arm] if str(l) in i["score"]]) for arm in specs}
            r = {arm: np.mean([i["score"][str(l)][1] for i in items[arm] if str(l) in i["score"]]) for arm in specs}
            out(f"{l:5d} | " + " | ".join(f"{m[arm]:.4f} [{r[arm]:.3f}]" + " " * 3 for arm in specs) + " | "
                + " | ".join(f"{m[arm] / m[ref]:.3f}" for arm in specs[1:]))
        for arm in specs[1:]:
            ratios = [np.mean([i["score"][str(l)][0] for i in items[arm] if str(l) in i["score"]]) /
                      np.mean([i["score"][str(l)][0] for i in items[ref] if str(l) in i["score"]]) for l in layers]
            out(f"  {arm}/{ref} score-error ratio over layers: mean {np.mean(ratios):.3f}, min {min(ratios):.3f}, max {max(ratios):.3f}; "
                f"layers within 5%: {sum(abs(x - 1) <= 0.05 for x in ratios)}/{len(ratios)}")


if __name__ == "__main__":
    main()
