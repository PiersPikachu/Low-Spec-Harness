r"""rebuild_recall.py -- does the GPU layer-major rebuild change the answers?

The same 32K-token contexts as recall32k.py (same seeds, same six facts at the same depths, harmony question prompt).
Per context and mode (fast, precise) the cache is built by serve REBUILD, then each fact is asked and answered greedily
with every row exact (no KEEL), rolling back to the end of the context between questions. The reference is the "off"
arm of the earlier recall32k run (the engine's normal prefill), read from its json: same items, same questions.

Results: exact 5/5 digits per mode and depth, McNemar against the prefill on the same items, and how often each mode's
five digits equal the prefill's (and each other's), right or wrong.

  python rebuild_recall.py --cube target\release\cube.exe --vault data\vaults\vault_gpt-oss-20b_mxf2
        --wikitext ...\wikitext2_test.parquet --ref ...\recall32k_results_vault_gpt-oss-20b_mxf2.json
        [--modes fast,precise] [--contexts 8] [--tokens 32768] [--log rebuild_recall_results.txt]
"""
import argparse, datetime, json, math, os, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_engine import CUES, HARMONY_SYS, QUESTIONS, Serve  # noqa: E402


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
    ap.add_argument("--ref", required=True, help="recall32k json with the 'off' arm")
    ap.add_argument("--modes", default="fast,precise")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--depths", default="0.02,0.2,0.4,0.6,0.8,0.97")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--expert-mb", type=int, default=5000)
    ap.add_argument("--log", default="rebuild_recall_results.txt")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    depths = [float(x) for x in a.depths.split(",")]
    modes = a.modes.split(",")
    name = os.path.basename(os.path.normpath(a.vault))
    jpath = a.json or a.log.replace(".txt", "") + f"_{name}.json"
    ref = json.load(open(a.ref))

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tj = os.path.join(tempfile.gettempdir(), f"rbrc_tok_{name}.json")
    subprocess.run([a.cube, "vault-file", a.vault, "tokenizer.json", tj], check=True, capture_output=True)
    tk = Tokenizer.from_file(tj)
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    filler = np.array(enc("\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())), dtype=np.int64)
    pre, post = enc(HARMONY_SYS), enc("<|end|>")

    def question(c):
        return enc(f"<|start|>user<|message|>{QUESTIONS[c]} Reply with the five digits only.<|end|>"
                   f"<|start|>assistant<|channel|>final<|message|>")

    # recall32k.py's build(), unchanged: same contexts, facts and depths for the same index
    def build(ci):
        rng = np.random.default_rng(777 + ci)
        facts = {c: "".join(str(d) for d in rng.integers(0, 10, 5)) for c in CUES}
        inserts = {c: enc(f" By the way, {c} {facts[c]}.") for c in CUES}
        nfill = a.tokens - len(pre) - len(post) - sum(len(x) for x in inserts.values()) - 8
        start = int(rng.integers(0, len(filler) - nfill - 10))
        fill = filler[start:start + nfill].tolist()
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
    cmd = [a.cube, "serve", a.vault, "--ctx", str(a.tokens + 512), "--batch", "128", "--threads", str(a.threads), "--kv16",
           "--expert-mb", str(a.expert_mb)]
    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | answers from a GPU-rebuilt cache, {a.tokens} tokens, {name} | "
        f"{a.contexts} contexts x 6 facts | modes {','.join(modes)} | reference: the prefill's 'off' arm in {os.path.basename(a.ref)} ===")
    s = Serve(cmd, errlog)
    try:
        for ci in range(a.contexts):
            if f"{ci}|off" not in ref:
                out(f"context {ci}: no reference in {a.ref}, skipped")
                continue
            if all(f"{ci}|{m}" in res for m in modes):
                continue
            ids, facts, depth_of = build(ci)
            # the reference answered these exact facts: a different build would show here
            if [it["cue"] for it in ref[f"{ci}|off"]] != list(CUES) or any(
                    it["depth"] != depth_of[it["cue"]] for it in ref[f"{ci}|off"]):
                raise RuntimeError(f"context {ci}: reference items do not match this build")
            for m in modes:
                key = f"{ci}|{m}"
                if key in res:
                    continue
                t0 = time.time()
                s.cmd("RESET")
                s.send(f"REBUILD {m} {len(ids)}")
                s.send(" ".join(map(str, ids)))
                r = s.line()
                if not r.startswith("RB "):
                    raise RuntimeError(f"REBUILD -> {r}")
                ms, N = float(r.split()[1]), int(r.split()[2])
                items = []
                for c in CUES:
                    got = tk.decode(s.gen(question(c), a.max_new))
                    s.cmd(f"SETPOS {N}")
                    d = "".join(ch for ch in got if ch.isdigit())[:5]
                    items.append(dict(cue=c, depth=depth_of[c], ok=d == facts[c], digits=sum(x == y for x, y in zip(d, facts[c])),
                                      got=got, rebuild_ms=ms))
                res[key] = items
                json.dump(res, open(jpath, "w"))
                print(f"  context {ci + 1}/{a.contexts} {m}: rebuild {ms / 1e3:.1f} s, answers {time.time() - t0 - ms / 1e3:.0f} s, "
                      f"{sum(i['ok'] for i in items)}/6", flush=True)
    finally:
        s.quit()

    done = [ci for ci in range(a.contexts) if f"{ci}|off" in ref and all(f"{ci}|{m}" in res for m in modes)]
    if not done:
        return
    arms = ["off"] + modes
    items = {"off": [it for ci in done for it in ref[f"{ci}|off"]]}
    for m in modes:
        items[m] = [it for ci in done for it in res[f"{ci}|{m}"]]
    out(f"{len(done)} contexts x 6 facts = {6 * len(done)} items per arm; per depth {len(done)} items; off = the engine's prefill (earlier run)")
    out("arm        | exact  | digits | " + " | ".join(f"d={d:<4}" for d in depths) + " | vs off (pts) | off-only/X-only | p     | same 5 digits as off")
    dig = lambda it: "".join(ch for ch in it["got"] if ch.isdigit())[:5]
    for arm in arms:
        it = items[arm]
        ex = [i["ok"] for i in it]
        per = [f"{sum(i['ok'] for i in it if i['depth'] == di)}/{sum(1 for i in it if i['depth'] == di)}" for di in range(len(depths))]
        vs = ""
        if arm != "off":
            n10, n01, p = mcnemar([i["ok"] for i in items["off"]], ex)
            same = sum(dig(x) == dig(y) for x, y in zip(items["off"], it))
            vs = f" | {(np.mean(ex) - np.mean([i['ok'] for i in items['off']])) * 100:+12.1f} | {n10:8d}/{n01:<6d} | {p:.3f} | {same}/{len(it)}"
        out(f"{arm:<10} | {np.mean(ex):6.3f} | {np.mean([i['digits'] for i in it]) / 5:6.3f} | " + " | ".join(f"{x:<6}" for x in per) + vs)
    if len(modes) == 2:
        x, y = items[modes[0]], items[modes[1]]
        out(f"  {modes[0]} vs {modes[1]}: same 5 digits on {sum(dig(p) == dig(q) for p, q in zip(x, y))}/{len(x)} items, "
            f"same right/wrong on {sum(p['ok'] == q['ok'] for p, q in zip(x, y))}/{len(x)}")
    rb = [i["rebuild_ms"] for m in modes for i in items[m][::6]]
    out(f"  rebuild time per context: mean {np.mean(rb) / 1e3:.1f} s")


if __name__ == "__main__":
    main()
