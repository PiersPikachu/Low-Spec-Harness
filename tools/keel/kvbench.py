r"""kvbench.py -- decode speed of the KV device (`cube serve --kv-dev`) against the CPU `--kv16` path, on a real vault.

One engine (--kv16 --gpu --kv-dev, so every mode shares the same expert tiers and the same prompt). The prompt is
WikiText, grown in place: 2K, then 8K, then 32K tokens (prompt attention runs on the KV device). At each length, every
mode decodes the same continuation (greedy, from the prompt's last token), then the position goes back:
  kv16 CPU   KVDEV OFF                    - the harness's f16 cache, attention on the CPU (the baseline)
  f16 GPU    KVDEV F16                    - same rows, split-K attention on the GPU
  KEEL CPU   KEEL SET, AGE, KVDEV OFF     - KEEL-coded cache, dequantized rows, attention on the CPU (reference)
  KEEL GPU   KEEL SET, AGE, KVDEV KEEL    - attention from the packed codes; sinks + last 64 tokens exact (fp16)
tok/s is the serve S line (decode only); attn ms/tok is the engine's attention time per token (all 24 layers; the 12
sliding-window layers stay on the CPU in every mode). "same" = how many of the generated tokens equal the reference
mode's (kv16 CPU for f16 GPU, KEEL CPU for KEEL GPU) before the first difference.
Preflight: prompt attention on the device vs on the CPU (512 tokens, then 16 greedy tokens must match).

  python kvbench.py --cube target\release\cube.exe --vault data\vaults\X --wikitext ...\wikitext2_test.parquet
                    [--contexts 2048,8192,32768] [--tokens 32] [--specs 8_3,16_4] [--log kvbench_results.txt]
--specs: LK_LV, with a trailing p (8_3p) for keys coded after RoPE (decoded on tensor cores).
"""
import argparse, datetime, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_engine import Serve  # noqa: E402


def gen(s, last, n):
    """GEN n greedy tokens from prompt [last]: (tokens, S-line fields)"""
    s.send(f"GEN {n} 0 1 1 1 1")
    s.send(str(last))
    out, st = [], {}
    while True:
        l = s.line()
        if l.startswith("T "):
            out.append(int(l.split()[1]))
        elif l.startswith("S "):
            st = dict(kv.split("=", 1) for kv in l.split()[1:])
        elif l.startswith("ERR"):
            raise RuntimeError(l)
        elif l.startswith("END"):
            return out, st


def same(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--vault", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--contexts", default="2048,8192,32768")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--specs", default="8_3,16_4")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--log", default="kvbench_results.txt")
    ap.add_argument("--no-keel-cpu", action="store_true", help="skip the KEEL CPU reference runs")
    a = ap.parse_args()
    os.environ["NVME_IGNORE_EOS"] = "1"   # every run decodes the full --tokens

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tj = os.path.join(tempfile.gettempdir(), "kvbench_tokenizer.json")
    subprocess.run([a.cube, "vault-file", a.vault, "tokenizer.json", tj], check=True, capture_output=True)
    tk = Tokenizer.from_file(tj)
    ctxs = sorted(int(x) for x in a.contexts.split(","))
    text = "\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())
    ids = tk.encode(text, add_special_tokens=False).ids
    while len(ids) < ctxs[-1] + 1:
        ids = ids + ids
    name = os.path.basename(os.path.normpath(a.vault))

    def out(s):
        print(s, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    errlog = a.log.replace(".txt", "") + "_engine.txt"
    cmd = [a.cube, "serve", a.vault, "--ctx", str(ctxs[-1] + 256), "--batch", str(a.batch), "--threads", str(a.threads),
           "--resident-mb", "auto", "--kv16", "--gpu", "--kv-dev"]
    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | KV device decode speed on {name} | contexts {ctxs} | "
        f"{a.tokens} greedy tokens per run | KEEL specs {a.specs} (sinks 4, last 64 exact) ===")
    t0 = time.time()
    s = Serve(cmd, errlog)
    print(f"engine up in {time.time() - t0:.0f} s", flush=True)
    try:
        out("  " + s.cmd("KVDEV STATS"))
        # preflight: prompt attention on the device vs the CPU
        pf = ids[:512]
        res = []
        for on in ("OFF", "ON"):
            s.cmd("RESET")
            s.cmd(f"KVDEV PREFILL {on}")
            s.cmd("KVDEV OFF")
            s.fwd(pf[:-1])
            res.append(gen(s, pf[-1], 16)[0])
        k = same(res[0], res[1])
        out(f"  preflight: prompt attention on the device vs CPU, 512 tokens: {k}/16 greedy tokens the same"
            f"{'' if k >= 12 else '  <-- CHECK'}")
        s.cmd("KVDEV PREFILL ON")
        s.cmd("RESET")
        out(f"{'context':>7} | {'mode':<13} | {'tok/s':>7} | {'ms/tok':>7} | {'attn ms/tok':>11} | {'vs kv16 CPU':>11} | same")
        pos = 0
        for L in ctxs:
            t1 = time.time()
            while pos < L:
                step = min(4096, L - pos)
                pos = s.fwd(ids[pos:pos + step])
                print(f"  prefill {pos}/{L}  ({time.time() - t1:.0f} s)", flush=True)
            out(f"  prefill to {L}: {time.time() - t1:.0f} s")
            last = ids[L - 1]

            def run(mode, n=a.tokens):
                s.cmd(f"SETPOS {L - 1}")
                s.cmd(f"KVDEV {mode}")
                r = gen(s, last, n)
                s.cmd(f"SETPOS {L}")
                s.cmd("KVDEV OFF")
                return r

            run("F16", 8)  # warm the expert tiers
            base, st0 = run("OFF")
            rows = [("kv16 CPU", base, st0, None)]
            tf, stf = run("F16")
            rows.append(("f16 GPU", tf, stf, base))
            for spec in a.specs.split(","):
                post = spec.endswith("p")   # e.g. 8_3p: keys coded after RoPE (tensor-core kernel)
                lk, lv = spec.rstrip("p").split("_")
                s.cmd(f"KEEL SET {lk},{lv}{',post' if post else ''}")
                s.cmd("KEEL MARK")
                ref = None
                if not a.no_keel_cpu:
                    age = s.cmd("KEEL AGE")
                    tc, stc = run("OFF")
                    rows.append((f"KEEL {lk}/{lv}{'p' if post else ''} CPU", tc, stc, None))
                    ref = tc
                    s.cmd("KEEL REWIND")
                    s.cmd(f"SETPOS {L}")
                age = s.cmd("KEEL AGE")
                tg, stg = run("KEEL")
                rows.append((f"KEEL {lk}/{lv}{'p' if post else ''} GPU", tg, stg, ref))
                s.cmd("KEEL REWIND")
                s.cmd("KEEL OFF")
                s.cmd(f"SETPOS {L}")
                print("  " + age, flush=True)
            b0 = float(st0.get("tok_s", "nan"))
            for nm, toks, st, ref in rows:
                ts = float(st.get("tok_s", "nan"))
                sm = f"{same(toks, ref)}/{len(toks)}" if ref is not None else ""
                out(f"{L:>7} | {nm:<13} | {ts:7.3f} | {float(st.get('ms_tok', 'nan')):7.0f} | "
                    f"{float(st.get('attn_ms_tok', 'nan')):11.1f} | {ts / b0:10.2f}x | {sm}")
            st = s.cmd("KVDEV STATS")
            out("  " + st)
            if "fallbacks 0 " not in st:
                out("  NOTE: some decode steps fell back to the CPU (see fallbacks above)")
        out(f"  total {(time.time() - t0) / 60:.0f} min")
    finally:
        s.quit()


if __name__ == "__main__":
    main()
