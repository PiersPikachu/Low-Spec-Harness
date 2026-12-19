r"""ledgerbench.py -- the price of KEEL's lossless guarantee: how long the streaming engine takes to rebuild an exact
KV cache from the token ledger (a full re-prefill), on a real vault.

Per --batches value, one engine (--kv16 --gpu --kv-dev, as kvbench; --batch = tokens per forward pass):
  1. determinism (first batch only): the same 2,048-token prefill twice -> logits of the next token bit-identical?
     (the ledger rebuilds the cache only if a re-prefill is deterministic). And prompt attention on the KV device vs
     on the CPU at 2,048 tokens: relative logit difference (the two rebuild paths are not bit-identical to each other).
  2. the full re-prefill: RESET, then the 32,768-token ledger through FWD in 4,096-token pieces, prompt attention on
     the KV device. Wall time per piece and total.
  3. (first batch only, --cpu-upto > 0) the same with prompt attention on the CPU (no KV device), up to --cpu-upto
     tokens; the per-piece times are fit to a + b * position (CPU attention per token grows with position) and summed
     out to the full ledger - an EXTRAPOLATION, marked as such.

  python ledgerbench.py --cube target\release\cube.exe --vault data\vaults\X --wikitext ...\wikitext2_test.parquet
                        [--tokens 32768] [--batches 128,512] [--cpu-upto 8192] [--log ledger_results.txt]
"""
import argparse, datetime, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_engine import Serve  # noqa: E402


def fwd_timed(s, ids):
    """FWD ids: (engine ms, position after)"""
    s.send(f"FWD {len(ids)}")
    s.send(" ".join(map(str, ids)))
    ms = None
    while True:
        l = s.line()
        if l.startswith("F "):
            ms = float(l.split()[1])
        elif l.startswith("ERR"):
            raise RuntimeError(l)
        elif l.startswith("END"):
            return ms, int(l.split()[-1])


def logits(s, ids):
    s.send(f"LOGITS {len(ids)}")
    s.send(" ".join(map(str, ids)))
    while True:
        l = s.line()
        if l.startswith("L"):
            v = l.split()[1:]
            while not s.line().startswith("END"):   # the server ends LOGITS with an END line
                pass
            return v
        if l.startswith("ERR"):
            raise RuntimeError(l)


def rel(a, b):
    import numpy as np
    x, y = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--vault", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--batches", default="128,512")
    ap.add_argument("--cpu-upto", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--piece", type=int, default=4096)
    ap.add_argument("--log", default="ledger_results.txt")
    ap.add_argument("--no-gpu", action="store_true", help="test the driver without a GPU (no KV device)")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tj = os.path.join(tempfile.gettempdir(), "ledger_tokenizer.json")
    subprocess.run([a.cube, "vault-file", a.vault, "tokenizer.json", tj], check=True, capture_output=True)
    tk = Tokenizer.from_file(tj)
    text = "\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())
    ids = tk.encode(text, add_special_tokens=False).ids
    while len(ids) < a.tokens + 1:
        ids = ids + ids
    ledger = ids[:a.tokens]
    name = os.path.basename(os.path.normpath(a.vault))
    vocab = tk.get_vocab_size()

    def out(s):
        print(s, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    errlog = a.log.replace(".txt", "") + "_engine.txt"
    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | ledger re-prefill on {name} | {a.tokens} tokens "
        f"(ledger {a.tokens * 4 / 1024:.0f} KB as u32 ids, vocab {vocab}) | batches {a.batches} ===")
    t_all = time.time()
    for bi, b in enumerate(int(x) for x in a.batches.split(",")):
        cmd = [a.cube, "serve", a.vault, "--ctx", str(a.tokens + 256), "--batch", str(b), "--threads", str(a.threads),
               "--resident-mb", "auto", "--kv16"] + ([] if a.no_gpu else ["--gpu", "--kv-dev"])
        t0 = time.time()
        s = Serve(cmd, errlog)
        cmd_ = s.cmd

        def kv(c):
            if a.no_gpu:
                return "(no KV device)"
            return cmd_(c)
        out(f"batch {b}: engine up in {time.time() - t0:.0f} s")
        try:
            if bi == 0:
                pf = ledger[:min(2048, a.tokens)]
                res = []
                for rep, pre in ((0, "ON"), (1, "ON"), (2, "OFF")):
                    s.cmd("RESET")
                    kv(f"KVDEV PREFILL {pre}")
                    s.fwd(pf[:-1])
                    res.append(logits(s, pf[-1:]))
                    s.cmd("RESET")
                same = res[0] == res[1]
                out(f"  determinism: 2,048-token prefill twice -> next-token logits {'bit-identical' if same else 'DIFFER'}"
                    f" ({len(res[0])} values){'' if same else f', rel diff {rel(res[0], res[1]):.2e}'}")
                out(f"  KV-device vs CPU prompt attention at 2,048 tokens: logits rel diff {rel(res[0], res[2]):.2e}, "
                    f"top token {'same' if res[0].index(max(res[0], key=float)) == res[2].index(max(res[2], key=float)) else 'DIFFERENT'}")
            kv("KVDEV PREFILL ON")
            s.cmd("RESET")
            pos, tot, line = 0, 0.0, []
            t1 = time.time()
            while pos < a.tokens:
                n = min(a.piece, a.tokens - pos)
                ms, pos = fwd_timed(s, ledger[pos:pos + n])
                tot += ms
                line.append(f"{ms / 1e3:.0f}")
                print(f"  re-prefill {pos}/{a.tokens}: {ms / 1e3:.0f} s for this piece, {tot / 1e3:.0f} s so far", flush=True)
            wall = time.time() - t1
            out(f"  FULL RE-PREFILL, batch {b}, prompt attention on the KV device: {tot / 1e3:.0f} s "
                f"({tot / 6e4:.1f} min, {a.tokens / (tot / 1e3):.1f} tok/s; wall {wall:.0f} s) | per {a.piece}-token piece (s): {' '.join(line)}")
            out("  " + kv("KVDEV STATS"))
            if bi == 0 and a.cpu_upto > 0:
                s.cmd("RESET")
                kv("KVDEV PREFILL OFF")
                step = 2048
                pos, pts = 0, []
                while pos < a.cpu_upto:
                    n = min(step, a.cpu_upto - pos)
                    ms, p2 = fwd_timed(s, ledger[pos:pos + n])
                    pts.append(((pos + p2) / 2, ms / n))  # (mid position, ms per token)
                    print(f"  CPU-attention prefill {p2}/{a.cpu_upto}: {ms / 1e3:.0f} s for this piece", flush=True)
                    pos = p2
                meas = sum(ms * step for _, ms in pts) / 1e3
                # least squares: ms/token = a + b * mid position
                import numpy as np
                X = np.array([[1.0, m] for m, _ in pts])
                y = np.array([t for _, t in pts])
                (ca, cb), *_ = np.linalg.lstsq(X, y, rcond=None)
                est = sum((ca + cb * (p + 0.5)) for p in range(a.tokens)) / 1e3
                out(f"  CPU prompt attention: {meas:.0f} s measured to {a.cpu_upto} tokens "
                    f"(ms/token at piece middles: {', '.join(f'{m:.0f}:{t:.0f}' for m, t in pts)}); fit {ca:.1f} + "
                    f"{cb * 1000:.2f} ms per 1,000 positions -> EXTRAPOLATED full {a.tokens}-token re-prefill {est:.0f} s "
                    f"({est / 60:.0f} min)")
                kv("KVDEV PREFILL ON")
        finally:
            s.quit()
    out(f"  total {(time.time() - t_all) / 60:.0f} min")


if __name__ == "__main__":
    main()
