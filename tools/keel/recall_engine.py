r"""recall_engine.py -- KEEL's query-hidden recall test on a real vault, through `cube serve` (CPU engine + KEEL hook).

The same test as Desktop\AI\Compression\keel.py (same seeds, same six "facts said in passing", same cue), with the
target model's own tokenizer and the harness engine instead of PyTorch:
  per context: RESET, FWD the context (KEEL codes rows as they leave the hot window), KEEL MARK, then for each fact:
  GEN 8 greedy tokens after " By the way, <cue>", KEEL REWIND, SETPOS back to the context end.
Exact = all 5 digits right. Each config runs every context, then the next config starts.

  python recall_engine.py --cube target\release\cube.exe --vault data\vaults\X --wikitext ...\wikitext2_test.parquet
         [--contexts 24] [--specs off,16_8,16_4,8_4,4_4,4_3,3_3,2_2] [--head-dim 64] [--gpu] [--threads 14]
         [--template raw|harmony] [--ask cue|question] [--max-new N] [--show N] [--log results.txt]
--template harmony (gpt-oss): the context is a user message (compressed first); then either a new user turn asking for
the number (--ask question, the default there) or the assistant's final channel prefilled with " By the way, <cue>"
(--ask cue). --show N prints the first N answers of each config.
Spec names: off = KEEL off (exact cache); LK_LV = Lloyd-Max levels for keys / values (0 = exact); uDK_uDV = uniform steps;
a trailing p (8_3p) codes the keys after RoPE (y = H(k_post - R_p mu), the tensor-core decode format).
"""
import argparse, datetime, math, os, subprocess, sys, tempfile, threading, time
import numpy as np

CUES = ["the gym locker code is", "Maria's flight number is", "the wifi PIN is", "my bike lock combination is",
        "the parcel tracking digits are", "Dr. Okafor's room extension is"]
QUESTIONS = {c: ("What are " if c.endswith(" are") else "What is ") + c.rsplit(" ", 1)[0] + "?" for c in CUES}

# gpt-oss (harmony): the vault's chat_template.jinja rendered for one user message, reasoning low (fixed date)
HARMONY_SYS = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n"
               "Current date: 2026-12-15\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. "
               "Channel must be included for every message.<|end|><|start|>user<|message|>")


class Serve:
    def __init__(self, cmd, errlog):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(errlog, "a"), text=True, bufsize=1)
        while self.line() != "READY":
            pass

    def line(self):
        l = self.p.stdout.readline()
        if not l:
            raise RuntimeError("engine exited (see the engine log)")
        return l.rstrip("\n")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def cmd(self, s):
        self.send(s)
        r = self.line()
        if r.startswith("ERR"):
            raise RuntimeError(f"{s!r} -> {r}")
        return r

    def fwd(self, ids):
        self.send(f"FWD {len(ids)}")
        self.send(" ".join(map(str, ids)))
        while True:
            l = self.line()
            if l.startswith("ERR"):
                raise RuntimeError(l)
            if l.startswith("END"):
                return int(l.split()[-1])

    def gen(self, ids, n):
        self.send(f"GEN {n} 0 1 1 1 {len(ids)}")
        self.send(" ".join(map(str, ids)))
        out = []
        while True:
            l = self.line()
            if l.startswith("T "):
                out.append(int(l.split()[1]))
            elif l.startswith("ERR"):
                raise RuntimeError(l)
            elif l.startswith("END"):
                return out

    def quit(self):
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def spec_bits(spec, hd):
    """warm-tier bits per K/V element: codes + one fp16 scale per head vector (sinks + hot window not counted)."""
    if spec == "off":
        return 16.0
    b = []
    for x in spec.rstrip("p").split("_"):
        if x.startswith("u"):
            b.append(float("nan"))           # entropy-coded rate: measured separately (rd.py)
        else:
            L = int(x)
            b.append(16.0 if L == 0 else math.log2(L) + 16.0 / hd)
    return sum(b) / 2


def build(tok_encode, filler, rng, nfill=2600):
    fill = filler[rng.integers(0, len(filler) - nfill - 10):][:nfill].tolist()
    facts = {c: "".join(str(d) for d in rng.integers(0, 10, 5)) for c in CUES}
    spots = sorted(rng.choice(np.arange(100, nfill - 200), size=len(CUES), replace=False))
    ids, last = [], 0
    for c, sp in zip(CUES, spots):
        ids += fill[last:sp]
        ids += tok_encode(f" By the way, {c} {facts[c]}.")
        last = sp
    ids += fill[last:]
    return ids, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--vault", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--contexts", type=int, default=24)
    ap.add_argument("--specs", default="off,16_8,16_4,8_4,4_4,4_3,3_3,2_2")
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nfill", type=int, default=2600, help="WikiText tokens per context before the facts")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--log", default="keel_target_results.txt")
    ap.add_argument("--template", choices=["raw", "harmony"], default="raw")
    ap.add_argument("--ask", choices=["cue", "question"], default=None)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tj = os.path.join(tempfile.gettempdir(), "keel_tokenizer.json")
    subprocess.run([a.cube, "vault-file", a.vault, "tokenizer.json", tj], check=True, capture_output=True)
    tk = Tokenizer.from_file(tj)
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    filler = np.array(enc("\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())), dtype=np.int64)
    seeds = np.random.default_rng(1234).integers(0, 1 << 30, a.contexts)
    ask = a.ask or ("question" if a.template == "harmony" else "cue")
    max_new = a.max_new or (16 if a.template == "harmony" else 8)
    if a.template == "harmony":
        for t in ("<|start|>", "<|message|>", "<|end|>", "<|channel|>"):
            if tk.token_to_id(t) is None:
                sys.exit(f"--template harmony: the tokenizer has no {t} (not a gpt-oss vault?)")
        pre, post = enc(HARMONY_SYS), enc("<|end|>")
    else:
        pre, post = [], []

    def query(c):
        if a.template == "raw":
            return enc(f" By the way, {c}")
        if ask == "cue":
            return enc(f"<|start|>assistant<|channel|>final<|message|>By the way, {c}")
        return enc(f"<|start|>user<|message|>{QUESTIONS[c]} Reply with the five digits only.<|end|>"
                   f"<|start|>assistant<|channel|>final<|message|>")

    ctxs = []
    for sd in seeds:
        ids, facts = build(enc, filler, np.random.default_rng(int(sd)), a.nfill)
        ids = pre + ids + post
        if len(ids) % a.batch == 1:   # a last 1-token chunk leaves no Qwen4 snapshot at the context end
            ids = ids[1:]
        ctxs.append((ids, facts))
    name = os.path.basename(os.path.normpath(a.vault))

    def out(s):
        print(s, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    errlog = a.log.replace(".txt", "") + "_engine.txt"
    cmd = [a.cube, "serve", a.vault, "--ctx", "4096", "--batch", str(a.batch), "--threads", str(a.threads), "--resident-mb", "auto"]
    if a.gpu:
        cmd.append("--gpu")
    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | KEEL recall on {name} | {a.contexts} contexts x 6 facts, "
        f"~{int(np.mean([len(c[0]) for c in ctxs]))} tokens, question after compression | sinks 4, hot window 64 | "
        f"template {a.template}, ask {ask}, {max_new} new tokens{' | gpu' if a.gpu else ''} ===")
    out(f"{'config':<10} | exact 5/5 | digits | warm b/elem | x vs bf16 | min")
    s = Serve(cmd, errlog)
    try:
        for spec in a.specs.split(","):
            t0 = time.time()
            s.cmd("RESET")
            if spec == "off":
                s.cmd("KEEL OFF")
            else:
                # a trailing p (8_3p): keys coded after RoPE, y = H(k_post - R_p mu)
                kpost = spec.endswith("p")
                s.cmd("KEEL SET " + ",".join(spec.rstrip("p").split("_")) + (",post" if kpost else ""))
            ex = dg = n = shown = 0
            t_fwd = t_gen = 0.0
            for ci, (ids, facts) in enumerate(ctxs):
                s.cmd("RESET")
                t1 = time.time()
                N = s.fwd(ids)
                t_fwd += time.time() - t1
                if spec != "off":
                    s.cmd("KEEL MARK")
                for c in CUES:
                    t1 = time.time()
                    got = tk.decode(s.gen(query(c), max_new))
                    t_gen += time.time() - t1
                    digits = "".join(ch for ch in got if ch.isdigit())[:5]
                    ex += digits == facts[c]
                    dg += sum(x == y for x, y in zip(digits, facts[c]))
                    n += 1
                    if shown < a.show:
                        shown += 1
                        out(f"    [{spec}] want {facts[c]}  got {got!r}")
                    if spec != "off":
                        s.cmd("KEEL REWIND")
                    s.cmd(f"SETPOS {N}")
                el = time.time() - t0
                print(f"  {spec}: context {ci + 1}/{len(ctxs)}  exact so far {ex}/{n}  ({el / 60:.1f} min: prefill "
                      f"{t_fwd / (ci + 1):.0f} s + answers {t_gen / (ci + 1):.0f} s per context, "
                      f"~{el / (ci + 1) * (len(ctxs) - ci - 1) / 60:.0f} min left for this config)", flush=True)
            b = spec_bits(spec, a.head_dim)
            out(f"{spec:<10} | {ex / n:9.3f} | {dg / (5 * n):6.3f} | {b:11.3f} | {16 / b:8.2f}x | {(time.time() - t0) / 60:.0f}")
    finally:
        s.quit()


if __name__ == "__main__":
    main()
