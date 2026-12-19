r"""census.py -- offset census of the keys: how much of each KV head's key energy sits in the mean of its pre-RoPE keys.

Per vault: RESET, KEEL OFF, then for each of two WikiText segments (different text): FWD 512 tokens -> KEEL CENSUS (the
mean KEEL would freeze from the first rows), FWD on to --tokens -> KEEL CENSUS (the mean over the whole segment).
Per full-attention layer and KV head (rows [4, N), keys un-RoPEd by the engine):
  rho        = |mu|^2 / E|k|^2                    share of key energy in the mean
  rho_frozen = (2 mu_early.mu - |mu_early|^2) / E|k|^2   energy removed by the mean frozen from the first 512 rows
  top4/top8  = share of |mu|^2 in the top-4 / top-8 RoPE pairs (within the rotated dims)
  rot        = share of |mu|^2 in the rotated dims (1 for full RoPE; Qwen4 rotates 64 of 256)
Targets (research plan): rho >= 0.5 on gpt-oss full layers; mean off for Qwen4 heads with rho < 0.2; top-8 >= 90%.

  python census.py --cube target\release\cube.exe --wikitext ...\wikitext2_test.parquet --log census_results.txt
                   --vault NAME=PATH[:gpu] [--vault ...] [--tokens 4096]
"""
import argparse, csv, datetime, os, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_engine import Serve  # noqa: E402


def read_csv(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            mu = np.array([float(x) for x in r["mu"].split()], dtype=np.float64)
            rows[(int(r["layer"]), int(r["kv_head"]))] = dict(rho=float(r["rho"]), top4=float(r["top4_pairs"]),
                                                              top8=float(r["top8_pairs"]), rot=float(r["rotated_share"]), mu=mu)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--vault", action="append", required=True, help="NAME=PATH, PATH:gpu for --gpu")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--early", type=int, default=512)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--log", default="census_results.txt")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    text = "\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())

    def out(s):
        print(s, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    out(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} | key offset census | 2 WikiText segments x {a.tokens} tokens, "
        f"rows [4, N), frozen mean from the first {a.early} rows ===")
    for spec in a.vault:
        name, path = spec.split("=", 1)
        gpu = path.endswith(":gpu")
        path = path[:-4] if gpu else path
        tj = os.path.join(tempfile.gettempdir(), f"census_tok_{name}.json")
        subprocess.run([a.cube, "vault-file", path, "tokenizer.json", tj], check=True, capture_output=True)
        tk = Tokenizer.from_file(tj)
        ids = tk.encode(text, add_special_tokens=False).ids
        segs = [ids[:a.tokens], ids[len(ids) // 2:len(ids) // 2 + a.tokens]]
        cmd = [a.cube, "serve", path, "--ctx", str(a.tokens + 64), "--batch", "128", "--threads", str(a.threads), "--resident-mb", "auto"]
        if gpu:
            cmd.append("--gpu")
        t0 = time.time()
        s = Serve(cmd, a.log.replace(".txt", "") + "_engine.txt")
        res = []
        try:
            for si, seg in enumerate(segs):
                s.cmd("RESET")
                s.cmd("KEEL OFF")
                pe = os.path.join(tempfile.gettempdir(), f"census_{name}_{si}_early.csv")
                pf = os.path.join(tempfile.gettempdir(), f"census_{name}_{si}_full.csv")
                s.fwd(seg[:a.early])
                r = s.cmd(f"KEEL CENSUS {pe} {name}")
                s.fwd(seg[a.early:])
                r = s.cmd(f"KEEL CENSUS {pf} {name}")
                res.append((read_csv(pe), read_csv(pf)))
                print(f"  {name}: segment {si + 1}/2 done ({time.time() - t0:.0f} s)", flush=True)
        finally:
            s.quit()
        keys = sorted(res[0][1])
        layers = sorted({l for l, _ in keys})
        out(f"\n{name} ({path}) | {len(layers)} full-attention layers x {len(keys) // len(layers)} KV heads | {time.time() - t0:.0f} s")
        out("layer | rho per KV head (segment 1 / segment 2)              | rho frozen (min) | top-4 | top-8 | rotated")
        allr, allf, all4, all8, allrot, cos = [], [], [], [], [], []
        for l in layers:
            hs = sorted(h for ll, h in keys if ll == l)
            r1 = [res[0][1][(l, h)]["rho"] for h in hs]
            r2 = [res[1][1][(l, h)]["rho"] for h in hs]
            fr = []
            for (early, full) in res:
                for h in hs:
                    mu, me, rho = full[(l, h)]["mu"], early[(l, h)]["mu"], full[(l, h)]["rho"]
                    ek2 = (mu @ mu) / max(rho, 1e-30)
                    fr.append((2 * me @ mu - me @ me) / ek2)
                    cos.append(me @ mu / max(np.linalg.norm(me) * np.linalg.norm(mu), 1e-30))
            t4 = [x[(l, h)]["top4"] for x in (res[0][1], res[1][1]) for h in hs]
            t8 = [x[(l, h)]["top8"] for x in (res[0][1], res[1][1]) for h in hs]
            rot = [x[(l, h)]["rot"] for x in (res[0][1], res[1][1]) for h in hs]
            allr += r1 + r2; allf += fr; all4 += t4; all8 += t8; allrot += rot
            cells = " ".join(f"{x:.2f}/{y:.2f}" for x, y in zip(r1, r2))
            out(f"{l:5d} | {cells:<52} | {min(fr):16.2f} | {np.mean(t4):5.2f} | {np.mean(t8):5.2f} | {np.mean(rot):7.2f}")
        allr, all8 = np.array(allr), np.array(all8)
        out(f"summary: rho mean {allr.mean():.2f}, median {np.median(allr):.2f}, min {allr.min():.2f}, max {allr.max():.2f}; "
            f"heads with rho >= 0.5: {(allr >= 0.5).mean() * 100:.0f}%, rho < 0.2: {(allr < 0.2).mean() * 100:.0f}% | "
            f"frozen-mean capture min {min(allf):.2f} (cos(mu_early, mu) min {min(cos):.3f}) | "
            f"top-8 pairs mean {all8.mean():.2f}, min {all8.min():.2f}, >= 0.90 for {(all8 >= 0.9).mean() * 100:.0f}% | "
            f"rotated share mean {np.mean(allrot):.2f}")


if __name__ == "__main__":
    main()
