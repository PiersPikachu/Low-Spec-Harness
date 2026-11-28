"""vault_headroom.py -- READ-ONLY: is there lossless headroom in bf16 weights beyond what huff4/rans4 use?

huff4/rans4 code the exponent byte with an order-0 model per matrix; sign+mantissa (sm) is stored raw.
This measures, on real HF bf16 tensors, the entropy in bits/weight of:
  order-0 exponent (what the codecs reach), exponent given previous exponent in the row,
  exponent given the exponent above (previous row, same column), sm raw (8), sm given exponent.
A conditional entropy well below order-0 = a real next step for the vault codec. ~equal = no headroom.
Usage: python vault_headroom.py <hf_model_dir> [max_tensors]
"""
import sys, os, json, struct
import numpy as np


def tensors(model_dir):
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith('.safetensors'):
            continue
        p = os.path.join(model_dir, fn)
        with open(p, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(n))
        for name, t in hdr.items():
            if name != '__metadata__' and t['dtype'] == 'BF16' and len(t['shape']) == 2:
                yield p, 8 + n, name, t


def H(counts):
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def Hcond(ctx, sym, nctx):
    """H(sym | ctx) for byte-valued sym, ctx in [0, nctx)."""
    joint = np.bincount(ctx.astype(np.int64) * 256 + sym, minlength=nctx * 256).reshape(nctx, 256)
    tot = joint.sum()
    return sum(row.sum() / tot * H(row) for row in joint if row.sum())


def measure(path, base, t):
    r, c = t['shape']
    lo, hi = t['data_offsets']
    u = np.fromfile(path, dtype='<u2', count=(hi - lo) // 2, offset=base + lo).reshape(r, c)
    e = ((u >> 7) & 0xFF).astype(np.uint8)                    # bf16 exponent byte
    sm = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)    # sign bit 7 + mantissa 0-6
    h0 = H(np.bincount(e.ravel(), minlength=256))
    h_left = Hcond(e[:, :-1].ravel(), e[:, 1:].ravel(), 256)  # exponent | left neighbour
    h_up = Hcond(e[:-1, :].ravel(), e[1:, :].ravel(), 256)    # exponent | row above
    h_sm = H(np.bincount(sm.ravel(), minlength=256))
    h_sm_e = Hcond(e.ravel(), sm.ravel(), 256)                # sm | exponent
    distinct = int((np.bincount(e.ravel(), minlength=256) > 0).sum())
    return {'n': r * c, 'e0': h0, 'e_left': h_left, 'e_up': h_up,
            'sm': h_sm, 'sm_e': h_sm_e, 'distinct_e': distinct}


def main():
    model_dir = sys.argv[1]
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    allt = list(tensors(model_dir))
    step = max(1, len(allt) // cap)
    pick = allt[::step][:cap]                                  # spread across the model
    print(f'{len(allt)} bf16 matrices, sampling {len(pick)}')
    print(f'{"tensor":<44} {"Mweights":>8} {"e0":>5} {"e|left":>6} {"e|up":>5} {"sm":>5} {"sm|e":>5} {"#e":>3}')
    tot = {k: 0.0 for k in ('e0', 'e_left', 'e_up', 'sm', 'sm_e')}
    N = 0
    for path, base, name, t in pick:
        m = measure(path, base, t)
        N += m['n']
        for k in tot:
            tot[k] += m[k] * m['n']
        print(f'{name[-44:]:<44} {m["n"] / 1e6:>8.2f} {m["e0"]:>5.3f} {m["e_left"]:>6.3f} '
              f'{m["e_up"]:>5.3f} {m["sm"]:>5.3f} {m["sm_e"]:>5.3f} {m["distinct_e"]:>3}')
    w = {k: v / N for k, v in tot.items()}
    best_e = min(w['e0'], w['e_left'], w['e_up'])
    now = w['e0'] + 8.0                       # huff4/rans4: order-0 exponent + raw sm byte
    best = best_e + w['sm_e']
    print(f'\nweighted over {N / 1e6:.1f} M weights (bits per weight):')
    print(f'  exponent  order-0 {w["e0"]:.3f} | given left {w["e_left"]:.3f} | given up {w["e_up"]:.3f}')
    print(f'  sign+mant raw 8.000 | entropy {w["sm"]:.3f} | given exponent {w["sm_e"]:.3f}')
    print(f'  codec now ~{now:.3f} b/w   best context model ~{best:.3f} b/w   '
          f'headroom {(1 - best / now) * 100:.2f}% of vault bytes (before model-table cost)')


if __name__ == '__main__':
    main()
