"""test_cube_vault.py --cube <cube.exe> [--work DIR] -- proves the Python vault reader is lossless for every architecture
the packer accepts, with no download:
  1. make_hf_fixture: synthetic Hugging Face checkpoints (Llama, Qwen2, Qwen3, Qwen3-MoE, gpt-oss MXFP4)
  2. `cube pack` each one: huff4, rans4, gpt-oss also MXF4; one v8 single-file copy (`cube convert --single`)
  3. cube_vault compare: every tensor bit-identical to the source safetensors        (expect PASS)
  4. cube_vault check --decode: section + stream checksums, every tensor decodes      (expect PASS)
  5. negative control: one flipped bit in a copy                                     (expect FAIL from check and compare)
  6. export -> cube pack again -> vault.bin byte-identical to the first pack           (the export is the same checkpoint)
Exit code 0 only if every step gives its expected result."""
import argparse
import contextlib
import filecmp
import io
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_vault as cv  # noqa: E402
import make_hf_fixture  # noqa: E402


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a)
    return r, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cube', required=True)
    ap.add_argument('--work', default=None)
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix='cube_vault_test_')
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    results = []

    def expect(label, ok, detail=''):
        results.append(ok)
        print(f'  {"PASS" if ok else "FAIL"}  {label}' + (f'   {detail}' if detail and not ok else ''), flush=True)

    def pack(src, dst, *extra):
        p = subprocess.run([a.cube, 'pack', src, dst, *extra], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f'cube pack {src} failed: {(p.stdout + p.stderr)[-400:]}')

    print(f'[1] fixtures in {work}', flush=True)
    src = os.path.join(work, 'hf')
    names = make_hf_fixture.main(src)
    print('[2] cube pack', flush=True)
    vaults = []
    for n in names:
        variants = [('huff4', []), ('rans4', ['--rans4'])] + ([('mxf4', ['--mxf4'])] if n == 'gpt_oss' else [])
        for tag, extra in variants:
            d = os.path.join(work, 'vaults', f'{n}_{tag}')
            pack(os.path.join(src, n), d, *extra)
            vaults.append((d, n))
    for n, lv in (('qwen3_tied', 'q8'), ('qwen3_tied', 'q4'), ('qwen3_moe_mixed', 'q5'), ('qwen2_bias', 'q6')):
        d = os.path.join(work, 'vaults', f'{n}_{lv}')                # lossy size levels: compared against their bound
        pack(os.path.join(src, n), d, '--level', lv)
        vaults.append((d, n))
    single = os.path.join(work, 'vaults', 'qwen3_tied_single.cv8')
    p = subprocess.run([a.cube, 'convert', '--single', os.path.join(work, 'vaults', 'qwen3_tied_huff4'), single],
                       capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f'cube convert --single failed: {p.stdout + p.stderr}')
    vaults.append((single, 'qwen3_tied'))
    print(f'    {len(vaults)} vaults', flush=True)

    print('[3] compare with the source (bit for bit)', flush=True)
    for d, n in vaults:
        v = cv.Vault(d)
        ok, out = quiet(cv.cmd_compare, v, os.path.join(src, n))
        line = [l for l in out.splitlines() if l.startswith('compare')]
        expect(f'{os.path.basename(d):<28} {v.layout:<16} {line[0] if line else ""}', ok, out[-300:])

    print('[4] check --decode', flush=True)
    for d, _n in vaults:
        ok, out = quiet(cv.cmd_check, cv.Vault(d), True, False)
        full = 'CHECK PASS\n' in out or out.rstrip().endswith('CHECK PASS')
        expect(f'{os.path.basename(d)}' + ('' if full else '  (checksums not checked: pip install xxhash)'), ok, out[-300:])

    print('[5] negative control: one flipped bit must be caught', flush=True)
    bad = os.path.join(work, 'vaults', 'flipped')
    shutil.copytree(os.path.join(work, 'vaults', 'qwen2_bias_huff4'), bad)
    v = cv.Vault(bad)
    s = v.streams[0]
    with open(os.path.join(bad, 'vault.bin'), 'r+b') as f:      # last byte of the stream's data: sign/mantissa of a weight
        f.seek(s['off'] + s['size'] - 1)
        b = f.read(1)
        f.seek(s['off'] + s['size'] - 1)
        f.write(bytes([b[0] ^ 1]))
    if cv.xxhash is not None:
        ok, out = quiet(cv.cmd_check, cv.Vault(bad), False, False)
        expect('check reports the flipped bit', not ok and 'CHECKSUM MISMATCH' in out, out[-300:])
    ok, out = quiet(cv.cmd_compare, cv.Vault(bad), os.path.join(src, 'qwen2_bias'))
    expect('compare reports the flipped bit', not ok, out[-300:])

    print('[5b] negative control, lossy: one flipped code bit must break the bound', flush=True)
    badq = os.path.join(work, 'vaults', 'flipped_q4')
    shutil.copytree(os.path.join(work, 'vaults', 'qwen3_tied_q4'), badq)
    vq = cv.Vault(badq)
    t = next(t for t in vq.tensors if t['store'] == 'q4')
    s0 = vq.streams[t['stream']]
    blob = vq._sub(t['stream'], t['sub'])
    rows, cols = cv.quant_shape(blob)
    ng = -(-cols // 32)
    code0 = (16 + 2 * rows * ng + 15) & ~15                        # first code byte of the matrix
    raw = vq.read_stream(t['stream'], check=False)
    at = s0['off'] + bytes(raw).find(bytes(blob)) + code0
    with open(os.path.join(badq, 'vault.bin'), 'r+b') as f:      # top bit of code 1: value moves by 8 * scale
        f.seek(at)
        b = f.read(1)
        f.seek(at)
        f.write(bytes([b[0] ^ 0x80]))
    saved, cv.xxhash = cv.xxhash, None                            # bypass the stream checksum: test the bound check
    try:
        ok, out = quiet(cv.cmd_compare, cv.Vault(badq), os.path.join(src, 'qwen3_tied'))
    finally:
        cv.xxhash = saved
    expect('compare reports the out-of-bound weight', not ok and 'OUT OF BOUND' in out, out[-300:])

    print('[6] export -> pack again -> identical vault.bin', flush=True)
    for n, tag in (('qwen3_tied', 'huff4'), ('gpt_oss', 'huff4'), ('llama_tied_f32norm', 'rans4')):
        d = os.path.join(work, 'vaults', f'{n}_{tag}')
        exp = os.path.join(work, 'export', n)
        quiet(cv.cmd_export, cv.Vault(d), exp, 4.0)
        for fn in os.listdir(os.path.join(src, n)):                  # config.json etc. (fixtures have no tokenizer)
            if not fn.endswith('.safetensors') and not os.path.exists(os.path.join(exp, fn)):
                shutil.copy(os.path.join(src, n, fn), exp)
        again = os.path.join(work, 'repack', n)
        pack(exp, again, *(['--rans4'] if tag == 'rans4' else []))
        same = filecmp.cmp(os.path.join(d, 'vault.bin'), os.path.join(again, 'vault.bin'), shallow=False)
        expect(f'{n}_{tag}: export re-packs to the same vault.bin', same)

    n_ok = sum(results)
    print(f'TEST {"PASS" if n_ok == len(results) else "FAIL"}: {n_ok}/{len(results)}')
    if n_ok == len(results) and not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
