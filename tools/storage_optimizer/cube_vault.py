"""cube_vault.py -- read and decode cube vaults in Python (stdlib + numpy), for any model the packer accepts.

A cube vault is the lossless format cube-harness-rs writes (`cube pack`). This module opens every layout it has used:
  v8 folder        vault_x/vault.cv8 + vault_x/vault.bin
  v8 single file   vault_x/vault.cv8 or x.cv8 holding the streams itself (DATA section)
  v3-v7            vault_x/vault.idx + vault.bin (+ resident.bin, vault.json)
and gives back every tensor of the source Hugging Face checkpoint, bit for bit, under its Hugging Face name:
  bf16 matrices   huff4 or rans4 (exponent entropy-coded, sign+mantissa raw)  -> the original BF16 bits
  MXFP4 experts   mxf4 / mxf2 (gpt-oss)                                       -> the original U8 blocks and scales
  small vectors   f32 in RESI / resident.bin                                  -> the original BF16 / F16 / F32 values

Usage:
  python cube_vault.py info    <vault>                    model, layout, streams, tensors
  python cube_vault.py check   <vault> [--decode] [--decode-max-gb N] [--legacy-hash]
                                                          section + stream checksums; --decode: decode every tensor
                                                          (--decode-max-gb: only for vaults up to N GB stored)
  python cube_vault.py compare <vault> <hf_model_dir | lossless vault>
                                                          every tensor vs the source, byte for byte (a size-level
                                                          vault: lossy matrices within |error| <= scale/2)
  python cube_vault.py export  <vault> <out_dir> [--shard-gb 4]
                                                          write the checkpoint back: *.safetensors + config/tokenizer files
  python cube_vault.py tensor  <vault> <name>             decode one tensor, print shape/dtype/first values

Library:
  v = Vault(path); v.meta; v.tensor_names(); arr, dtype = v.tensor(name); v.files() -> {filename: bytes}

Checksums: v8 sections and new streams use xxh3-64 (needs `pip install xxhash`; skipped with a note without it).
Streams converted from v3-v7 keep the old FNV-style hash; checking it in pure Python is slow (~1 min/GB), so it runs
only with --legacy-hash. Every decoded tensor is checked in any case: huff4/rans4 decode must consume the stream exactly
as the encoder wrote it (no invalid code), and `compare` checks the bits against the source.
"""
import json
import os
import struct
import sys

import numpy as np

try:
    import xxhash
except ImportError:                                         # checksums are skipped (and said so) without it
    xxhash = None

V8_MAGIC = b'CUBEVLT8'
FLAG_EMBEDDED = 1
FLAG_CONVERTED = 2
STREAM_MAGIC = 0x534C5657
ROLES = {0: 'layer', 1: 'embed', 2: 'lm_head', 3: 'expert', 4: 'extra'}
FILE_SECTIONS = {b'TOKJ': 'tokenizer.json', b'TOKC': 'tokenizer_config.json', b'CHAT': 'chat_template.jinja',
                 b'GENC': 'generation_config.json', b'SRCC': 'config.json'}
LMAX = 12
RANS_L = 1 << 23


class VaultError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------- checksums
def xxh3(buf):
    return None if xxhash is None else xxhash.xxh3_64_intdigest(bytes(buf) if not isinstance(buf, bytes) else buf)


def legacy_hash64(buf):
    """The v3-v7 stream hash (cube_vault::hash::legacy_hash64). Pure Python: slow."""
    P, M = 1099511628211, (1 << 64) - 1
    h = 1469598103934665603
    n8 = len(buf) // 8
    for w in np.frombuffer(buf, '<u8', n8).tolist():
        h = ((h ^ w) * P) & M
        h ^= h >> 29
    for b in bytes(buf[8 * n8:]):
        h = ((h ^ b) * P) & M
    return h


# ------------------------------------------------------------------------------------------------------------- codecs
def bf16_join(e, sm):
    """exponent byte + sign/mantissa byte -> raw bf16 bits (uint16)"""
    sm = sm.astype(np.uint16)
    return ((sm & 0x80) << 8) | (e.astype(np.uint16) << 7) | (sm & 0x7F)


def _huff_lut(ln):
    """12-bit window (read LSB first) -> (symbol, length); length 0 = no code. Same as huff4::build_lut."""
    cnt = np.zeros(LMAX + 2, np.int64)
    for l in ln:
        if l:
            cnt[l] += 1
    nxt = [0] * (LMAX + 2)
    c = 0
    for l in range(1, LMAX + 1):
        c = (c + int(cnt[l - 1])) << 1
        nxt[l] = c
    sym = np.zeros(1 << LMAX, np.uint8)
    lng = np.zeros(1 << LMAX, np.uint8)
    for s in range(256):
        l = int(ln[s])
        if not l:
            continue
        code = nxt[l]
        nxt[l] += 1
        r = int(f'{code:0{l}b}'[::-1], 2)                   # bit-reversed canonical code
        idx = r | (np.arange(1 << (LMAX - l), dtype=np.int64) << l)
        sym[idx] = s
        lng[idx] = l
    return sym, lng


def decode_huff4(blob):
    """huffman4 blob -> (bf16 bits uint16 [rows, cols]). All 4*rows column streams are decoded in lock step."""
    blob = memoryview(blob)
    if len(blob) < 264:
        raise VaultError('huff4 blob too short')
    rows, cols = struct.unpack_from('<II', blob, 0)
    ln = np.frombuffer(blob, np.uint8, 256, 8)
    if ln.max() > LMAX:
        raise VaultError('huff4: code length > 12')
    no4 = 4 * rows + 1
    off = np.frombuffer(blob, '<u4', no4, 264).astype(np.int64)
    p_es = 264 + 4 * no4
    pos = int(off[-1])
    p_sm = p_es + pos + 8
    if len(blob) < p_sm + rows * cols:
        raise VaultError('huff4 blob truncated')
    es = np.zeros(pos + 16, np.uint8)
    es[:pos] = np.frombuffer(blob, np.uint8, pos, p_es)
    sm = np.frombuffer(blob, np.uint8, rows * cols, p_sm).reshape(rows, cols)
    sym, lng = _huff_lut(ln)
    nsteps = (cols + 3) // 4
    bit = off[:-1] * 8                                      # lane 4r+k = row r, columns k, k+4, ...
    E = np.empty((nsteps, rows * 4), np.uint8)
    k = np.tile(np.arange(4), rows)
    for step in range(nsteps):
        byte = bit >> 3
        w = es[byte].astype(np.uint32) | (es[byte + 1].astype(np.uint32) << 8) | (es[byte + 2].astype(np.uint32) << 16)
        idx = (w >> (bit & 7).astype(np.uint32)) & 0xFFF
        l = lng[idx]
        E[step] = sym[idx]
        if 4 * step + 4 > cols:                             # last, partial step: lanes past the last column stop
            act = k < cols - 4 * step
            if (act & (l == 0)).any():
                raise VaultError('huff4: invalid code in the bit stream')
            l = np.where(act, l, 0)
        elif not l.all():
            raise VaultError('huff4: invalid code in the bit stream')
        bit = bit + l
    # the encoder byte-aligns each column stream: its end must be the next stream's start
    used = (bit - off[:-1] * 8 + 7) >> 3
    if cols and not np.array_equal(used, off[1:] - off[:-1]):
        raise VaultError('huff4: a column stream did not end where the next one starts')
    e = E.reshape(nsteps, rows, 4).transpose(1, 0, 2).reshape(rows, nsteps * 4)[:, :cols]
    return bf16_join(e, sm)


def decode_rans4(blob):
    """rans4 blob -> bf16 bits uint16 [rows, cols]. All 4 chains of every row block are decoded in lock step."""
    blob = memoryview(blob)
    if len(blob) < 524:
        raise VaultError('rans4 blob too short')
    rows, cols = struct.unpack_from('<II', blob, 0)
    mbits, R = blob[8], blob[9]
    if R < 1 or not 1 <= mbits <= 16:
        raise VaultError('rans4: bad parameters')
    freq = np.frombuffer(blob, '<u2', 256, 12).astype(np.uint64)
    if int(freq.sum()) != 1 << mbits:
        raise VaultError('rans4: frequencies do not sum to 2^mbits')
    cum = np.concatenate([[0], np.cumsum(freq)[:-1]]).astype(np.uint64)
    s2s = np.repeat(np.arange(256, dtype=np.uint8), freq.astype(np.int64))
    nblk = -(-rows // R)
    o0 = 524
    c0 = o0 + 4 * (4 * nblk + 1)
    off = np.frombuffer(blob, '<u4', 4 * nblk + 1, o0).astype(np.int64)
    n = int(off[-1])
    p_sm = c0 + n + 8
    if len(blob) < p_sm + rows * cols:
        raise VaultError('rans4 blob truncated')
    cs = np.zeros(n + 16, np.uint8)
    cs[:n + 8] = np.frombuffer(blob, np.uint8, n + 8, c0)
    sm = np.frombuffer(blob, np.uint8, rows * cols, p_sm).reshape(rows, cols)
    lanes = 4 * nblk
    p = off[:-1].copy()
    x = (cs[p].astype(np.uint64) | (cs[p + 1].astype(np.uint64) << np.uint64(8)) |
         (cs[p + 2].astype(np.uint64) << np.uint64(16)) | (cs[p + 3].astype(np.uint64) << np.uint64(24)))
    p += 4
    k = np.tile(np.arange(4), nblk)
    nr = np.minimum(rows - np.repeat(np.arange(nblk), 4) * R, R)    # rows in each lane's block
    nsteps = (cols + 3) // 4
    E = np.zeros((R, nsteps, lanes), np.uint8)
    m1, mb, L = np.uint64((1 << mbits) - 1), np.uint64(mbits), np.uint64(RANS_L)
    for i in range(R):
        for step in range(nsteps):
            act = (i < nr) & (k + 4 * step < cols)
            slot = x & m1
            s = s2s[slot.astype(np.int64)]
            xn = freq[s] * (x >> mb) + slot - cum[s]
            x = np.where(act, xn, x)
            E[i, step] = s
            need = act & (x < L)
            while need.any():
                x = np.where(need, (x << np.uint64(8)) | cs[p].astype(np.uint64), x)
                p = p + need
                need = need & (x < L)
    if not np.array_equal(x, np.full(lanes, RANS_L, np.uint64)):       # the encoder starts every chain at RANS_L
        raise VaultError('rans4: a chain did not return to its start state')
    # E[i, step, 4b+k] -> row b*R+i, column 4*step+k
    e = E.reshape(R, nsteps, nblk, 4).transpose(2, 0, 1, 3).reshape(nblk * R, nsteps * 4)[:rows, :cols]
    return bf16_join(e, sm)


def decode_mxf(blob):
    """MXF4 / MXF2 blob -> (blocks uint8 [rows, nb*16], scales uint8 [rows, nb]) exactly as released."""
    blob = memoryview(blob)
    magic = bytes(blob[0:4])
    rows, cols = struct.unpack_from('<II', blob, 4)
    if cols % 32:
        raise VaultError(f'MXF: cols {cols} not a multiple of 32')
    nb = cols // 32
    if magic == b'MXF4':
        s0 = 12
        scales = np.frombuffer(blob, np.uint8, rows * nb, s0).reshape(rows, nb)
        blocks = np.frombuffer(blob, np.uint8, rows * nb * 16, s0 + rows * nb).reshape(rows, nb * 16)
        return blocks, scales
    if magic != b'MXF2':
        raise VaultError(f'not an MXF blob ({magic!r})')
    pb, nexc, boff = struct.unpack_from('<III', blob, 12)
    d0 = 24
    p0 = d0 + 4 * rows
    e0 = p0 + rows * pb
    desc = np.frombuffer(blob, '<u4', rows, d0)
    packed = np.frombuffer(blob, np.uint8, rows * pb, p0).reshape(rows, pb)
    exc = np.frombuffer(blob, np.uint8, nexc * nb, e0).reshape(nexc, nb)
    b = np.arange(nb)
    scales = ((desc & 255)[:, None] + ((packed[:, b >> 2] >> ((b & 3) * 2)) & 3)).astype(np.uint8)
    ex = (desc >> 31) != 0
    if ex.any():
        scales[ex] = exc[(desc[ex] & 0x7FFFFFFF).astype(np.int64)]
    blocks = np.frombuffer(blob, np.uint8, rows * nb * 16, boff).reshape(rows, nb * 16)
    return blocks, scales


QNT_MAGIC = b'QNT1'


def quant_shape(blob):
    rows, cols = struct.unpack_from('<II', blob, 8)
    return rows, cols


def decode_quant(blob, r0=0, r1=None):
    """QNT1 blob -> (values float32 [r1-r0, cols], scales float32 [r1-r0, ngroups]) for rows r0..r1 (default all);
    value = (code - qmax) * scale."""
    blob = memoryview(blob)
    if bytes(blob[0:4]) != QNT_MAGIC:
        raise VaultError('not a QNT1 blob')
    bits, glog = blob[4], blob[5]
    rows, cols = struct.unpack_from('<II', blob, 8)
    G = 1 << glog
    ng = -(-cols // G)
    r1 = rows if r1 is None else min(r1, rows)
    p = (16 + 2 * rows * ng + 15) & ~15
    scales = np.frombuffer(blob, '<f2', (r1 - r0) * ng, 16 + 2 * r0 * ng).astype(np.float32).reshape(r1 - r0, ng)
    gb = G * bits // 8
    codes = np.frombuffer(blob, np.uint8, (r1 - r0) * ng * gb, p + r0 * ng * gb).reshape((r1 - r0) * ng, gb)
    rows = r1 - r0
    qmax = (1 << (bits - 1)) - 1
    off = np.arange(G) * bits                           # code j: bits j*bits .. j*bits+bits-1 of its group, LSB first
    bi, sh = off >> 3, (off & 7).astype(np.uint16)
    mask = np.uint16((1 << bits) - 1)
    out = np.empty((rows * ng, G), np.float32)
    sflat = scales.reshape(-1)
    step = 1 << 16                                      # groups per slice (bounded memory for big embeddings)
    for a0 in range(0, rows * ng, step):
        c = np.concatenate([codes[a0:a0 + step], np.zeros((min(step, rows * ng - a0), 1), np.uint8)], axis=1)
        w = c[:, bi].astype(np.uint16) | (c[:, bi + 1].astype(np.uint16) << 8)
        u = (w >> sh) & mask
        out[a0:a0 + step] = (u.astype(np.int32) - qmax).astype(np.float32) * sflat[a0:a0 + step, None]
    vals = out.reshape(rows, ng * G)[:, :cols]
    return np.ascontiguousarray(vals), scales


def decode_f32(blob):
    blob = memoryview(blob)
    if bytes(blob[0:4]) != b'F32 ':
        raise VaultError('not an F32 blob')
    (n,) = struct.unpack_from('<I', blob, 4)
    return np.frombuffer(blob, '<f4', n, 8)


def sub_blobs(buf):
    if len(buf) < 8:
        raise VaultError('stream too short')
    magic, n = struct.unpack_from('<II', buf, 0)
    if magic != STREAM_MAGIC:
        raise VaultError(f'bad stream magic {magic:#x}')
    offs = list(struct.unpack_from(f'<{n}Q', buf, 8))
    out = []
    for i in range(n):
        end = offs[i + 1] if i + 1 < n else len(buf)
        if not offs[i] <= end <= len(buf):
            raise VaultError(f'sub-blob {i} out of range')
        out.append(memoryview(buf)[offs[i]:end])
    return out


def codec_of(blob):
    m = bytes(blob[0:4])
    if m == QNT_MAGIC:
        return 'quant'
    if m in (b'MXF4', b'MXF2'):
        return m.decode().lower()
    if m == b'F32 ':
        return 'f32'
    return None                                             # huff4 / rans4: no magic, the vault says which


def f32_to_dtype(v, dtype):
    """resident f32 values -> the source dtype, exactly; raises if they are not exactly representable."""
    v = np.ascontiguousarray(v, '<f4')
    if dtype == 'F32':
        return v.copy(), 'F32'
    if dtype == 'BF16':
        u = v.view('<u4')
        if (u & 0xFFFF).any():
            raise VaultError('resident values are not bf16 (low bits set)')
        return (u >> 16).astype('<u2'), 'BF16'
    if dtype == 'F16':
        h = v.astype('<f2')
        if not np.array_equal(h.astype('<f4').view('<u4'), v.view('<u4')):
            raise VaultError('resident values are not exactly f16')
        return h, 'F16'
    raise VaultError(f'resident tensor with source dtype {dtype}')


# -------------------------------------------------------------------------------------------------------------- vault
class Vault:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.files_ = {}
        self.rope_inv = None
        self.sections = {}
        self.data_file, self.data_off = None, 0
        self.notes = []
        self._cache = (None, None)
        self._xcache = (None, None)
        cv8 = self.path if os.path.isfile(self.path) else os.path.join(self.path, 'vault.cv8')
        if os.path.isfile(cv8):
            self._open_v8(cv8)
        elif os.path.isfile(os.path.join(self.path, 'vault.idx')):
            self._open_legacy()
        else:
            raise VaultError(f'{path}: no vault.cv8 or vault.idx (a Hugging Face checkpoint is not a vault: run cube pack)')
        self.tensors = self.meta.get('tensors') or []
        self.names_synthesized = False
        if not self.tensors:
            self.tensors = self._synthesize_tensors()
            self.names_synthesized = True
            self.notes.append('no tensor table in this vault: names rebuilt from the standard Hugging Face layout')
        self.by_name = {t['name']: t for t in self.tensors}

    # ---- open
    def _open_v8(self, cv8):
        self.cv8 = cv8
        with open(cv8, 'rb') as f:
            h = f.read(64)
            if h[0:8] != V8_MAGIC:
                raise VaultError(f'{cv8}: not a v8 manifest')
            ver, flags, tab_off, nsec, _r, total, tab_hash = struct.unpack_from('<IIQIIQQ', h, 8)
            self.version, self.flags = ver, flags
            f.seek(tab_off)
            tab = f.read(32 * nsec)
            self.table_ok = None if xxhash is None else xxh3(tab) == tab_hash
            for i in range(nsec):
                tag, fl, off, ln, hs = struct.unpack_from('<4sIQQQ', tab, 32 * i)
                self.sections[tag] = (off, ln, hs)
            for tag, (off, ln, hs) in self.sections.items():
                if tag == b'DATA':
                    continue
                f.seek(off)
                b = f.read(ln)
                self.sections[tag] = (off, ln, hs, b)
        if flags & FLAG_EMBEDDED:
            if b'DATA' not in self.sections:
                raise VaultError('single-file vault without a DATA section')
            self.data_file, self.data_off = cv8, self.sections[b'DATA'][0]
            self.layout = 'v8 single file'
        else:
            d = os.path.dirname(cv8)
            self.data_file = os.path.join(d, 'vault.bin')
            if not os.path.isfile(self.data_file):
                raise VaultError(f'{d}: vault.cv8 without vault.bin')
            self.layout = 'v8 folder' + (' (converted from v3-v7)' if flags & FLAG_CONVERTED else '')
        self.meta = json.loads(self._sec(b'META'))
        strm = self._sec(b'STRM')
        self.streams = []
        for j in range(len(strm) // 64):
            off, size, padded, raw, hs, hk, role, nsub, layer, expert = struct.unpack_from('<QQQQQBBHII', strm, 64 * j)
            self.streams.append(dict(off=off, size=size, padded=padded, raw=raw, hash=hs, hash_kind=hk,
                                     role=ROLES.get(role, str(role)), nsub=nsub, layer=layer, expert=expert))
        self.resident = np.frombuffer(self._sec(b'RESI'), '<f4')
        if b'ROPE' in self.sections:
            self.rope_inv = np.frombuffer(self._sec(b'ROPE'), '<f4')
        for tag, name in FILE_SECTIONS.items():
            if tag in self.sections:
                self.files_[name] = self._sec(tag)

    def _sec(self, tag):
        return self.sections[tag][3]

    def _open_legacy(self):
        self.cv8 = None
        self.flags = 0
        self.table_ok = None
        d = self.path
        kv, streams, ver, layer_types = {}, {}, None, []
        for line in open(os.path.join(d, 'vault.idx'), encoding='utf-8', errors='replace'):
            p = line.split()
            if not p:
                continue
            if p[0] == 'WVAULT':
                ver = int(p[1])
            elif p[0] == 'stream' and len(p) == 7:
                streams[int(p[1])] = dict(off=int(p[2]), size=int(p[3]), padded=int(p[4]), raw=int(p[5]),
                                          hash=int(p[6], 16), hash_kind=2)
            elif p[0] == 'layer_types':
                layer_types = [int(x) for x in p[1:]]
            elif p[0] == 'rope_inv':
                self.rope_inv = np.array([float(x) for x in p[1:]], '<f4')
            elif len(p) >= 2:
                try:
                    kv[p[0]] = float(p[1])
                except ValueError:
                    pass
        if ver not in (3, 4, 6, 7):
            raise VaultError(f'vault.idx format {ver} unknown (expected WVAULT 3, 4, 6 or 7)')
        self.version = ver
        self.layout = f'v{ver} (vault.idx)'
        gi = lambda k, dflt=None: int(kv[k]) if k in kv else dflt
        hid, hd, nl = gi('hidden'), gi('head_dim'), gi('layers')
        if ver == 3:
            lr = dict(len=2 * hid + 2 * hd, ln_in=0, ln_post=hid, q_norm=2 * hid, k_norm=2 * hid + hd)
        else:
            lr = {'len': gi('lres', 0), 'ln_in': gi('r_ln_in'), 'ln_post': gi('r_ln_post')}
            for a, b in (('q_norm', 'r_qn'), ('k_norm', 'r_kn'), ('bq', 'r_bq'), ('bk', 'r_bk'), ('bv', 'r_bv'),
                         ('bo', 'r_bo'), ('bg', 'r_bg'), ('bu', 'r_bu'), ('bd', 'r_bd'), ('sinks', 'r_sinks'),
                         ('router_bias', 'r_rbias')):
                if b in kv:
                    lr[a] = gi(b)
        tie = gi('tie', 0) == 1
        gptoss, moe = gi('gptoss', 0) == 1, gi('moe', 0) == 1
        arch = 'gptoss' if gptoss else 'qwen_moe' if moe else 'dense'
        self.meta = dict(format=ver, arch=arch, codec='rans4' if gi('codec', 0) == 1 else 'huff4', hidden=hid,
                         inter=gi('inter'), layers=nl, heads=gi('heads'), kv_heads=gi('kv_heads'), head_dim=hd,
                         vocab=gi('vocab'), tie_embeddings=tie, layer_resident=lr, embed_stream=nl,
                         lm_head_stream=nl if tie else nl + 1, lossy=False,
                         moe=dict(experts=gi('n_experts'), top_k=gi('top_k'), inter=gi('moe_inter'),
                                  expert_stream0=gi('expert_stream0')) if (moe or gptoss) else None,
                         source=dict(packer=f'legacy WVAULT {ver}', converted_from=ver), tensors=[])
        vj = os.path.join(d, 'vault.json')
        if os.path.isfile(vj):
            try:
                j = json.load(open(vj, encoding='utf-8'))
                self.meta['lossy'] = bool(j.get('lossy', False))
                ts = []
                for t in j.get('tensors') or []:
                    st = t.get('store')
                    r = dict(name=t['name'], shape=t['shape'], src_dtype=t.get('src_dtype', ''),
                             store='resident' if st == 'resident_f32' else st)
                    for k in ('stream', 'sub', 'alias_of'):
                        if k in t:
                            r[k] = t[k]
                    if st == 'resident_f32':
                        r['resident'] = [t['res_off'], t['count']]
                    ts.append(r)
                self.meta['tensors'] = ts
            except (ValueError, KeyError) as e:
                self.notes.append(f'vault.json unreadable: {e}')
        self.data_file, self.data_off = os.path.join(d, 'vault.bin'), 0
        self.streams = []
        roles = {}
        for i in range(max(streams) + 1):
            s = streams[i]
            s.update(role='layer' if i < nl else 'embed' if i == nl else 'lm_head' if (i == nl + 1 and not tie) else
                     'expert', nsub=0, layer=i if i < nl else 0xFFFFFFFF, expert=0xFFFFFFFF)
            self.streams.append(s)
        m = self.meta['moe']
        if m and m.get('expert_stream0') is not None:
            for i in range(m['expert_stream0'], len(self.streams)):
                q = i - m['expert_stream0']
                self.streams[i].update(role='expert', layer=q // m['experts'], expert=q % m['experts'])
        rb = os.path.join(d, 'resident.bin')
        self.resident = np.fromfile(rb, '<f4') if os.path.isfile(rb) else np.zeros(0, '<f4')
        for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json',
                     'config.json'):
            fp = os.path.join(d, name)
            if os.path.isfile(fp):
                self.files_[name] = open(fp, 'rb').read()

    # ---- tensor table when the vault has none (gpt-oss packs, old vaults without vault.json)
    def _synthesize_tensors(self):
        m, out = self.meta, []
        nl, hid, hd, nh, nkv = m['layers'], m['hidden'], m['head_dim'], m['heads'], m['kv_heads']
        lr = m['layer_resident']
        gpt = m['arch'] == 'gptoss'
        mats = (['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.router'] if gpt
                else ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate']
                if m['arch'] == 'qwen_moe' else
                ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj',
                 'mlp.up_proj', 'mlp.down_proj'])
        codec = m.get('codec', 'huff4')
        dense_l = set((m.get('moe') or {}).get('dense_layers') or [])
        dense_mats = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                      'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
        for l in range(nl):
            nsub = self.stream_nsub(l)
            for k in range(nsub):
                nm = (dense_mats if l in dense_l else mats)[k]
                out.append(dict(name=f'model.layers.{l}.{nm}.weight', shape=None, src_dtype='BF16',
                                store=codec, stream=l, sub=k))
        out.append(dict(name='model.embed_tokens.weight', shape=None, src_dtype='BF16', store=codec,
                        stream=m['embed_stream'], sub=0))
        if m['tie_embeddings']:
            out.append(dict(name='lm_head.weight', shape=None, src_dtype='BF16', store='alias',
                            alias_of='model.embed_tokens.weight', optional=True))   # tied checkpoints may omit it
        else:
            out.append(dict(name='lm_head.weight', shape=None, src_dtype='BF16', store=codec,
                            stream=m['lm_head_stream'], sub=0))
        res = [('ln_in', 'input_layernorm.weight', hid), ('ln_post', 'post_attention_layernorm.weight', hid),
               ('q_norm', 'self_attn.q_norm.weight', hd), ('k_norm', 'self_attn.k_norm.weight', hd),
               ('bq', 'self_attn.q_proj.bias', nh * hd), ('bk', 'self_attn.k_proj.bias', nkv * hd),
               ('bv', 'self_attn.v_proj.bias', nkv * hd), ('bo', 'self_attn.o_proj.bias', hid),
               ('sinks', 'self_attn.sinks', nh), ('router_bias', 'mlp.router.bias', (m.get('moe') or {}).get('experts'))]
        for l in range(nl):
            for key, nm, n in res:
                if lr.get(key) is not None:
                    out.append(dict(name=f'model.layers.{l}.{nm}', shape=[n], src_dtype='BF16', store='resident',
                                    resident=[l * lr['len'] + lr[key], n]))
        out.append(dict(name='model.norm.weight', shape=[hid], src_dtype='BF16', store='resident',
                        resident=[nl * lr['len'], hid]))
        mo = m.get('moe')
        if mo:
            ne = mo['experts']
            if gpt and (m.get('gptoss') or {}).get('bf16_experts'):
                for l in range(nl):                         # dequantized checkpoint: bf16 [E, in, out], stored transposed
                    for part, s_m, s_bi in (('gate_up_proj', 0, 1), ('down_proj', 2, 3)):
                        p = f'model.layers.{l}.mlp.experts.{part}'
                        out.append(dict(name=p, shape=None, src_dtype='BF16', store='bf16t_experts', layer=l, sub=s_m))
                        out.append(dict(name=p + '_bias', shape=None, src_dtype='BF16', store='f32_experts',
                                        layer=l, sub=s_bi))
            elif gpt:
                for l in range(nl):
                    for part, s_bl, s_bi in (('gate_up_proj', 0, 1), ('down_proj', 2, 3)):
                        p = f'model.layers.{l}.mlp.experts.{part}'
                        out.append(dict(name=p + '_blocks', shape=None, src_dtype='U8', store='mxf_experts',
                                        layer=l, sub=s_bl, part='blocks'))
                        out.append(dict(name=p + '_scales', shape=None, src_dtype='U8', store='mxf_experts',
                                        layer=l, sub=s_bl, part='scales'))
                        out.append(dict(name=p + '_bias', shape=None, src_dtype='BF16', store='f32_experts',
                                        layer=l, sub=s_bi))
            else:
                for slot, l in enumerate(x for x in range(nl) if x not in dense_l):
                    for e in range(ne):
                        s = mo['expert_stream0'] + slot * ne + e
                        for k, nm in enumerate(('gate_proj', 'up_proj', 'down_proj')):
                            out.append(dict(name=f'model.layers.{l}.mlp.experts.{e}.{nm}.weight', shape=None,
                                            src_dtype='BF16', store=codec, stream=s, sub=k))
        return out

    # ---- streams
    def read_stream(self, i, check=True):
        if self._cache[0] == i:
            return self._cache[1]
        s = self.streams[i]
        with open(self.data_file, 'rb') as f:
            f.seek(self.data_off + s['off'])
            buf = f.read(s['padded'])
        if len(buf) != s['padded']:
            raise VaultError(f'stream {i}: file ends early')
        if check and s['hash_kind'] == 1 and xxhash is not None and xxh3(buf) != s['hash']:
            raise VaultError(f'stream {i}: checksum mismatch')
        self._cache = (i, buf)
        return buf

    def stream_nsub(self, i):
        """number of sub-blobs, from the stream header only"""
        with open(self.data_file, 'rb') as f:
            f.seek(self.data_off + self.streams[i]['off'])
            magic, n = struct.unpack('<II', f.read(8))
        if magic != STREAM_MAGIC:
            raise VaultError(f'stream {i}: bad magic {magic:#x}')
        return n

    def _expert_layer(self, layer):
        """gpt-oss: every expert tensor of one layer, decoded together (each expert stream read once)"""
        if self._xcache[0] == layer:
            return self._xcache[1]
        mo = self.meta['moe']
        subs = {0: [], 1: [], 2: [], 3: []}
        for e in range(mo['experts']):
            b = sub_blobs(self.read_stream(mo['expert_stream0'] + layer * mo['experts'] + e))
            for k in range(4):
                if k in (1, 3):
                    subs[k].append(decode_f32(b[k]).copy())
                elif codec_of(b[k]) is None:                # bf16 experts: output-major matrix in the weight codec
                    subs[k].append(decode_huff4(b[k]) if self.meta.get('codec', 'huff4') == 'huff4' else decode_rans4(b[k]))
                else:
                    subs[k].append(tuple(x.copy() for x in decode_mxf(b[k])))
        self._xcache = (layer, subs)
        return subs

    def stream_hash_ok(self, i, legacy=False):
        s = self.streams[i]
        buf = self.read_stream(i, check=False)
        if s['hash_kind'] == 1:
            return None if xxhash is None else xxh3(buf) == s['hash']
        if s['hash_kind'] == 2:
            return legacy_hash64(buf) == s['hash'] if legacy else None
        return None

    # ---- tensors
    def tensor_names(self):
        return [t['name'] for t in self.tensors]

    def _sub(self, stream, sub):
        return sub_blobs(self.read_stream(stream))[sub]

    def tensor(self, name):
        """-> (numpy array in the source layout, safetensors dtype string). BF16 comes back as uint16 bits."""
        t = self.by_name.get(name)
        if t is None:
            raise VaultError(f'no tensor {name}')
        st = t['store']
        if st == 'alias':
            a, dt = self.tensor(t['alias_of'])
            return a, dt
        if st == 'resident':
            o, n = t['resident']
            v, dt = f32_to_dtype(self.resident[o:o + n], t.get('src_dtype') or 'F32')
            return v.reshape(t['shape']) if t.get('shape') else v, dt
        if st in ('q8', 'q6', 'q5', 'q4'):              # lossy: dequantized float32 values
            vals, _ = decode_quant(self._sub(t['stream'], t['sub']))
            return vals.reshape(t.get('shape') or vals.shape), 'F32'
        if st in ('huff4', 'rans4'):
            blob = self._sub(t['stream'], t['sub'])
            bits = decode_huff4(blob) if st == 'huff4' else decode_rans4(blob)
            shape = t.get('shape') or list(bits.shape)
            if int(np.prod(shape)) != bits.size:
                raise VaultError(f'{name}: shape {shape} does not match the stored {bits.shape}')
            return bits.reshape(shape), 'BF16'
        if st in ('mxf_experts', 'f32_experts', 'bf16t_experts'):
            got = self._expert_layer(t['layer'])[t['sub']]
            if st == 'bf16t_experts':
                return np.stack([x.T for x in got]), 'BF16'   # back to the checkpoint's [E, in, out]
            if st == 'f32_experts':
                a = np.stack(got)
            else:
                a = np.stack([bl.reshape(bl.shape[0], -1, 16) if t['part'] == 'blocks' else sc for bl, sc in got])
            if st == 'f32_experts':
                return f32_to_dtype(a, t.get('src_dtype') or 'F32')
            return a, 'U8'
        if st in ('mxf2', 'mxf4'):
            bl, sc = decode_mxf(self._sub(t['stream'], t['sub']))
            return (sc if t.get('part') == 'scales' else bl), 'U8'
        if st == 'f32':
            return f32_to_dtype(decode_f32(self._sub(t['stream'], t['sub'])), t.get('src_dtype') or 'F32')
        raise VaultError(f'{name}: unknown store {st}')

    def quant_blob(self, name):
        """the QNT1 sub-blob of a quantized tensor (decode_quant(blob, r0, r1): values + scales; bound = scale / 2)"""
        t = self.by_name[name]
        if t['store'] == 'alias':
            return self.quant_blob(t['alias_of'])
        return self._sub(t['stream'], t['sub'])

    def is_quant(self, name):
        t = self.by_name[name]
        return self.by_name[t['alias_of']]['store'] in ('q8', 'q6', 'q5', 'q4') if t['store'] == 'alias' else \
            t['store'] in ('q8', 'q6', 'q5', 'q4')

    def files(self):
        """config / tokenizer files kept in the vault: {file name: bytes}"""
        return dict(self.files_)

    def _level_line(self):
        q = [t for t in self.tensors if t.get('quant')]
        if not q:
            return f'level   {self.meta["level"]}'
        by = {}
        for t in q:
            by.setdefault(t['store'], []).append(t['quant'])
        parts = [f'{k}: {len(v)} matrices, worst error/bound {max(x["max_err_over_bound"] for x in v):.3f}, '
                 f'rel. RMS error {min(x["rel_rmse"] for x in v):.4f}-{max(x["rel_rmse"] for x in v):.4f}'
                 for k, v in sorted(by.items())]
        line = f'level   {self.meta["level"]} (lossy; bound |w - value| <= scale/2 checked per weight)  ' + '; '.join(parts)
        p = self.meta.get('precision')
        if p:
            line += (f'\ngate    {"PASS" if p["passed"] else "FAIL"}: mean KL {p["mean_kl"]:.5f} nats (limit {p["limit_kl"]}), '
                     f'top token agrees {100 * p["top1"]:.1f}% (limit {100 * p["limit_top1"]:.0f}%), perplexity {p["ppl"]:.3f} '
                     f'vs lossless {p["ppl_ref"]:.3f}; {p["tokens"]} tokens of {p["text"]}, against {p["reference"]}')
        else:
            line += '\ngate    not measured (cube gate <lossless vault> <this vault> --write)'
        return line

    def describe(self):
        m = self.meta
        size = os.path.getsize(self.data_file) if self.data_file else 0
        out = [f'vault   {self.path}', f'layout  {self.layout}',
               f'model   {m["arch"]}  layers {m["layers"]}  hidden {m["hidden"]}  heads {m["heads"]}/{m["kv_heads"]}'
               f'  vocab {m["vocab"]}  codec {m.get("codec")}  lossy {m.get("lossy")}',
               f'source  {(m.get("source") or {}).get("repo") or "?"}  ({(m.get("source") or {}).get("packer")})',
               f'streams {len(self.streams)}  stored {sum(s["size"] for s in self.streams) / 1e9:.3f} GB  '
               f'raw {sum(s["raw"] for s in self.streams) / 1e9:.3f} GB  data file {size / 1e9:.3f} GB',
               f'tensors {len(self.tensors)}' + ('  (names rebuilt: no table in the vault)' if self.names_synthesized else ''),
               *([self._level_line()] if m.get('level') else []),
               f'files   {", ".join(sorted(self.files_)) or "none"}']
        return '\n'.join(out + [f'note    {n}' for n in self.notes])


# ------------------------------------------------------------------------------------------------- safetensors (stdlib)
ST_DTYPES = {'BF16': ('<u2', 2), 'F16': ('<f2', 2), 'F32': ('<f4', 4), 'U8': ('u1', 1), 'I8': ('i1', 1),
             'F64': ('<f8', 8), 'I32': ('<i4', 4), 'I64': ('<i8', 8), 'I16': ('<i2', 2), 'BOOL': ('u1', 1)}


class SafeDir:
    """all *.safetensors of a Hugging Face model folder: name -> (file, dtype, shape, start, end)"""

    def __init__(self, d):
        self.index = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.safetensors'):
                continue
            fp = os.path.join(d, fn)
            with open(fp, 'rb') as f:
                (n,) = struct.unpack('<Q', f.read(8))
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k != '__metadata__':
                    self.index[k] = (fp, v['dtype'], v['shape'], 8 + n + v['data_offsets'][0], 8 + n + v['data_offsets'][1])
        if not self.index:
            raise VaultError(f'{d}: no .safetensors files')

    def raw(self, name):
        fp, dt, shape, a, b = self.index[name]
        with open(fp, 'rb') as f:
            f.seek(a)
            return f.read(b - a), dt, shape


class VaultSource:
    """a lossless vault used as the reference in `compare` (it decodes bit-identical to its checkpoint)"""

    def __init__(self, path):
        self.v = Vault(path)
        if self.v.meta.get('lossy') or self.v.meta.get('level'):
            raise VaultError(f'{path} is lossy: the reference must be a lossless vault or the checkpoint')
        self.index = {t['name']: None for t in self.v.tensors if not t.get('optional')}

    def raw(self, name):
        a, dt = self.v.tensor(name)
        return np.ascontiguousarray(a).tobytes(), dt, list(a.shape)


def write_safetensors(path, items):
    """items: [(name, array, dtype)] -> one .safetensors file"""
    hdr, pos = {}, 0
    for name, a, dt in items:
        n = a.nbytes
        hdr[name] = {'dtype': dt, 'shape': list(a.shape), 'data_offsets': [pos, pos + n]}
        pos += n
    hdr['__metadata__'] = {'format': 'pt'}
    hb = json.dumps(hdr, separators=(',', ':')).encode()
    hb += b' ' * (-len(hb) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for _n, a, _dt in items:
            f.write(np.ascontiguousarray(a).tobytes())


# ---------------------------------------------------------------------------------------------------------------- CLI
def _order(v):
    """tensor order that reads each stream once"""
    return sorted(v.tensors, key=lambda t: (t.get('stream', t.get('layer', -1)) if t['store'] not in ('resident', 'alias')
                                            else 1 << 40, t.get('sub', 0), t['name']))


def cmd_check(v, decode, legacy):
    bad = 0
    if v.cv8:
        if xxhash is None:
            print('sections  SKIPPED (pip install xxhash to check them)')
        else:
            nb = 0
            for tag, s in v.sections.items():
                if tag != b'DATA' and xxh3(s[3]) != s[2]:
                    print(f'section {tag.decode()} CHECKSUM MISMATCH')
                    nb += 1
            print(f'sections  table {"ok" if v.table_ok else "MISMATCH"}, {len(v.sections) - (b"DATA" in v.sections)} '
                  f'sections {"ok" if not nb else f"{nb} MISMATCH"}')
            bad += nb + (not v.table_ok)
    res = {True: 0, False: 0, None: 0}
    kinds = set()
    for i in range(len(v.streams)):
        r = v.stream_hash_ok(i, legacy)
        kinds.add(v.streams[i]['hash_kind'])
        res[r] += 1
        if r is False:
            print(f'stream {i} CHECKSUM MISMATCH')
    skipped = ''
    if res[None]:
        skipped = f', {res[None]} not checked (' + ('legacy hash: add --legacy-hash' if 2 in kinds and not legacy
                                                   else 'pip install xxhash') + ')'
    print(f'streams   {res[True]} ok, {res[False]} mismatch{skipped}')
    bad += res[False]
    if decode:
        n = 0
        for t in _order(v):
            try:
                a, dt = v.tensor(t['name'])
                n += 1
            except VaultError as e:
                print(f'DECODE FAIL {t["name"]}: {e}')
                bad += 1
        print(f'decode    {n}/{len(v.tensors)} tensors decoded')
    unchecked = res[None] + (1 if v.cv8 and xxhash is None else 0)
    if bad:
        print(f'CHECK FAIL ({bad})')
    elif unchecked:
        print('CHECK PASS (but some checksums were not checked, see above)')
    else:
        print('CHECK PASS')
    return bad == 0


def cmd_compare(v, hf):
    is_vault = os.path.isfile(os.path.join(hf, 'vault.cv8')) or os.path.isfile(os.path.join(hf, 'vault.idx')) or \
        (os.path.isfile(hf) and hf.endswith('.cv8'))
    sd = VaultSource(hf) if is_vault else SafeDir(hf)
    ok = bad = nq = 0
    worst = 0.0
    names = set(v.by_name)
    for t in _order(v):
        n = t['name']
        if n not in sd.index:
            if t.get('optional'):
                continue
            print(f'NOT IN SOURCE {n}')
            bad += 1
            continue
        src, sdt, sshape = sd.raw(n)
        if v.is_quant(n):                                   # lossy: within scale/2 of the source, weight by weight
            blob = v.quant_blob(n)
            rows, cols = quant_shape(blob)
            if sdt == 'BF16':
                sv = np.frombuffer(src, '<u2').reshape(rows, cols)
            else:
                sv = np.frombuffer(src, ST_DTYPES[sdt][0]).reshape(rows, cols)
            within, ratio = rows * cols == int(np.prod(sshape)), 0.0
            for r0 in range(0, rows, 2048):                 # row slices, float64: exact and bounded memory
                vals, sc = decode_quant(blob, r0, r0 + 2048)
                s_ = sv[r0:r0 + 2048]
                s_ = ((s_.astype(np.uint32) << 16).view(np.float32) if sdt == 'BF16' else s_).astype(np.float64)
                e = np.abs(s_ - vals)
                bnd = np.repeat(sc.astype(np.float64), 1 << blob[5], axis=1)[:, :cols] / 2
                within &= bool((e <= bnd).all())
                ratio = max(ratio, float((e / np.where(bnd > 0, bnd, 1)).max()))
            if within:
                ok += 1
                nq += 1
                worst = max(worst, ratio)
            else:
                print(f'OUT OF BOUND {n}: worst error/bound {ratio:.3f}')
                bad += 1
            continue
        try:
            a, dt = v.tensor(n)
        except VaultError as e:
            print(f'DECODE FAIL {n}: {e}')
            bad += 1
            continue
        same = dt == sdt and list(a.shape) == list(sshape) and np.ascontiguousarray(a).tobytes() == src
        if same:
            ok += 1
        else:
            why = 'dtype' if dt != sdt else 'shape' if list(a.shape) != list(sshape) else 'bytes'
            print(f'DIFFERENT {n}: {why} (vault {dt} {list(a.shape)}, source {sdt} {list(sshape)})')
            bad += 1
    missing = sorted(set(sd.index) - names)
    for n in missing:
        print(f'NOT IN VAULT {n}')
    if nq:
        print(f'compare   {ok - nq} identical, {nq} lossy within their bound (worst error/bound {worst:.3f}), '
              f'{bad} different, {len(missing)} source tensors not in the vault')
    else:
        print(f'compare   {ok} identical, {bad} different, {len(missing)} source tensors not in the vault')
    good = bad == 0 and not missing
    print(('COMPARE PASS (lossless tensors bit-identical, lossy ones within |error| <= scale/2)' if nq else
           'COMPARE PASS (every tensor bit-identical to the source)') if good else 'COMPARE FAIL')
    return good


def cmd_export(v, out, shard_gb):
    os.makedirs(out, exist_ok=True)
    limit = int(shard_gb * 1e9)
    shards, cur, size = [], [], 0
    for t in _order(v):
        a, dt = v.tensor(t['name'])
        a = np.ascontiguousarray(a)
        if cur and size + a.nbytes > limit:
            shards.append(cur)
            cur, size = [], 0
        cur.append((t['name'], a.copy(), dt))
        size += a.nbytes
        if size >= limit:
            shards.append(cur)
            cur, size = [], 0
    if cur:
        shards.append(cur)
    wmap, total = {}, 0
    for i, items in enumerate(shards):
        fn = 'model.safetensors' if len(shards) == 1 else f'model-{i + 1:05d}-of-{len(shards):05d}.safetensors'
        write_safetensors(os.path.join(out, fn), items)
        for n, a, _ in items:
            wmap[n] = fn
            total += a.nbytes
        print(f'wrote {fn} ({len(items)} tensors)')
    if len(shards) > 1:
        json.dump({'metadata': {'total_size': total}, 'weight_map': wmap},
                  open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=2)
    for name, b in v.files().items():
        open(os.path.join(out, name), 'wb').write(b)
    print(f'export    {len(wmap)} tensors, {total / 1e9:.3f} GB, files: {", ".join(sorted(v.files())) or "none"}')
    if not v.files().get('config.json'):
        print('note      this vault keeps no config.json (packed before v8 kept it): copy it from the source model')


def main(argv):
    if len(argv) < 2 or argv[0] not in ('info', 'check', 'compare', 'export', 'tensor'):
        print(__doc__)
        return 2
    cmd, path = argv[0], argv[1]
    try:
        v = Vault(path)
        if cmd == 'info':
            print(v.describe())
            kinds = {}
            for t in v.tensors:
                kinds[t['store']] = kinds.get(t['store'], 0) + 1
            print('stores  ' + ', '.join(f'{k} {n}' for k, n in sorted(kinds.items())))
            return 0
        if cmd == 'check':
            print(v.describe())
            dec = '--decode' in argv
            if dec and '--decode-max-gb' in argv:
                lim = float(argv[argv.index('--decode-max-gb') + 1])
                gb = sum(s['size'] for s in v.streams) / 1e9
                if gb > lim:
                    print(f'decode    skipped: {gb:.1f} GB stored > --decode-max-gb {lim:g} (checksums still checked)')
                    dec = False
            return 0 if cmd_check(v, dec, '--legacy-hash' in argv) else 1
        if cmd == 'compare':
            print(v.describe())
            return 0 if cmd_compare(v, argv[2]) else 1
        if cmd == 'export':
            sg = float(argv[argv.index('--shard-gb') + 1]) if '--shard-gb' in argv else 4.0
            cmd_export(v, argv[2], sg)
            return 0
        if cmd == 'tensor':
            a, dt = v.tensor(argv[2])
            show = a.reshape(-1)[:8]
            if dt == 'BF16':
                show = (show.astype(np.uint32) << 16).view(np.float32)
            print(f'{argv[2]}: {dt} {list(a.shape)} first {show.tolist()}')
            return 0
    except VaultError as e:
        print(f'error: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
