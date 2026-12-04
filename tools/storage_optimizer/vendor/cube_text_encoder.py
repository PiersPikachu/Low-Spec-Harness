"""cube_text_encoder.py -- Text <-> (x,y,t,r,g,b) cube compression (schema v2)

6-channel spatial encoding for text and conversation data.
  x = byte_index % W          (spatial col)
  y = byte_index // W         (spatial row)
  t = temporal index          (conv|doc|stream; default t=0)
  r = byte ordinal 0-255      (exact content -- lossless)
  g = token type 10-90        (syntax class -- infer without decompress)
  b = rolling hash 0-255      (local pattern)

Temporal modes:
  conv   -> t = turn index from turn_boundaries (byte offsets of turn starts)
  doc    -> t = byte_index // chunk_size
  stream -> t = byte_index // chunk_size   (PROXY: no real timestamps yet)

Packing (4-to-1, positional, lossless):
  Pass k packs groups of 4 values in base B_k, where B_1 = B0 and
  B_(k+1) = B_k ** 4. Each pass maps digits < B_k to one value < B_k**4,
  so the next pass sees digits < B_(k+1). Reusing the same base on a
  later pass is NOT injective -- that is why bases escalate.
  Packing re-represents the data (fewer cells, bigger numbers); it is not
  entropy compression. The probe keeps the pass count that minimises the
  serialized size.

Schema v2 .skill (superset of the v1 text_cube / agent_decompress layout):
  skill_type='text_cube', version=2, W, H, T, T_vals, byte_count,
  coord_count (= byte_count, for agent_decompress), temporal_mode,
  t_ranges [[t, start, end], ...], compress_passes, cells_after, channels.
  channels[name] = {B0, passes, bases (strings), pads, hash, decoded_hash, data}
    hash         = sha256 over the stored cells (agent_decompress compatible)
    decoded_hash = sha256 over the decoded channel values

Compact format (schema v3, skill_type='text_cube_compact'):
  Stores the r channel only, as independently compressed blocks (codec per
  block: none | zlib | lzma). x, y, t, g, b are re-derived from r, W and
  t_ranges. Each block carries a payload hash and a decoded-block hash, so a
  partial decode (decompress_turn) is fully verified for the bytes returned.
  g_hist (9 counts) lets infer_text work without decoding. expand_to_cube()
  regenerates a v2 cube; compact_from_cube() shrinks a v1/v2 cube.

Reads: schema v3, v2, v1 text cubes (bases/pads, no t channel), and the legacy
flat_lengths schema (single shared base).

Pure Python stdlib -- no external dependencies.
"""

import sys, os, json, hashlib, math, argparse, base64, zlib, lzma
from bisect import bisect_right

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)      # packed cells are very large ints


# -- Token type classification (g-channel) -----------------------------------

def _token_type(b: int) -> int:
    if b == 32:              return 10   # space
    if b == 10:              return 20   # newline
    if b == 9:               return 30   # tab
    if 65 <= b <= 90:        return 40   # UPPER
    if 97 <= b <= 122:       return 50   # lower
    if 48 <= b <= 57:        return 60   # digit
    if b < 32 or b == 127:   return 70   # ctrl
    if b >= 128:             return 90   # UTF-8 multi-byte
    return 80                            # punct

_TYPE_NAMES = {
    10: 'space', 20: 'newline', 30: 'tab', 40: 'UPPER',
    50: 'lower', 60: 'digit', 70: 'ctrl', 80: 'punct', 90: 'multi',
}


# -- Rolling context hash (b-channel) ----------------------------------------

def _rolling_hash(byte: int, prev: int) -> int:
    return ((prev ^ byte) * 31 + (prev >> 3)) & 0xFF


# -- Temporal index (t-channel) ----------------------------------------------

def _temporal_index(i: int, mode, turn_boundaries=None,
                    chunk_size: int = 512, ts_resolution_ms: int = 100) -> int:
    if mode is None:
        return 0
    if mode == 'conv':
        if not turn_boundaries:
            return 0
        return max(0, bisect_right(turn_boundaries, i) - 1)
    if mode in ('doc', 'stream'):
        return i // max(1, chunk_size)
    raise ValueError(f'unknown temporal_mode: {mode!r}')


# -- Utilities ---------------------------------------------------------------

def _next_pow2(n: int) -> int:
    p = 2
    while p < n:
        p <<= 1
    return p


def _hash_cells(data) -> str:
    """sha256 over stored cells -- identical to agent_decompress._sha256."""
    return 'sha256:' + hashlib.sha256(
        json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def _hash_values(values) -> str:
    """sha256 over decoded channel values."""
    return 'sha256:' + hashlib.sha256(
        ','.join(map(str, values)).encode()).hexdigest()


def _legacy_sha12(values) -> str:
    return hashlib.sha256(','.join(map(str, values)).encode()).hexdigest()[:12]


# -- 4-to-1 positional packing with escalating bases -------------------------

def _pack_pass(values: list, B: int):
    """One 4->1 pass. Inputs must be digits < B. Returns (cells, pad)."""
    pad = (-len(values)) % 4
    v = values + [0] * pad
    B2 = B * B
    B3 = B2 * B
    out = [v[i] * B3 + v[i + 1] * B2 + v[i + 2] * B + v[i + 3]
           for i in range(0, len(v), 4)]
    return out, pad


def _unpack_cell(v: int, B: int):
    d = v % B;  v //= B
    c = v % B;  v //= B
    b = v % B;  a = v // B
    return a, b, c, d


def _apply(values: list, B0: int, passes: int):
    """Pack `passes` times with B_k = B0 ** (4 ** (k-1)). -> (cells, bases, pads)."""
    cur, bases, pads, B = list(values), [], [], B0
    for _ in range(passes):
        cur, pad = _pack_pass(cur, B)
        bases.append(B)
        pads.append(pad)
        B = B ** 4
    return cur, bases, pads


def _reverse(values: list, bases: list, pads: list) -> list:
    cur = list(values)
    for B, pad in zip(reversed(bases), reversed(pads)):
        exp = []
        for v in cur:
            exp.extend(_unpack_cell(v, B))
        cur = exp[:len(exp) - pad] if pad else exp
    return cur


def _reverse_range(cells: list, bases: list, lo: int, hi: int) -> list:
    """Decode level-0 values [lo, hi) touching only the cells that cover them."""
    if hi <= lo:
        return []
    span = 4 ** len(bases)                 # level-0 values per final cell
    j0, j1 = lo // span, (hi - 1) // span
    cur = cells[j0:j1 + 1]
    for B in reversed(bases):
        exp = []
        for v in cur:
            exp.extend(_unpack_cell(v, B))
        cur = exp                          # tail padding lies beyond hi: no trim
    off = lo - j0 * span
    return cur[off:off + (hi - lo)]


def _probe_passes(values: list, B0: int, max_probe: int = 10) -> int:
    """Pass count that minimises serialized size (stops at first growth)."""
    best_p = 0
    best_size = len(json.dumps(values, separators=(',', ':')))
    cur, B = list(values), B0
    for p in range(1, max_probe + 1):
        if len(cur) <= 1:
            break
        cur, _ = _pack_pass(cur, B)
        B = B ** 4
        size = len(json.dumps(cur, separators=(',', ':')))
        if size >= best_size:
            break
        best_p, best_size = p, size
    return best_p


def _legacy_decompress(values: list, B: int, flat_lengths: list) -> list:
    """Reader for the legacy single-base flat_lengths schema."""
    cur = list(values)
    for target_n in reversed(flat_lengths[:-1]):
        exp = []
        for v in cur:
            d = v % B;  v //= B
            c = v % B;  v //= B
            bb = v % B; v //= B
            exp.extend([v, bb, c, d])
        cur = exp[:target_n]
    return cur


# -- Core encode / decode ----------------------------------------------------

def encode_text(text: str, W: int = 256, temporal_mode=None,
                turn_boundaries=None, chunk_size: int = 512,
                ts_resolution_ms: int = 100) -> list:
    """Encode UTF-8 text -> list of (x, y, t, r, g, b) 6-tuples."""
    if temporal_mode == 'conv' and turn_boundaries and \
            list(turn_boundaries) != sorted(turn_boundaries):
        raise ValueError('turn_boundaries must be sorted ascending')
    raw = text.encode('utf-8')
    coords = []
    h = 0
    for i, byte in enumerate(raw):
        t = _temporal_index(i, temporal_mode, turn_boundaries,
                            chunk_size, ts_resolution_ms)
        h = _rolling_hash(byte, h)
        coords.append((i % W, i // W, t, byte, _token_type(byte), h))
    return coords


def decode_text(coords: list) -> str:
    """Recover text from (x,y,t,r,g,b) coords via sort by (y,x)."""
    ordered = sorted(coords, key=lambda c: (c[1], c[0]))
    return bytes(c[3] for c in ordered).decode('utf-8')


# -- Skill dict build / load / verify ----------------------------------------

_NAMES = ('x', 'y', 't', 'r', 'g', 'b')


def _build_skill(coords: list, W: int, passes_override=None,
                 temporal_mode=None) -> dict:
    n = len(coords)
    ch = {name: [c[k] for c in coords] for k, name in enumerate(_NAMES)}
    H = (max(ch['y']) + 1) if n else 1
    t_vals = sorted(set(ch['t'])) if n else [0]
    max_t = max(ch['t']) if n else 0

    B0 = {
        'x': _next_pow2(W),
        'y': _next_pow2(H),
        't': _next_pow2(max_t + 1),   # base must exceed max(t), not just count(T)
        'r': 256, 'g': 128, 'b': 256,
    }

    channels = {}
    for name in _NAMES:
        vals = ch[name]
        if vals and max(vals) >= B0[name]:
            raise ValueError(f'channel {name}: value {max(vals)} >= base {B0[name]}')
        p = passes_override if passes_override is not None \
            else _probe_passes(vals, B0[name])
        cells, bases, pads = _apply(vals, B0[name], p)
        channels[name] = {
            'B0': B0[name], 'passes': p,
            'bases': [str(b) for b in bases], 'pads': pads,
            'hash': _hash_cells(cells),
            'decoded_hash': _hash_values(vals),
            'data': cells,
        }

    t_ranges = []
    for i, t in enumerate(ch['t']):
        if t_ranges and t_ranges[-1][0] == t:
            t_ranges[-1][2] = i + 1
        else:
            t_ranges.append([t, i, i + 1])

    return {
        'skill_type': 'text_cube', 'version': 2,
        'W': W, 'H': H, 't': 0,
        'T': len(t_vals), 'T_vals': t_vals,
        'byte_count': n, 'coord_count': n,
        'temporal_mode': temporal_mode,
        't_ranges': t_ranges,
        'compress_passes': max(c['passes'] for c in channels.values()),
        'cells_after': len(channels['r']['data']),
        'channels': channels,
    }


def _load_skill(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _n_of(skill: dict) -> int:
    for k in ('byte_count', 'coord_count', 'n'):
        if k in skill:
            return skill[k]
    raise ValueError('skill has no byte_count / coord_count')


def _channel_values(ch: dict, n: int) -> list:
    if 'bases' in ch:
        return _reverse(ch['data'], [int(b) for b in ch['bases']], ch['pads'])[:n]
    if 'flat_lengths' in ch:
        return _legacy_decompress(ch['data'], ch['B0'], ch['flat_lengths'])[:n]
    raise ValueError('unrecognised channel schema')


def _verify_stored(skill: dict, names=None):
    """Cheap check: hash of stored cells. No decoding."""
    chans = skill['channels']
    for name in (names or list(chans)):
        ch = chans[name]
        if 'hash' in ch and _hash_cells(ch['data']) != ch['hash']:
            raise ValueError(f'channel {name}: stored-cell hash mismatch')


def _decode_all(skill: dict) -> dict:
    """Verify (stored + decoded hashes) and decode every channel."""
    n = _n_of(skill)
    dec = {}
    for name, ch in skill['channels'].items():
        if 'hash' in ch and _hash_cells(ch['data']) != ch['hash']:
            raise ValueError(f'channel {name}: stored-cell hash mismatch')
        vals = _channel_values(ch, n)
        if 'decoded_hash' in ch:
            ok = _hash_values(vals) == ch['decoded_hash']
        elif 'sha256' in ch:
            ok = _legacy_sha12(vals) == ch['sha256']
        else:
            ok = True                       # v1: stored-cell hash only
        if not ok:
            raise ValueError(f'channel {name}: decoded hash mismatch')
        dec[name] = vals
    return dec


def _zip_coords(dec: dict, n: int) -> list:
    t = dec.get('t') or [0] * n
    return [(dec['x'][i], dec['y'][i], t[i], dec['r'][i], dec['g'][i], dec['b'][i])
            for i in range(n)]


# -- Compact format (schema v3): r-only, block-compressed ---------------------

_G_ORDER = (10, 20, 30, 40, 50, 60, 70, 80, 90)
_TOKEN_TABLE = [_token_type(_b) for _b in range(256)]
_MIN_BLOCK = 16 * 1024
_MAX_BLOCK = 64 * 1024
_CODECS = ('auto', 'none', 'zlib', 'lzma')


def _sha_bytes(b: bytes) -> str:
    return 'sha256:' + hashlib.sha256(b).hexdigest()


def _is_compact(skill: dict) -> bool:
    return skill.get('skill_type') == 'text_cube_compact'


def _plan_blocks(n: int, t_ranges: list, min_block: int = _MIN_BLOCK,
                 max_block: int = _MAX_BLOCK) -> list:
    """[start, end) blocks: cut at t-run starts, split at max_block, then
    coalesce small neighbours while the combined size stays <= max_block."""
    if n == 0:
        return []
    cuts = sorted({0, n} | {lo for _, lo, _ in t_ranges if 0 <= lo < n})
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        for st in range(a, b, max_block):
            segs.append([st, min(st + max_block, b)])
    blocks, cur = [], segs[0]
    for seg in segs[1:]:
        if (cur[1] - cur[0]) < min_block and (seg[1] - cur[0]) <= max_block:
            cur = [cur[0], seg[1]]
        else:
            blocks.append(cur)
            cur = seg
    blocks.append(cur)
    if (len(blocks) > 1 and (blocks[-1][1] - blocks[-1][0]) < min_block
            and (blocks[-1][1] - blocks[-2][0]) <= max_block):
        last = blocks.pop()
        blocks[-1] = [blocks[-1][0], last[1]]
    return blocks


def _encode_block(raw: bytes, codec: str):
    """-> (codec_name, payload). 'auto' keeps the smallest (ties: none<zlib<lzma)."""
    if codec == 'none':
        return 'none', raw
    cands = {'none': raw}
    if codec in ('auto', 'zlib'):
        cands['zlib'] = zlib.compress(raw, 9)
    if codec in ('auto', 'lzma'):
        cands['lzma'] = lzma.compress(raw, format=lzma.FORMAT_ALONE,
                                      preset=9 | lzma.PRESET_EXTREME)
    if codec != 'auto':
        return codec, cands[codec]
    best = min(cands, key=lambda k: (len(cands[k]), ('none', 'zlib', 'lzma').index(k)))
    return best, cands[best]


def _decode_block(b: dict) -> bytes:
    """Decode one block; verifies payload hash, decoded hash, and length."""
    try:
        payload = base64.b64decode(b['data'], validate=True)
    except Exception:
        raise ValueError(f"block @{b.get('start')}: payload is not valid base64")
    if _sha_bytes(payload) != b['hash']:
        raise ValueError(f"block @{b['start']}: payload hash mismatch")
    try:
        if b['codec'] == 'none':
            raw = payload
        elif b['codec'] == 'zlib':
            raw = zlib.decompress(payload)
        elif b['codec'] == 'lzma':
            raw = lzma.decompress(payload)
        else:
            raise ValueError(f"block @{b['start']}: unknown codec {b['codec']!r}")
    except (zlib.error, lzma.LZMAError, EOFError):
        raise ValueError(f"block @{b['start']}: payload failed to decompress")
    if len(raw) != b['end'] - b['start'] or _sha_bytes(raw) != b['raw_hash']:
        raise ValueError(f"block @{b['start']}: decoded hash mismatch")
    return raw


def _compact_raw(skill: dict) -> bytes:
    """Full decode + full verification of a compact skill."""
    parts, pos = [], 0
    for b in skill['blocks']:
        if b['start'] != pos:
            raise ValueError(f"block gap or overlap at byte {pos}")
        parts.append(_decode_block(b))
        pos = b['end']
    raw = b''.join(parts)
    if len(raw) != skill['byte_count'] or pos != skill['byte_count']:
        raise ValueError('compact: byte_count mismatch')
    if _sha_bytes(raw) != skill['raw_hash']:
        raise ValueError('compact: full-text hash mismatch')
    hist = [0] * 9
    idx = {g: i for i, g in enumerate(_G_ORDER)}
    for byte in raw:
        hist[idx[_TOKEN_TABLE[byte]]] += 1
    if hist != skill['g_hist']:
        raise ValueError('compact: g_hist mismatch')
    return raw


def _compact_turn(skill: dict, turn_index: int) -> str:
    """Partial decode: only blocks overlapping the turn are decoded (each verified)."""
    blocks = skill['blocks']
    starts = [b['start'] for b in blocks]
    cache, out = {}, bytearray()
    for t, lo, hi in skill['t_ranges']:
        if t != turn_index:
            continue
        j = bisect_right(starts, lo) - 1
        pos = lo
        while pos < hi:
            if j not in cache:
                cache[j] = _decode_block(blocks[j])
            b = blocks[j]
            stop = min(hi, b['end'])
            out += cache[j][pos - b['start']:stop - b['start']]
            pos = stop
            j += 1
    return bytes(out).decode('utf-8') if out else ''


def _derive_coords(raw: bytes, W: int, t_ranges: list) -> list:
    """Rebuild (x,y,t,r,g,b) tuples from r alone -- bit-exact with encode_text."""
    n = len(raw)
    t_arr = [0] * n
    for t, lo, hi in t_ranges:
        t_arr[lo:hi] = [t] * (hi - lo)
    out, h = [], 0
    for i, byte in enumerate(raw):
        h = _rolling_hash(byte, h)
        out.append((i % W, i // W, t_arr[i], byte, _TOKEN_TABLE[byte], h))
    return out


def _coords_of(skill: dict) -> list:
    if _is_compact(skill):
        return _derive_coords(_compact_raw(skill), skill['W'], skill['t_ranges'])
    return _zip_coords(_decode_all(skill), _n_of(skill))


def _verify_any(skill: dict):
    if _is_compact(skill):
        _compact_raw(skill)
    else:
        _decode_all(skill)


def _classify(dist: dict, n: int) -> str:
    total = max(n, 1)
    letters = dist[40] + dist[50]
    digits, punct, multi = dist[60], dist[80], dist[90]
    if multi / total > 0.10:
        return 'utf8-rich'
    if digits / total > 0.40:
        return 'numeric'
    if punct / max(letters + punct, 1) > 0.35:
        return 'code'
    if letters / total > 0.60:
        return 'prose'
    return 'mixed'


def _write_compact(raw: bytes, W: int, t_list: list, temporal_mode,
                   out_path: str, min_block: int, max_block: int,
                   codec: str, verbose: bool) -> dict:
    if codec not in _CODECS:
        raise ValueError(f'codec must be one of {_CODECS}')
    if not (1 <= min_block <= max_block):
        raise ValueError('need 1 <= min_block <= max_block')
    n = len(raw)
    t_ranges = []
    for i, t in enumerate(t_list):
        if t_ranges and t_ranges[-1][0] == t:
            t_ranges[-1][2] = i + 1
        else:
            t_ranges.append([t, i, i + 1])
    t_vals = sorted(set(t_list)) if n else [0]

    idx = {g: i for i, g in enumerate(_G_ORDER)}
    hist = [0] * 9
    for byte in raw:
        hist[idx[_TOKEN_TABLE[byte]]] += 1

    blocks, codecs_used = [], {}
    for lo, hi in _plan_blocks(n, t_ranges, min_block, max_block):
        chunk = raw[lo:hi]
        c, payload = _encode_block(chunk, codec)
        codecs_used[c] = codecs_used.get(c, 0) + 1
        blocks.append({'start': lo, 'end': hi, 'codec': c,
                       'hash': _sha_bytes(payload),
                       'raw_hash': _sha_bytes(chunk),
                       'data': base64.b64encode(payload).decode('ascii')})

    skill = {
        'skill_type': 'text_cube_compact', 'version': 3,
        'W': W, 'H': ((n - 1) // W + 1) if n else 1,
        'T': len(t_vals), 'T_vals': t_vals,
        'byte_count': n, 'temporal_mode': temporal_mode,
        't_ranges': t_ranges, 'g_hist': hist,
        'raw_hash': _sha_bytes(raw), 'blocks': blocks,
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(skill, f)
    size = os.path.getsize(out_path)
    result = {
        'path': out_path, 'bytes': size, 'kb': round(size / 1024, 2),
        'W': W, 'H': skill['H'], 'blocks': len(blocks),
        'codecs': codecs_used, 'ratio': round(n / max(size, 1), 3),
        'temporal_mode': temporal_mode, 'T': skill['T'],
    }
    if verbose:
        print(f"  -> {out_path}  {size / 1024:.1f} KB  compact  "
              f"blocks={len(blocks)} codecs={codecs_used}  "
              f"t-mode={temporal_mode or 'none'}  T={skill['T']}")
    return result


def compress_text_compact(text: str, out_path: str = 'text_cube.compact.skill',
                          width: int = None, temporal_mode=None,
                          turn_boundaries=None, chunk_size: int = 512,
                          ts_resolution_ms: int = 100,
                          min_block: int = _MIN_BLOCK, max_block: int = _MAX_BLOCK,
                          codec: str = 'auto', verbose: bool = True) -> dict:
    """Compress text to a compact r-only .skill (schema v3).

    width only affects the x,y that expand_to_cube() derives (default 256).
    Returns: {path, bytes, kb, W, H, blocks, codecs, ratio, temporal_mode, T}
    """
    W = width or 256
    if temporal_mode == 'conv' and turn_boundaries and \
            list(turn_boundaries) != sorted(turn_boundaries):
        raise ValueError('turn_boundaries must be sorted ascending')
    raw = text.encode('utf-8')
    t_list = [_temporal_index(i, temporal_mode, turn_boundaries,
                              chunk_size, ts_resolution_ms)
              for i in range(len(raw))]
    return _write_compact(raw, W, t_list, temporal_mode, out_path,
                          min_block, max_block, codec, verbose)


def compact_from_cube(in_path: str, out_path: str,
                      min_block: int = _MIN_BLOCK, max_block: int = _MAX_BLOCK,
                      codec: str = 'auto', verbose: bool = True) -> dict:
    """Shrink a v1/v2 cube to compact form. Source is fully verified first."""
    skill = _load_skill(in_path)
    if _is_compact(skill):
        raise ValueError('already compact')
    dec = _decode_all(skill)
    n = _n_of(skill)
    t_list = dec.get('t') or [0] * n
    return _write_compact(bytes(dec['r']), skill['W'], t_list,
                          skill.get('temporal_mode'), out_path,
                          min_block, max_block, codec, verbose)


def expand_to_cube(in_path: str, out_path: str, passes: int = None) -> dict:
    """Regenerate a schema-v2 cube (agent_decompress compatible) from a compact skill."""
    skill = _load_skill(in_path)
    if not _is_compact(skill):
        raise ValueError('not a compact skill')
    coords = _coords_of(skill)
    cube = _build_skill(coords, skill['W'], passes_override=passes,
                        temporal_mode=skill.get('temporal_mode'))
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(cube, f)
    return {'path': out_path, 'kb': round(os.path.getsize(out_path) / 1024, 2),
            'W': cube['W'], 'H': cube['H'], 'passes': cube['compress_passes']}


# -- Public API --------------------------------------------------------------

def compress_text(text: str, out_path: str = 'text_cube.skill',
                  width: int = None, passes: int = None,
                  verbose: bool = True, temporal_mode=None,
                  turn_boundaries=None, chunk_size: int = 512,
                  ts_resolution_ms: int = 100) -> dict:
    """Compress text to a .skill cube file.

    passes=None probes the size-minimising pass count per channel.
    Returns: {path, kb, passes, W, H, cells, ratio, temporal_mode, T}
    """
    if width is None:
        width, _ = probe_widths(text, widths=None,
                                temporal_mode=temporal_mode,
                                turn_boundaries=turn_boundaries,
                                chunk_size=chunk_size,
                                ts_resolution_ms=ts_resolution_ms)

    coords = encode_text(text, W=width, temporal_mode=temporal_mode,
                         turn_boundaries=turn_boundaries,
                         chunk_size=chunk_size,
                         ts_resolution_ms=ts_resolution_ms)
    skill = _build_skill(coords, width, passes_override=passes,
                         temporal_mode=temporal_mode)

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(skill, f)

    kb = os.path.getsize(out_path) / 1024
    raw_bytes = len(text.encode('utf-8'))
    result = {
        'path': out_path,
        'kb': round(kb, 2),
        'passes': skill['compress_passes'],
        'W': skill['W'],
        'H': skill['H'],
        'cells': skill['cells_after'],
        'ratio': round(raw_bytes / max(kb * 1024, 1), 3),
        'temporal_mode': temporal_mode,
        'T': skill['T'],
    }
    if verbose:
        print(f"  -> {out_path}  {kb:.1f} KB  "
              f"W={width} H={skill['H']}  "
              f"passes={skill['compress_passes']}  "
              f"t-mode={temporal_mode or 'none'}  "
              f"T={skill['T']}")
    return result


def decompress_text(skill_path: str) -> str:
    """Lossless full text recovery. Stored and decoded hashes verified."""
    skill = _load_skill(skill_path)
    if _is_compact(skill):
        return _compact_raw(skill).decode('utf-8')
    dec = _decode_all(skill)
    return decode_text(_zip_coords(dec, _n_of(skill)))


def decompress_turn(skill_path: str, turn_index: int) -> str:
    """Return only the bytes whose t == turn_index.

    Schema v2: true partial decode. Only the r-channel cells covering that
    turn are unpacked; other bytes and other channels are never decoded.
    Verification on this path is the stored-cell hash of the r channel only
    (use decompress_text / verify for the full decoded-hash check).
    Older files fall back to full decode + filter.
    """
    skill = _load_skill(skill_path)
    if _is_compact(skill):
        return _compact_turn(skill, turn_index)
    ch_r = skill['channels']['r']
    if 't_ranges' in skill and 'bases' in ch_r:
        _verify_stored(skill, ['r'])
        bases = [int(b) for b in ch_r['bases']]
        out = []
        for t, lo, hi in skill['t_ranges']:
            if t == turn_index:
                out.extend(_reverse_range(ch_r['data'], bases, lo, hi))
        return bytes(out).decode('utf-8') if out else ''
    dec = _decode_all(skill)
    coords = [c for c in _zip_coords(dec, _n_of(skill)) if c[2] == turn_index]
    return decode_text(coords) if coords else ''


def temporal_diff(skill_a: str, skill_b: str) -> dict:
    """Diff two .skill cubes by (x,y) coordinate keys (compares r-channel).

    Returns dict with added / removed / modified / unchanged.
    """
    def _load_map(path):
        return {(c[0], c[1]): c for c in _coords_of(_load_skill(path))}

    map_a = _load_map(skill_a)
    map_b = _load_map(skill_b)
    keys_a, keys_b = set(map_a), set(map_b)
    return {
        'added':     {k: map_b[k] for k in keys_b - keys_a},
        'removed':   {k: map_a[k] for k in keys_a - keys_b},
        'modified':  {k: (map_a[k], map_b[k])
                      for k in keys_a & keys_b
                      if map_a[k][3] != map_b[k][3]},
        'unchanged': {k: map_a[k]
                      for k in keys_a & keys_b
                      if map_a[k][3] == map_b[k][3]},
    }


def infer_text(skill_path: str) -> dict:
    """Classify text type from token-type counts. r is never decoded.

    Compact skills use the stored g_hist (unverified here; `verify` checks it).
    """
    skill = _load_skill(skill_path)
    if _is_compact(skill):
        dist = dict(zip(_G_ORDER, skill['g_hist']))
        n = skill['byte_count']
    else:
        _verify_stored(skill, ['g'])
        g_vals = _channel_values(skill['channels']['g'], _n_of(skill))
        n = len(g_vals)
        dist = {k: 0 for k in _G_ORDER}
        for v in g_vals:
            if v in dist:
                dist[v] += 1
    return {
        'type': _classify(dist, n), 'distribution': dist,
        'n': n, 'W': skill['W'], 'H': skill['H'],
        'temporal_mode': skill.get('temporal_mode'),
        'T': skill.get('T', 1),
    }


def probe_widths(text: str, widths=None, temporal_mode=None,
                 turn_boundaries=None, chunk_size: int = 512,
                 ts_resolution_ms: int = 100):
    """Try candidate widths; return (best_W, results_list)."""
    if widths is None:
        n = len(text.encode('utf-8'))
        sq = max(32, int(math.sqrt(n)))
        widths = sorted(set([64, 128, 256, 512, 1024, sq, min(n, sq * 2)]))
        widths = [w for w in widths if w >= 1] or [64]

    results = []
    for W in widths:
        coords = encode_text(text, W=W, temporal_mode=temporal_mode,
                             turn_boundaries=turn_boundaries,
                             chunk_size=chunk_size,
                             ts_resolution_ms=ts_resolution_ms)
        skill = _build_skill(coords, W, temporal_mode=temporal_mode)
        kb = len(json.dumps(skill)) / 1024
        results.append({
            'W': W, 'H': skill['H'],
            'passes': skill['compress_passes'],
            'cells': skill['cells_after'],
            'kb': round(kb, 2),
        })

    best = min(results, key=lambda r: r['kb'])
    return best['W'], results


# -- CLI ---------------------------------------------------------------------

def _cli():
    # Byte-exact text I/O: utf-8, and no \n <-> \r\n translation (Windows).
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding='utf-8', newline='')
        except Exception:
            pass

    ap = argparse.ArgumentParser(
        prog='cube_text_encoder',
        description='Text <-> (x,y,t,r,g,b) cube compression (v2 cube / v3 compact)',
    )
    sub = ap.add_subparsers(dest='cmd', required=True)

    pc = sub.add_parser('compress', help='Compress text -> .skill (cube, or --compact)')
    pc.add_argument('input', help='text file path or - for stdin')
    pc.add_argument('output', nargs='?', default='text_cube.skill')
    pc.add_argument('--width', type=int, default=None)
    pc.add_argument('--passes', type=int, default=None)
    pc.add_argument('--temporal-mode', dest='temporal_mode',
                    choices=['conv', 'doc', 'stream'], default=None)
    pc.add_argument('--turn-boundaries', dest='turn_boundaries', default=None,
                    help='conv mode: comma-separated byte offsets of turn starts')
    pc.add_argument('--chunk-size', dest='chunk_size', type=int, default=512)
    pc.add_argument('--ts-resolution-ms', dest='ts_resolution_ms',
                    type=int, default=100)
    pc.add_argument('--compact', action='store_true',
                    help='r-only block-compressed format (schema v3)')
    pc.add_argument('--min-block', dest='min_block', type=int, default=_MIN_BLOCK)
    pc.add_argument('--max-block', dest='max_block', type=int, default=_MAX_BLOCK)
    pc.add_argument('--codec', choices=list(_CODECS), default='auto')

    pd = sub.add_parser('decompress', help='Recover text from .skill')
    pd.add_argument('skill', help='.skill file path')
    pd.add_argument('--turn', type=int, default=None,
                    help='Only recover bytes from this turn index')

    pv = sub.add_parser('verify', help='Full hash verification, no output')
    pv.add_argument('skill')

    pi = sub.add_parser('infer', help='Classify text type without decoding r')
    pi.add_argument('skill')

    pp = sub.add_parser('probe-width', help='Find optimal cube grid width')
    pp.add_argument('input')
    pp.add_argument('--widths', default=None,
                    help='Comma-separated widths e.g. 64,128,256,512')

    ptd = sub.add_parser('temporal-diff', help='Diff two .skill files by (x,y)')
    ptd.add_argument('skill_a')
    ptd.add_argument('skill_b')

    pe = sub.add_parser('expand', help='Compact .skill -> v2 cube (agent_decompress readable)')
    pe.add_argument('input')
    pe.add_argument('output')
    pe.add_argument('--passes', type=int, default=None)

    pk = sub.add_parser('compact', help='v1/v2 cube -> compact .skill')
    pk.add_argument('input')
    pk.add_argument('output')
    pk.add_argument('--min-block', dest='min_block', type=int, default=_MIN_BLOCK)
    pk.add_argument('--max-block', dest='max_block', type=int, default=_MAX_BLOCK)
    pk.add_argument('--codec', choices=list(_CODECS), default='auto')

    args = ap.parse_args()

    if args.cmd == 'compress':
        if args.input == '-':
            text = sys.stdin.read()
        else:
            with open(args.input, 'r', encoding='utf-8', newline='') as f:
                text = f.read()
        tb = ([int(v) for v in args.turn_boundaries.split(',')]
              if args.turn_boundaries else None)
        if args.compact:
            compress_text_compact(text, out_path=args.output, width=args.width,
                                  temporal_mode=args.temporal_mode,
                                  turn_boundaries=tb, chunk_size=args.chunk_size,
                                  ts_resolution_ms=args.ts_resolution_ms,
                                  min_block=args.min_block, max_block=args.max_block,
                                  codec=args.codec, verbose=True)
        else:
            compress_text(text, out_path=args.output, width=args.width,
                          passes=args.passes, verbose=True,
                          temporal_mode=args.temporal_mode,
                          turn_boundaries=tb, chunk_size=args.chunk_size,
                          ts_resolution_ms=args.ts_resolution_ms)

    elif args.cmd == 'decompress':
        if args.turn is not None:
            sys.stdout.write(decompress_turn(args.skill, args.turn))
        else:
            sys.stdout.write(decompress_text(args.skill))

    elif args.cmd == 'verify':
        try:
            _verify_any(_load_skill(args.skill))
        except ValueError as e:
            print(f'FAIL: {e}')
            sys.exit(1)
        print('OK')

    elif args.cmd == 'infer':
        info = infer_text(args.skill)
        print(f"type       : {info['type']}")
        print(f"bytes      : {info['n']}")
        print(f"W x H      : {info['W']} x {info['H']}")
        print(f"t-mode     : {info['temporal_mode'] or 'none'}  T={info['T']}")
        print('token-type distribution:')
        for k in sorted(info['distribution']):
            v = info['distribution'][k]
            pct = 100 * v / max(info['n'], 1)
            print(f"  {_TYPE_NAMES[k]:8s}  {pct:5.1f}%  {'#' * max(1, int(pct / 2))}")

    elif args.cmd == 'probe-width':
        with open(args.input, 'r', encoding='utf-8', newline='') as f:
            text = f.read()
        widths = ([int(w) for w in args.widths.split(',')]
                  if args.widths else None)
        best_w, results = probe_widths(text, widths)
        print(f"{'W':>6}  {'H':>6}  {'passes':>6}  {'cells':>8}  {'KB':>8}")
        print('-' * 45)
        for r in results:
            marker = ' <' if r['W'] == best_w else ''
            print(f"{r['W']:>6}  {r['H']:>6}  {r['passes']:>6}  "
                  f"{r['cells']:>8}  {r['kb']:>8.2f}{marker}")

    elif args.cmd == 'temporal-diff':
        diff = temporal_diff(args.skill_a, args.skill_b)
        print(f"added      : {len(diff['added'])}")
        print(f"removed    : {len(diff['removed'])}")
        print(f"modified   : {len(diff['modified'])}")
        print(f"unchanged  : {len(diff['unchanged'])}")
        total = sum(len(v) for v in diff.values())
        if total:
            print(f"change rate: {100 * len(diff['modified']) / total:.1f}%")

    elif args.cmd == 'expand':
        r = expand_to_cube(args.input, args.output, passes=args.passes)
        print(f"  -> {r['path']}  {r['kb']} KB  v2 cube  W={r['W']} H={r['H']}")

    elif args.cmd == 'compact':
        compact_from_cube(args.input, args.output, min_block=args.min_block,
                          max_block=args.max_block, codec=args.codec, verbose=True)


if __name__ == '__main__':
    _cli()
