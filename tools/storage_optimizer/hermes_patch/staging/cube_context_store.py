"""
Cube Context Store - Manages .skill files as compressed cube containers.
Stackable lossless 4→1 compression with SHA-256 integrity verification.

Patched 2026-11-28 (storage_optimizer Phase 4). Public API and the v1 save format are unchanged.
  - decompress(): trims each layer with the snapshot taken AT that depth (was snapshots.pop(),
    which picked a duplicate batch_* snapshot from the wrong depth and truncated the data)
  - snapshot_current(): skips a snapshot whose depth + hash already exist (no duplicate layers)
  - integrity_check(): verifies current cells against the recorded current hash
    (was: current vs the previous depth's snapshot hash -> always False once compressed);
    deep=True also verifies every layer down to depth 0
  - restore_snapshot(): new; used by integrity_verifier.recover_from_snapshot()
  - load_skill(): also reads text_compact_v3 cubes made by storage_optimizer from a
    cube_context_store (step S4); every block, the full text and each layer are verified
  - load_skill(): also follows cube_bundle_ref stubs into a folder's _bundle.cvb (step S5);
    payload, stream, member and every layer are verified; one decode per bundle per process
  - (2026-12-03) S4 / S5 files from other cube_context_store writers (layers zero-padded into cubes, own
    lengths and bases) carry a lineage 'layout': every layer is rebuilt as that writer stored it and checked
    against its original hashes, then held in this module's own convention (char_count = layer length,
    hashes over whole layers) so decompress() / integrity_check() verify it; snapshot fields this class
    does not have (e.g. flat_data_len) no longer stop load_skill
Original: JEPA\\storage_optimizer\\backup\\hermes_src\\cube_context_store.py.orig
"""

import json
import hashlib
import math
import base64
import zlib
import lzma
import os
import struct
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class Snapshot:
    depth: int
    label: str
    side: int
    char_count: int
    hash: str
    flat_data: List[int]


_SNAP_FIELDS = ("depth", "label", "side", "char_count", "hash", "flat_data")


def _snapshot(s: dict) -> 'Snapshot':
    """A Snapshot from a stored dict; fields this class does not have are left out, a missing side is None."""
    return Snapshot(**{k: s.get(k) for k in _SNAP_FIELDS})


class CubeIntegrityError(Exception):
    """Raised when stored data does not match its recorded hash."""


class CubeContextStore:
    """
    Stores encoded cubes as .skill files with stackable 4:1 compression.
    Each compression layer is independently verifiable via SHA-256.
    """
    
    def __init__(self, label: str = "cube_context", side: int = 32):
        self.label = label
        self.side = side
        self.compression_depth = 0
        self.compression_bases: List[int] = []
        self.snapshots: List[Snapshot] = []
        self.current_flat_data: List[int] = []
        self.current_side = side
        self.max_ordinal = 1114111  # Max Unicode code point
        self.current_hash: Optional[str] = None   # recorded hash of current_flat_data
        self.source_format = "cube_context_store"
    
    def _compute_hash(self, flat_data: List[int]) -> str:
        raw = json.dumps(flat_data, separators=(',', ':')).encode()
        return "sha256:" + hashlib.sha256(raw).hexdigest()
    
    def _verify_hash(self, flat_data: List[int], stored_hash: str) -> bool:
        return self._compute_hash(flat_data) == stored_hash
    
    def encode_text(self, text: str) -> None:
        """Encode text into Level 0 cube (ordinal values)."""
        self.current_flat_data = [ord(c) for c in text]
        self.current_side = math.ceil(len(self.current_flat_data) ** (1/3)) + 1
        self.compression_bases = [self.max_ordinal + 1]
        self.compression_depth = 0
        self.snapshots = []
        self.current_hash = self._compute_hash(self.current_flat_data)
    
    def snapshot_current(self, label: str = "") -> None:
        """Save current cube state as snapshot before compression.
        A snapshot whose depth and hash already exist is not stored twice."""
        h = self._compute_hash(self.current_flat_data)
        if any(s.depth == self.compression_depth and s.hash == h for s in self.snapshots):
            return
        snap = Snapshot(
            depth=self.compression_depth,
            label=label or f"snapshot_depth_{self.compression_depth}",
            side=self.current_side,
            char_count=len(self.current_flat_data),
            hash=h,
            flat_data=self.current_flat_data.copy()
        )
        self.snapshots.append(snap)
    
    def compress(self) -> None:
        """Apply one 4→1 compression pass using base-B encoding."""
        if len(self.current_flat_data) < 4:
            raise ValueError("Not enough data to compress (need at least 4 values)")
        
        B = self.compression_bases[-1]
        
        # Snapshot before compression (deduplicated against an identical earlier snapshot)
        self.snapshot_current(label=f"pre_compress_depth_{self.compression_depth}")
        
        compressed = _pack_layer(self.current_flat_data, B)
        
        # Update state
        self.current_flat_data = compressed
        self.compression_depth += 1
        self.compression_bases.append(B ** 4)
        self.current_side = math.ceil(len(compressed) ** (1/3)) + 1
        self.current_hash = self._compute_hash(compressed)
    
    def _snapshot_at(self, depth: int) -> Optional[Snapshot]:
        """The snapshot recorded at a depth (the latest one, if several)."""
        at = [s for s in self.snapshots if s.depth == depth]
        return at[-1] if at else None
    
    def decompress(self) -> Tuple[str, bool]:
        """Revert one compression layer. Returns (recovered_text, integrity_ok)."""
        if self.compression_depth == 0:
            raise ValueError("Already at base layer (depth 0)")
        
        k = self.compression_depth - 1
        decompressed = _unpack_layer(self.current_flat_data, self.compression_bases[k])
        
        # Trim padding with the length recorded AT depth k (not simply the last snapshot)
        snapshot = self._snapshot_at(k)
        if snapshot is not None:
            decompressed = decompressed[:snapshot.char_count]
            integrity_ok = self._verify_hash(decompressed, snapshot.hash)
            self.current_side = snapshot.side
            self.current_hash = snapshot.hash
        else:
            integrity_ok = False
            self.current_side = math.ceil(len(decompressed) ** (1/3)) + 1
            self.current_hash = None
        
        self.snapshots = [s for s in self.snapshots if s.depth < k]
        self.current_flat_data = decompressed
        self.compression_depth = k
        self.compression_bases.pop()
        
        recovered_text = "".join(chr(c) for c in decompressed if 0 < c <= 1114111)
        return recovered_text, integrity_ok
    
    def decompress_all(self) -> List[Dict[str, Any]]:
        """Revert all layers, emitting snapshots in reverse order."""
        layers = []
        while self.compression_depth > 0:
            text, ok = self.decompress()
            layers.append({
                "depth": self.compression_depth + 1,
                "snapshot_text": text,
                "hash_valid": ok
            })
        # Base layer
        base_text = "".join(chr(c) for c in self.current_flat_data if c != 0)
        layers.append({
            "depth": 0,
            "original_text": base_text,
            "hash_valid": True
        })
        return list(reversed(layers))
    
    def integrity_check(self, deep: bool = False) -> bool:
        """Verify current level integrity against its recorded hash.
        deep=True also unpacks every layer and checks it against its snapshot hash
        (without changing the store)."""
        if self.current_hash is not None and \
                not self._verify_hash(self.current_flat_data, self.current_hash):
            return False
        if not deep:
            return True
        cur = self.current_flat_data
        for k in range(self.compression_depth - 1, -1, -1):
            snap = self._snapshot_at(k)
            if snap is None:
                return False
            cur = _unpack_layer(cur, self.compression_bases[k])[:snap.char_count]
            if not self._verify_hash(cur, snap.hash):
                return False
        return True
    
    def restore_snapshot(self, snapshot: Snapshot) -> None:
        """Make a snapshot the current state (snapshots at or above its depth are dropped)."""
        if not self._verify_hash(snapshot.flat_data, snapshot.hash):
            raise CubeIntegrityError(f"snapshot '{snapshot.label}' does not match its hash")
        k = snapshot.depth
        self.current_flat_data = list(snapshot.flat_data)
        self.compression_depth = k
        self.compression_bases = self.compression_bases[:k + 1]
        self.current_side = snapshot.side
        self.current_hash = snapshot.hash
        self.snapshots = [s for s in self.snapshots if s.depth < k]
    
    def utilization_pct(self) -> float:
        capacity = self.current_side ** 3
        return round((len(self.current_flat_data) / capacity) * 100, 2)
    
    def save_skill(self, path: str) -> None:
        """Write .skill JSON file (v1 format, unchanged)."""
        skill_data = {
            "skill_type": "cube_context_store",
            "version": 1,
            "label": self.label,
            "char_count": len(self.current_flat_data),
            "compression_depth": self.compression_depth,
            "compression_bases": self.compression_bases,
            "snapshots": [asdict(s) for s in self.snapshots],
            "current": {
                "depth": self.compression_depth,
                "side": self.current_side,
                "hash": self._compute_hash(self.current_flat_data),
                "flat_data": self.current_flat_data
            }
        }
        with open(path, 'w') as f:
            json.dump(skill_data, f, indent=2)
    
    @classmethod
    def load_skill(cls, path: str) -> 'CubeContextStore':
        """Read a .skill file and restore state.
        Reads cube_context_store v1 (incl. storage_optimizer ccs_v1_min) and text_cube_compact
        files carrying cube_context_store lineage (storage_optimizer S4)."""
        with open(path, 'r') as f:
            data = json.load(f)
        if data.get("skill_type") == "text_cube_compact":
            return cls._from_compact(data)
        if data.get("skill_type") == "cube_bundle_ref":
            return cls._from_bundle_ref(data, path)
        if data.get("skill_type") != "cube_context_store":
            raise ValueError(f"not a cube_context_store skill: {data.get('skill_type')!r}")
        
        store = cls(label=data["label"])
        store.compression_depth = data["compression_depth"]
        store.compression_bases = data["compression_bases"]
        store.snapshots = [_snapshot(s) for s in data["snapshots"]]
        store.current_flat_data = data["current"]["flat_data"]
        store.current_side = data["current"].get("side")
        store.current_hash = data["current"].get("hash")
        store.source_format = "cube_context_store/ccs_v1_min" if data.get("_translate") \
            else "cube_context_store"
        return store
    
    @classmethod
    def _from_compact(cls, data: dict) -> 'CubeContextStore':
        """Rebuild the full layered state from a storage_optimizer S4 file.
        Verifies every block, the whole text, and every layer against the v1 hashes."""
        lin = data.get("lineage") or {}
        if lin.get("source_family") != "cube_context_store":
            raise ValueError("text_cube_compact file has no cube_context_store lineage")
        raw = _compact_bytes(data)
        if lin.get("canonical_hash") not in (None, data["raw_hash"]):
            raise CubeIntegrityError("lineage canonical_hash does not match raw_hash")
        return cls._from_lineage(lin, raw, "text_cube_compact")
    
    @classmethod
    def _from_bundle_ref(cls, stub: dict, stub_path: str) -> 'CubeContextStore':
        """S5: rebuild a member of the folder bundle the stub points to."""
        header, stream = _read_bundle(os.path.join(os.path.dirname(os.path.abspath(stub_path)), stub["bundle"]))
        m = header["members"].get(stub["member"])
        if m is None:
            raise CubeIntegrityError(f"member {stub['member']!r} not in bundle")
        raw = stream[m["off"]:m["off"] + m["len"]]
        if _sha_bytes(raw) != m["raw_hash"] or m["raw_hash"] != stub.get("canonical_hash"):
            raise CubeIntegrityError(f"member {stub['member']!r} hash mismatch")
        lin = json.loads(stream[m["skel_off"]:m["skel_off"] + m["skel_len"]])
        return cls._from_lineage(lin, raw, "cube_bundle")
    
    @classmethod
    def _from_lineage(cls, lin: dict, raw: bytes, fmt: str) -> 'CubeContextStore':
        """Re-pack every depth from canonical bytes and verify each layer against the v1 hashes."""
        skel = json.loads(json.dumps(lin["skeleton"]))
        if lin.get("layout"):
            return cls._from_layout(skel, lin["layout"], raw, fmt)
        bases = skel["compression_bases"]
        per = {0: [ord(c) for c in raw.decode("utf-8", "surrogatepass")]}
        for k in range(skel["compression_depth"]):
            per[k + 1] = _pack_layer(per[k], bases[k])
        
        store = cls(label=skel["label"])
        store.compression_depth = skel["compression_depth"]
        store.compression_bases = list(bases)
        store.snapshots = []
        for s in skel["snapshots"]:
            snap = Snapshot(**dict(s, flat_data=list(per[s["depth"]])))
            if not store._verify_hash(snap.flat_data, snap.hash):
                raise CubeIntegrityError(f"rebuilt layer {snap.depth} ('{snap.label}') hash mismatch")
            store.snapshots.append(snap)
        store.current_flat_data = per[store.compression_depth]
        store.current_side = skel["current"].get("side")
        store.current_hash = skel["current"].get("hash")
        if store.current_hash and not store._verify_hash(store.current_flat_data, store.current_hash):
            raise CubeIntegrityError("rebuilt current layer hash mismatch")
        store.source_format = fmt
        return store


    @classmethod
    def _from_layout(cls, skel: dict, lay: dict, raw: bytes, fmt: str) -> 'CubeContextStore':
        """Another writer's padded layers (lineage 'layout'): rebuild each stored list exactly, verify it
        against that writer's hash, then keep it in this class's convention (char_count = layer length)."""
        D, bases = skel["compression_depth"], [int(b) for b in skel["compression_bases"]]
        text = [ord(c) for c in raw.decode("utf-8", "surrogatepass")]
        if len(text) != lay["text_len"]:
            raise CubeIntegrityError("layout text length does not match the text")
        per = {0: text + [0] * ((lay["layer_len"][0] if D else len(text)) - len(text))}
        for k in range(D):
            p = _pack_layer(per[k], bases[k])
            n = lay["layer_len"][k + 1] if k + 1 < D else len(p)
            per[k + 1] = p + [0] * (n - len(p))
        store = cls(label=skel["label"])
        store.compression_depth = D
        store.compression_bases = list(bases)
        store.snapshots = []
        for s, n in zip(skel["snapshots"], lay["stored_len"]["snapshots"]):
            cells = per[s["depth"]] + [0] * (n - len(per[s["depth"]]))
            if store._compute_hash(cells) != s["hash"]:
                raise CubeIntegrityError(f"rebuilt layer {s['depth']} ('{s['label']}') hash mismatch")
            store.snapshots.append(_snapshot(dict(s, flat_data=cells, char_count=len(cells))))
        top = per[D] + [0] * (lay["stored_len"]["current"] - len(per[D]))
        if store._compute_hash(top[:lay["current_hash_len"]]) != skel["current"].get("hash"):
            raise CubeIntegrityError("rebuilt current layer hash mismatch")
        store.current_flat_data = top
        store.current_side = skel["current"].get("side")
        store.current_hash = store._compute_hash(top)      # verified above; held over the whole layer
        store.source_format = fmt
        return store


# -- layer packing ------------------------------------------------------------

def _pack_layer(values: List[int], B: int) -> List[int]:
    """Groups of 4, zero-padded at the end: a*B^3 + b*B^2 + c*B + d."""
    v = list(values) + [0] * (-len(values) % 4)
    return [v[i] * B**3 + v[i + 1] * B**2 + v[i + 2] * B + v[i + 3] for i in range(0, len(v), 4)]


def _unpack_layer(cells: List[int], B: int) -> List[int]:
    out = []
    for val in cells:
        out.extend(decompress_quad(val, B))
    return out


# -- text_cube_compact blocks (schema v3, cube_text_encoder) ------------------

def _sha_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def _compact_bytes(data: dict) -> bytes:
    """Decode + verify every block (payload hash, decoded hash, length) and the whole text."""
    parts, pos = [], 0
    for b in data["blocks"]:
        if b["start"] != pos:
            raise CubeIntegrityError(f"block gap or overlap at byte {pos}")
        payload = base64.b64decode(b["data"], validate=True)
        if _sha_bytes(payload) != b["hash"]:
            raise CubeIntegrityError(f"block @{b['start']}: payload hash mismatch")
        codec = b["codec"]
        raw = payload if codec == "none" else zlib.decompress(payload) if codec == "zlib" \
            else lzma.decompress(payload) if codec == "lzma" else None
        if raw is None:
            raise ValueError(f"block @{b['start']}: unknown codec {codec!r}")
        if len(raw) != b["end"] - b["start"] or _sha_bytes(raw) != b["raw_hash"]:
            raise CubeIntegrityError(f"block @{b['start']}: decoded hash mismatch")
        parts.append(raw)
        pos = b["end"]
    raw = b"".join(parts)
    if len(raw) != data["byte_count"] or _sha_bytes(raw) != data["raw_hash"]:
        raise CubeIntegrityError("compact: full-text hash mismatch")
    return raw


_BUNDLES: Dict[str, Any] = {}


def _read_bundle(path: str):
    """Decode + verify a _bundle.cvb once per process (cache keyed by path, size, mtime)."""
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if _BUNDLES.get(path, (None,))[0] == key:
        return _BUNDLES[path][1]
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"CUBEBND1":
        raise ValueError(f"{path}: not a cube bundle")
    n = struct.unpack("<I", b[8:12])[0]
    header = json.loads(b[12:12 + n])
    payload = b[12 + n:]
    if _sha_bytes(payload) != header["payload_hash"]:
        raise CubeIntegrityError("bundle payload hash mismatch")
    stream = lzma.decompress(payload)
    if len(stream) != header["stream_len"] or _sha_bytes(stream) != header["stream_hash"]:
        raise CubeIntegrityError("bundle stream hash mismatch")
    _BUNDLES[path] = (key, (header, stream))
    return header, stream


def compress_quad(a: int, b: int, c: int, d: int, B: int) -> int:
    """4 values → 1 via base-B encoding."""
    return a * (B**3) + b * (B**2) + c * B + d


def decompress_quad(n: int, B: int) -> Tuple[int, int, int, int]:
    """1 value → 4 via base-B decoding."""
    d = n % B
    c = (n // B) % B
    b = (n // (B**2)) % B
    a = (n // (B**3)) % B
    return a, b, c, d
