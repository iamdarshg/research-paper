"""Immutable bit-packed XYZ geometry records. Raw source files are not cached."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

FORMAT = "xyz-binary-v1"

def source_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def record_path(root, source_hash, recipe, shape):
    identity = json.dumps([FORMAT, source_hash, recipe, list(shape)], separators=(",", ":"))
    return Path(root) / (hashlib.sha256(identity.encode()).hexdigest() + ".bits")

def read_record(path, shape):
    payload = Path(path).read_bytes()
    nbits = int(np.prod(shape))
    if len(payload) != 32 + (nbits + 7) // 8 or hashlib.sha256(payload[32:]).digest() != payload[:32]:
        raise ValueError(f"Invalid geometry cache record: {path}")
    return np.unpackbits(np.frombuffer(payload[32:], np.uint8), count=nbits).reshape(shape).astype(bool)

def write_record(path, volume):
    path = Path(path)
    values = np.asarray(volume)
    if values.ndim != 3 or not np.isin(values, [0, 1]).all() or not values.any():
        raise ValueError("Expected a nonempty binary XYZ volume")
    packed = np.packbits(values.astype(bool)).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".xyz-", delete=False) as f:
            tmp = Path(f.name)
            f.write(hashlib.sha256(packed).digest() + packed)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

def get_or_build(root, source_hash, recipe, shape, build):
    path = record_path(root, source_hash, recipe, shape)
    if path.exists():
        try:
            return read_record(path, shape)
        except ValueError:
            pass
    volume = np.asarray(build())
    if volume.shape != tuple(shape):
        raise ValueError("Builder returned unexpected XYZ dimensions")
    write_record(path, volume)
    return read_record(path, shape)
