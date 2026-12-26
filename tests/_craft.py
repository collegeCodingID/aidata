"""Helpers for building hash-valid but structurally malformed AIDATA files in tests.

The metadata SHA-256 is *not* authentication (see docs/reliability.md): anyone who can
edit a file can recompute it. These helpers do exactly that, so tests exercise the
validation logic *behind* the hash check rather than just tripping the hash.
"""
import hashlib
import json
import struct

import numpy as np

from aidata import AIDATAWriter
from aidata.format import (
    FOOTER_FORMAT,
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC,
    VERSION,
    canonical_json_bytes,
)


def make_file(path, n=40, features=3, chunk_size=10, compression=True, dtype=np.float32):
    X = np.arange(n * features).reshape(n, features).astype(dtype)
    y = np.arange(n, dtype=np.int64)
    AIDATAWriter(path).write(
        X, y, chunk_size=chunk_size, compression=compression, verbose=False
    )
    return X, y


def parse(path):
    with open(path, "rb") as f:
        b = f.read()
    _, _, msz, cc = struct.unpack(HEADER_FORMAT, b[:HEADER_SIZE])
    meta = json.loads(b[HEADER_SIZE:HEADER_SIZE + msz])
    io, isz = struct.unpack(FOOTER_FORMAT, b[-12:])
    idx = json.loads(b[io:io + isz])["chunks"]
    return {
        "meta": meta, "idx": idx, "payload": b[HEADER_SIZE + msz:io],
        "chunk_count": cc, "meta_size": msz,
    }


def build(out, parsed, meta=None, idx=None, payload=None, rehash=True,
          raw_meta=None, raw_index=None, gap=b"", chunk_count=None):
    """Re-assemble a file from (possibly mutated) parts.

    Index byte offsets are given relative to the *original* layout and are shifted
    automatically if the metadata block changes size.
    """
    meta = dict(parsed["meta"] if meta is None else meta)
    idx = [dict(c) for c in (parsed["idx"] if idx is None else idx)]
    payload = parsed["payload"] if payload is None else payload
    if raw_meta is not None:
        mb = raw_meta
    else:
        meta.pop("metadata_sha256", None)
        if rehash:
            meta["metadata_sha256"] = hashlib.sha256(canonical_json_bytes(meta)).hexdigest()
        else:
            meta["metadata_sha256"] = parsed["meta"]["metadata_sha256"]
        mb = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    delta = len(mb) - parsed["meta_size"]
    for c in idx:
        for k in ("x_offset", "y_offset"):
            v = c.get(k)
            if isinstance(v, int) and not isinstance(v, bool):
                c[k] = v + delta
    ib = raw_index if raw_index is not None else json.dumps(
        {"chunks": idx}, separators=(",", ":")).encode("utf-8")
    index_offset = HEADER_SIZE + len(mb) + len(payload) + len(gap)
    cc = parsed["chunk_count"] if chunk_count is None else chunk_count
    with open(out, "wb") as f:
        f.write(struct.pack(HEADER_FORMAT, MAGIC, VERSION, len(mb), cc))
        f.write(mb)
        f.write(payload)
        f.write(gap)
        f.write(ib)
        f.write(struct.pack(FOOTER_FORMAT, index_offset, len(ib)))
    return out
