from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
import threading
import zlib
from collections import OrderedDict
from typing import Any

import numpy as np

from ._validation import is_integer
from .exceptions import InvalidAIDATAFile, UnsupportedVersion
from .format import (
    FOOTER_FORMAT,
    FOOTER_SIZE,
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC,
    VERSION,
    canonical_json_bytes,
)

# Deflate cannot expand data by more than ~1032:1. A chunk that *declares* a larger
# raw/stored ratio cannot be genuine, so it is rejected at open time, before any
# decompression buffer is allocated. This bounds memory per chunk by the file size.
_MAX_ZLIB_RATIO = 1100
_ZLIB_SLACK = 1024
# NumPy itself supports at most 64 dimensions.
_MAX_NDIM = 64
_HAS_PREAD = hasattr(os, "pread")


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name!r} is not allowed")


def _json_loads(data: bytes):
    return json.loads(data.decode("utf-8"), parse_constant=_reject_constant)


def _int_field(value: Any, what: str) -> int:
    """Return ``value`` if it is a genuine JSON integer (not bool/float/str)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidAIDATAFile(
            f"Invalid {what}: expected an integer, got {type(value).__name__}"
        )
    return value


def _shape_field(value: Any, what: str) -> tuple:
    if not isinstance(value, list):
        raise InvalidAIDATAFile(f"Invalid {what}: expected a list of integers")
    if len(value) > _MAX_NDIM:
        raise InvalidAIDATAFile(f"Invalid {what}: more than {_MAX_NDIM} dimensions")
    return tuple(_int_field(v, f"{what} entry") for v in value)


class AIDATAReader:
    """Validated, cached reader for AIDATA v1 files.

    Thread safety: a reader may be shared between threads. On POSIX, chunk bytes
    are fetched with ``os.pread`` (no shared file position, also safe across
    ``fork``); elsewhere reads are serialised with a lock. The chunk cache is
    protected by a lock.

    Memory: the cache is bounded by *chunk count* (``cache_size``), so worst-case
    cached bytes are ``cache_size * (x_chunk_bytes + y_chunk_bytes)``; see
    ``cache_info()["cached_bytes"]``. Pass ``max_chunk_bytes`` to refuse files whose
    chunks exceed a size you are willing to hold in RAM (default: no hard cap,
    but declared sizes are always bounded by the file size, see ``_MAX_ZLIB_RATIO``).
    """

    def __init__(self, path, cache_size=8, max_chunk_bytes=None):
        # Everything close()/__del__ touch must exist before any validation can raise.
        self._file = None
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0
        self._file_size = 0
        self._data_start = 0
        self._index_offset = 0

        if not is_integer(cache_size) or cache_size <= 0:
            raise ValueError("cache_size must be a positive integer (got {!r})".format(cache_size))
        if max_chunk_bytes is not None and (not is_integer(max_chunk_bytes) or max_chunk_bytes <= 0):
            raise ValueError(
                "max_chunk_bytes must be a positive integer or None (got {!r})".format(max_chunk_bytes)
            )

        self.path = str(path)
        self.cache_size = int(cache_size)
        self.max_chunk_bytes = None if max_chunk_bytes is None else int(max_chunk_bytes)

        try:
            self._file = open(self.path, "rb")
            self._file.seek(0, 2)
            self._file_size = self._file.tell()
            if self._file_size < HEADER_SIZE + FOOTER_SIZE:
                raise InvalidAIDATAFile("File is too small to be a valid AIDATA file")

            self._file.seek(0)
            header = self._file.read(HEADER_SIZE)
            if len(header) != HEADER_SIZE:
                raise InvalidAIDATAFile("Truncated header")
            magic, version, metadata_size, chunk_count = struct.unpack(HEADER_FORMAT, header)

            if magic != MAGIC:
                raise InvalidAIDATAFile("Invalid AIDATA magic")
            if version != VERSION:
                raise UnsupportedVersion(f"Unsupported AIDATA version: {version}")
            if metadata_size > self._file_size - HEADER_SIZE - FOOTER_SIZE:
                raise InvalidAIDATAFile("Metadata extends beyond file")
            if metadata_size == 0:
                raise InvalidAIDATAFile("Metadata is empty")

            self.version = version
            self.chunk_count = int(chunk_count)
            metadata_bytes = self._file.read(metadata_size)
            if len(metadata_bytes) != metadata_size:
                raise InvalidAIDATAFile("Truncated metadata")
            try:
                self.metadata = _json_loads(metadata_bytes)
            except Exception as exc:
                raise InvalidAIDATAFile("Invalid metadata JSON") from exc

            self._validate_metadata(metadata_bytes)
            self._data_start = HEADER_SIZE + metadata_size

            self._file.seek(-FOOTER_SIZE, 2)
            footer = self._file.read(FOOTER_SIZE)
            if len(footer) != FOOTER_SIZE:
                raise InvalidAIDATAFile("Truncated footer")
            index_offset, index_size = struct.unpack(FOOTER_FORMAT, footer)
            self._index_offset = int(index_offset)

            if index_offset < self._data_start:
                raise InvalidAIDATAFile("Invalid index offset")
            if index_offset > self._file_size - FOOTER_SIZE:
                raise InvalidAIDATAFile("Index offset is outside the file")
            if index_size > self._file_size - FOOTER_SIZE - index_offset:
                raise InvalidAIDATAFile("Index extends beyond file")
            if index_offset + index_size != self._file_size - FOOTER_SIZE:
                raise InvalidAIDATAFile("Index does not end immediately before footer")

            self._file.seek(index_offset)
            index_bytes = self._file.read(index_size)
            if len(index_bytes) != index_size:
                raise InvalidAIDATAFile("Truncated index")
            try:
                index_container = _json_loads(index_bytes)
                self.index = index_container["chunks"]
            except Exception as exc:
                raise InvalidAIDATAFile("Invalid index JSON") from exc

            self._validate_index()
        except BaseException:
            if self._file is not None:
                self._file.close()
                self._file = None
            raise

        self._decompressor = self.metadata["compression"] == "zlib"

    # ------------------------------------------------------------------ validation
    def _validate_metadata(self, metadata_bytes: bytes) -> None:
        md = self.metadata
        if not isinstance(md, dict):
            raise InvalidAIDATAFile("Metadata must be a JSON object")

        required = {
            "format", "version", "samples", "x_shape", "y_shape",
            "x_dtype", "y_dtype", "x_ndim", "y_ndim", "compression",
            "chunk_size", "checksum", "metadata_sha256",
        }
        missing = required.difference(md)
        if missing:
            raise InvalidAIDATAFile(f"Metadata missing required fields: {sorted(missing)}")

        if md["format"] != "AIDATA":
            raise InvalidAIDATAFile("Invalid metadata format")
        if _int_field(md["version"], "version") != VERSION:
            raise InvalidAIDATAFile("Metadata version does not match header")
        if md["checksum"] != "crc32":
            raise InvalidAIDATAFile("Unsupported checksum algorithm")
        if md["compression"] not in ("zlib", "none"):
            raise InvalidAIDATAFile("Unsupported compression")
        compression_level = _int_field(md.get("compression_level", 0), "compression_level")
        if md["compression"] == "zlib" and not 1 <= compression_level <= 9:
            raise InvalidAIDATAFile("Invalid zlib compression level")
        if md["compression"] == "none" and compression_level != 0:
            raise InvalidAIDATAFile("Compression level must be 0 when compression is disabled")

        samples = _int_field(md["samples"], "samples")
        chunk_size = _int_field(md["chunk_size"], "chunk_size")
        x_shape = _shape_field(md["x_shape"], "x_shape")
        y_shape = _shape_field(md["y_shape"], "y_shape")
        x_ndim = _int_field(md["x_ndim"], "x_ndim")
        y_ndim = _int_field(md["y_ndim"], "y_ndim")
        if not isinstance(md["x_dtype"], str) or not isinstance(md["y_dtype"], str):
            raise InvalidAIDATAFile("Invalid metadata types")
        try:
            x_dtype = np.dtype(md["x_dtype"])
            y_dtype = np.dtype(md["y_dtype"])
        except Exception as exc:
            raise InvalidAIDATAFile("Invalid metadata types") from exc

        if samples < 0 or chunk_size <= 0:
            raise InvalidAIDATAFile("Invalid samples or chunk_size")
        if len(x_shape) < 2 or len(y_shape) < 1:
            raise InvalidAIDATAFile("Invalid array dimensions")
        if x_shape[0] != samples or y_shape[0] != samples:
            raise InvalidAIDATAFile("Metadata shapes do not match sample count")
        if any(v < 0 for v in x_shape + y_shape):
            raise InvalidAIDATAFile("Negative dimensions are not allowed")
        if samples > 0 and (any(v == 0 for v in x_shape[1:]) or any(v == 0 for v in y_shape[1:])):
            raise InvalidAIDATAFile("Non-empty datasets cannot have zero-sized sample dimensions")
        for dt in (x_dtype, y_dtype):
            if dt.hasobject or dt.fields or dt.kind == "V" or dt.itemsize == 0:
                raise InvalidAIDATAFile("Unsupported dtype in metadata")
        if not x_dtype.isnative or not y_dtype.isnative:
            raise InvalidAIDATAFile("AIDATA requires native-endian dtypes")
        if x_ndim != len(x_shape) or y_ndim != len(y_shape):
            raise InvalidAIDATAFile("ndim does not match shape")

        # Verify metadata hash after removing the hash field itself.
        supplied_hash = md["metadata_sha256"]
        if not isinstance(supplied_hash, str):
            raise InvalidAIDATAFile("Metadata SHA-256 mismatch")
        canonical = {k: v for k, v in md.items() if k != "metadata_sha256"}
        try:
            expected_hash = hashlib.sha256(canonical_json_bytes(canonical)).hexdigest()
        except (TypeError, ValueError, RecursionError) as exc:
            raise InvalidAIDATAFile("Metadata cannot be canonicalised for hash verification") from exc
        if supplied_hash != expected_hash:
            raise InvalidAIDATAFile("Metadata SHA-256 mismatch")

        # Cache validated, normalised values so the hot read path never re-parses
        # (and can never be affected by later mutation of ``self.metadata``).
        self._samples = samples
        self._chunk_size = chunk_size
        self._x_dtype = x_dtype
        self._y_dtype = y_dtype
        self._x_tail = x_shape[1:]
        self._y_tail = y_shape[1:]

    def _validate_index(self) -> None:
        if not isinstance(self.index, list) or len(self.index) != self.chunk_count:
            raise InvalidAIDATAFile("Chunk count does not match index")

        samples = self._samples
        chunk_size = self._chunk_size
        # Python ints: cannot overflow, unlike np.prod(..., dtype=np.int64).
        x_per_sample = math.prod(self._x_tail) * self._x_dtype.itemsize
        y_per_sample = math.prod(self._y_tail) * self._y_dtype.itemsize
        zlib_mode = self.metadata["compression"] == "zlib"
        cap = self.max_chunk_bytes

        required = (
            "start", "end", "x_offset", "y_offset", "x_size", "y_size",
            "x_raw_size", "y_raw_size", "x_crc32", "y_crc32",
        )
        expected_start = 0
        previous_end = self._data_start
        for i, c in enumerate(self.index):
            if not isinstance(c, dict):
                raise InvalidAIDATAFile(f"Chunk {i} is not an object")
            if any(k not in c for k in required):
                raise InvalidAIDATAFile(f"Chunk {i} is missing required fields")
            try:
                start, end = _int_field(c["start"], "start"), _int_field(c["end"], "end")
                xo, yo = _int_field(c["x_offset"], "x_offset"), _int_field(c["y_offset"], "y_offset")
                xs, ys = _int_field(c["x_size"], "x_size"), _int_field(c["y_size"], "y_size")
                xrs = _int_field(c["x_raw_size"], "x_raw_size")
                yrs = _int_field(c["y_raw_size"], "y_raw_size")
                x_crc = _int_field(c["x_crc32"], "x_crc32")
                y_crc = _int_field(c["y_crc32"], "y_crc32")
            except InvalidAIDATAFile as exc:
                raise InvalidAIDATAFile(f"Chunk {i} contains invalid numeric fields ({exc})") from exc

            if start != expected_start or end <= start:
                raise InvalidAIDATAFile(f"Invalid sample range in chunk {i}")
            if end - start > chunk_size:
                raise InvalidAIDATAFile(f"Chunk {i} exceeds configured chunk_size")
            # Every chunk but the last holds exactly chunk_size samples. __getitem__ and
            # get_batch locate chunks with ``index // chunk_size`` and rely on this.
            if end != min(start + chunk_size, samples):
                raise InvalidAIDATAFile(f"Chunk {i} does not follow the fixed chunk_size layout")
            if min(xo, yo, xs, ys, xrs, yrs) < 0:
                raise InvalidAIDATAFile(f"Negative byte value in chunk {i}")
            if not (0 <= x_crc <= 0xFFFFFFFF and 0 <= y_crc <= 0xFFFFFFFF):
                raise InvalidAIDATAFile(f"Checksum out of range in chunk {i}")
            if xo != previous_end or yo != xo + xs:
                raise InvalidAIDATAFile(f"Chunk {i} has invalid/non-contiguous byte ranges")
            if yo + ys > self._index_offset:
                raise InvalidAIDATAFile(f"Chunk {i} overlaps the index")

            expected_x_raw = (end - start) * x_per_sample
            expected_y_raw = (end - start) * y_per_sample
            if xrs != expected_x_raw or yrs != expected_y_raw:
                raise InvalidAIDATAFile(f"Raw byte size mismatch in chunk {i}")
            if xs == 0 or ys == 0:
                raise InvalidAIDATAFile(f"Empty payload in chunk {i}")
            if zlib_mode:
                if xrs > xs * _MAX_ZLIB_RATIO + _ZLIB_SLACK or yrs > ys * _MAX_ZLIB_RATIO + _ZLIB_SLACK:
                    raise InvalidAIDATAFile(f"Chunk {i} declares an implausible compression ratio")
            elif xs != xrs or ys != yrs:
                raise InvalidAIDATAFile(f"Stored payload size does not match raw size in chunk {i}")
            if cap is not None and (xrs > cap or yrs > cap):
                raise InvalidAIDATAFile(
                    f"Chunk {i} exceeds max_chunk_bytes ({max(xrs, yrs)} > {cap})"
                )

            previous_end = yo + ys
            expected_start = end

        if expected_start != samples:
            raise InvalidAIDATAFile("Index sample count does not match metadata")
        if samples == 0 and self.chunk_count != 0:
            raise InvalidAIDATAFile("Empty dataset must not contain chunks")
        if samples > 0 and self.chunk_count == 0:
            raise InvalidAIDATAFile("Non-empty dataset has no chunks")
        if previous_end != self._index_offset:
            raise InvalidAIDATAFile("Unexpected bytes between the last chunk and the index")

    # ------------------------------------------------------------------ basic API
    def __len__(self) -> int:
        return self._samples

    def info(self) -> dict:
        # Deep copy: callers must not be able to mutate the reader's own metadata.
        return copy.deepcopy(self.metadata)

    @staticmethod
    def _decompress_bounded(data: bytes, expected_size: int) -> bytes:
        obj = zlib.decompressobj()
        out = obj.decompress(data, expected_size + 1)
        if len(out) > expected_size or obj.unconsumed_tail:
            raise InvalidAIDATAFile("Decompressed payload exceeds expected size")
        out += obj.flush()
        if len(out) != expected_size:
            raise InvalidAIDATAFile("Unexpected decompressed payload size")
        if not obj.eof:
            raise InvalidAIDATAFile("Incomplete compressed payload")
        if obj.unused_data:
            raise InvalidAIDATAFile("Trailing data after compressed payload")
        return out

    # ------------------------------------------------------------------ I/O
    def _read_at(self, offset: int, size: int) -> bytes:
        f = self._file
        if f is None:
            raise ValueError("Reader is closed")
        try:
            if _HAS_PREAD:
                fd = f.fileno()
                parts = []
                remaining, pos = size, offset
                while remaining > 0:
                    part = os.pread(fd, remaining, pos)
                    if not part:
                        break
                    parts.append(part)
                    remaining -= len(part)
                    pos += len(part)
                return parts[0] if len(parts) == 1 else b"".join(parts)
            with self._io_lock:
                f.seek(offset)
                return f.read(size)
        except ValueError as exc:  # file closed by another thread mid-read
            if self._file is None or f.closed:
                raise ValueError("Reader is closed") from exc
            raise

    def _load_chunk(self, chunk_id: int):
        c = self.index[chunk_id]
        x_data = self._read_at(c["x_offset"], c["x_size"])
        y_data = self._read_at(c["y_offset"], c["y_size"])
        if len(x_data) != c["x_size"] or len(y_data) != c["y_size"]:
            raise InvalidAIDATAFile(f"Truncated data in chunk {chunk_id}")

        try:
            if self._decompressor:
                x_data = self._decompress_bounded(x_data, c["x_raw_size"])
                y_data = self._decompress_bounded(y_data, c["y_raw_size"])
        except Exception as exc:
            raise InvalidAIDATAFile(f"Failed to decompress chunk {chunk_id}: {exc}") from exc

        if len(x_data) != c["x_raw_size"] or len(y_data) != c["y_raw_size"]:
            raise InvalidAIDATAFile(f"Unexpected decompressed size in chunk {chunk_id}")
        if zlib.crc32(x_data) & 0xFFFFFFFF != c["x_crc32"]:
            raise InvalidAIDATAFile(f"X checksum mismatch in chunk {chunk_id}")
        if zlib.crc32(y_data) & 0xFFFFFFFF != c["y_crc32"]:
            raise InvalidAIDATAFile(f"Y checksum mismatch in chunk {chunk_id}")

        try:
            n = c["end"] - c["start"]
            X = np.frombuffer(x_data, dtype=self._x_dtype).reshape((n, *self._x_tail))
            y = np.frombuffer(y_data, dtype=self._y_dtype).reshape((n, *self._y_tail))
        except Exception as exc:
            raise InvalidAIDATAFile(f"Invalid array payload in chunk {chunk_id}") from exc
        return X, y

    def _read_chunk(self, chunk_id: int):
        if self._file is None:
            raise ValueError("Reader is closed")
        with self._lock:
            cached = self._cache.get(chunk_id)
            if cached is not None:
                self.cache_hits += 1
                self._cache.move_to_end(chunk_id)
                return cached
            self.cache_misses += 1

        # Decompress/verify outside the lock so threads can overlap CPU-heavy work.
        result = self._load_chunk(chunk_id)

        with self._lock:
            if self._file is None:  # closed while loading: do not repopulate the cache
                return result
            existing = self._cache.get(chunk_id)
            if existing is not None:  # another thread loaded it first
                self._cache.move_to_end(chunk_id)
                return existing
            self._cache[chunk_id] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def __getitem__(self, index):
        if not is_integer(index):
            raise TypeError("AIDATA index must be an integer (got {!r})".format(type(index).__name__))
        index = int(index)
        n = self._samples
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError("AIDATA index out of range: index={}, samples={}".format(index, n))
        chunk_id = min(index // self._chunk_size, self.chunk_count - 1)
        X, y = self._read_chunk(chunk_id)
        local = index - self.index[chunk_id]["start"]
        return X[local], y[local]

    def get_batch(self, start, batch_size):
        if not is_integer(start) or not is_integer(batch_size):
            raise TypeError("start and batch_size must be integers")
        start, batch_size = int(start), int(batch_size)
        n = self._samples
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0 (got {!r})".format(batch_size))
        if start < 0:
            start += n
        if start < 0 or start >= n:
            raise IndexError("batch start is out of range: start={}, samples={}".format(start, n))

        end = min(start + batch_size, n)
        first = start // self._chunk_size
        last = (end - 1) // self._chunk_size
        parts_x, parts_y = [], []
        for cid in range(first, last + 1):
            Xc, yc = self._read_chunk(cid)
            c = self.index[cid]
            a = max(start, c["start"]) - c["start"]
            b = min(end, c["end"]) - c["start"]
            parts_x.append(Xc[a:b])
            parts_y.append(yc[a:b])

        if len(parts_x) == 1:
            return parts_x[0], parts_y[0]
        return np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0)

    def get_chunk(self, chunk_id):
        if not is_integer(chunk_id):
            raise TypeError("chunk_id must be an integer")
        chunk_id = int(chunk_id)
        if chunk_id < 0:
            chunk_id += self.chunk_count
        if chunk_id < 0 or chunk_id >= self.chunk_count:
            raise IndexError("Chunk index out of range")
        return self._read_chunk(chunk_id)

    # ------------------------------------------------------------------ cache / lifecycle
    def cache_info(self) -> dict:
        with self._lock:
            return {
                "cache_size": self.cache_size,
                "cached_chunks": len(self._cache),
                "cached_bytes": sum(X.nbytes + y.nbytes for X, y in self._cache.values()),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_keys": list(self._cache.keys()),
            }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self.cache_hits = 0
            self.cache_misses = 0

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:  # __init__ failed before the lock existed
            return
        with lock:
            self._cache.clear()
            self.cache_hits = 0
            self.cache_misses = 0
            f, self._file = self._file, None
        if f is not None:
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
