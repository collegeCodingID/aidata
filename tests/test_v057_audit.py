"""Regression tests for the 0.5.7 audit.

Each test names the audit finding (B-xx, see CHANGELOG / AUDIT_REPORT.md) it guards.
Tests are storage-layer only (NumPy), so they run without PyTorch.
"""
import glob
import os
import random
import stat
import threading
import zlib

import numpy as np
import pytest

import aidata.dataset as dataset_mod
import aidata.reader as reader_mod
import aidata.writer as writer_mod
from aidata import AIDATABatchDataset, AIDATADataset, AIDATAReader, AIDATAWriter
from aidata.exceptions import AIDATAError, InvalidAIDATAFile

from _craft import build, make_file, parse


# --------------------------------------------------------------------------- B-01
def test_b01_chunk_size_larger_than_real_layout_is_rejected(tmp_path):
    """Metadata claiming chunk_size=10 over 5-sample chunks used to open fine and then
    silently return short batches / raw IndexError."""
    p = str(tmp_path / "a.aidata")
    make_file(p, n=50, chunk_size=5)
    parsed = parse(p)
    meta = dict(parsed["meta"], chunk_size=10)
    out = build(str(tmp_path / "b.aidata"), parsed, meta=meta)
    with pytest.raises(InvalidAIDATAFile, match="chunk_size"):
        AIDATAReader(out)


@pytest.mark.parametrize("claimed_chunk_size", [6, 7, 10, 29, 30, 1000])
def test_b01_any_chunk_size_that_disagrees_with_real_layout_is_rejected(tmp_path, claimed_chunk_size):
    """Real layout: six 5-sample chunks. Every claimed size >= 6 is <= the old check's only
    bound (end - start <= chunk_size), so 0.5.6 accepted all of them."""
    p = str(tmp_path / "a.aidata")
    make_file(p, n=30, chunk_size=5)
    parsed = parse(p)
    meta = dict(parsed["meta"], chunk_size=claimed_chunk_size)
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(build(str(tmp_path / "b.aidata"), parsed, meta=meta))


def test_b01_chunk_size_smaller_than_real_layout_is_rejected(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=30, chunk_size=5)
    parsed = parse(p)
    meta = dict(parsed["meta"], chunk_size=4)
    with pytest.raises(InvalidAIDATAFile, match="chunk_size"):
        AIDATAReader(build(str(tmp_path / "b.aidata"), parsed, meta=meta))


def test_get_batch_and_getitem_match_numpy_for_many_layouts(tmp_path):
    """Seeded sweep over sample counts, chunk sizes, batch starts/sizes and cache sizes."""
    rng = random.Random(1234)
    p = str(tmp_path / "s.aidata")
    for _ in range(40):
        n = rng.randint(1, 60)
        cs = rng.randint(1, 70)
        comp = rng.random() < 0.5
        X, y = make_file(p, n=n, features=2, chunk_size=cs, compression=comp, dtype=np.float64)
        with AIDATAReader(p, cache_size=rng.choice([1, 2, 8])) as r:
            for _ in range(25):
                st = rng.randrange(n)
                bs = rng.randint(1, 80)
                bx, by = r.get_batch(st, bs)
                assert np.array_equal(bx, X[st:st + bs]) and np.array_equal(by, y[st:st + bs])
                i = rng.randrange(-n, n)
                ix, iy = r[i]
                assert np.array_equal(ix, X[i]) and iy == y[i]


# --------------------------------------------------------------------------- B-02
def test_b02_bytes_between_last_chunk_and_index_are_rejected(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with pytest.raises(InvalidAIDATAFile, match="Unexpected bytes"):
        AIDATAReader(build(str(tmp_path / "g.aidata"), parse(p), gap=b"JUNKJUNK"))


def test_b02_empty_dataset_with_gap_is_rejected(tmp_path):
    p = str(tmp_path / "e.aidata")
    AIDATAWriter(p).write(np.zeros((0, 3), np.float32), np.zeros((0,), np.int64), verbose=False)
    with AIDATAReader(p) as r:  # the genuine empty file is still fine
        assert len(r) == 0 and r.chunk_count == 0
    with pytest.raises(InvalidAIDATAFile, match="Unexpected bytes"):
        AIDATAReader(build(str(tmp_path / "g.aidata"), parse(p), gap=b"J" * 64))


# --------------------------------------------------------------------------- B-03
@pytest.mark.parametrize("key,value", [
    ("version", "abc"), ("version", True), ("version", 1.0), ("version", None), ("version", [1]),
    ("x_ndim", None), ("x_ndim", "2"), ("y_ndim", 1.0), ("x_ndim", True),
    ("x_shape", [40, "3"]), ("x_shape", [40, 3.0]), ("x_shape", [40, 2 ** 70]),
    ("x_shape", "40,3"), ("x_shape", 5), ("x_shape", [40, True]), ("y_shape", {"a": 1}),
    ("samples", 40.0), ("samples", "40"), ("samples", None),
    ("chunk_size", "10"), ("chunk_size", 10.5), ("chunk_size", 0), ("chunk_size", -1),
    ("x_dtype", 5), ("x_dtype", ["<f4"]), ("x_dtype", "not-a-dtype"), ("x_dtype", ">f4"),
    ("y_dtype", "|V8"), ("x_dtype", "O"),
    ("compression_level", "3"), ("compression_level", 3.0), ("compression_level", 0),
    ("compression", ["zlib"]), ("checksum", "sha256"), ("format", "OTHER"),
    ("metadata_sha256", 123), ("metadata_sha256", None),
])
def test_b03_malformed_metadata_raises_invalid_file_error(tmp_path, key, value):
    """Hash-consistent but malformed metadata must raise InvalidAIDATAFile and nothing else."""
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    meta = dict(parsed["meta"])
    meta[key] = value
    out = build(str(tmp_path / "m.aidata"), parsed, meta=meta, rehash=(key != "metadata_sha256"))
    if key == "metadata_sha256":  # build() drops/recomputes; write the bad hash explicitly
        import json
        raw = json.dumps({**parsed["meta"], key: value}, sort_keys=True, separators=(",", ":")).encode()
        out = build(str(tmp_path / "m2.aidata"), parsed, raw_meta=raw)
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(out)


def test_b03_too_many_dimensions_rejected(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    meta = dict(parsed["meta"], x_shape=[40] + [1] * 70, x_ndim=71)
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(build(str(tmp_path / "m.aidata"), parsed, meta=meta))


@pytest.mark.parametrize("where", ["metadata", "index"])
def test_b03_non_finite_json_constants_rejected(tmp_path, where):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    if where == "metadata":
        import json
        raw = json.dumps({**parsed["meta"], "junk": float("nan")}, sort_keys=True,
                         separators=(",", ":")).encode()
        out = build(str(tmp_path / "n.aidata"), parsed, raw_meta=raw)
    else:
        import json
        idx = json.dumps({"chunks": parsed["idx"], "junk": float("inf")}).encode()
        out = build(str(tmp_path / "n.aidata"), parsed, raw_index=idx)
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(out)


@pytest.mark.parametrize("field,value", [
    ("x_size", 5.0), ("x_size", "5"), ("x_size", None), ("start", True), ("end", 10.0),
    ("x_offset", 16.0), ("y_offset", "x"), ("x_crc32", "123"), ("y_crc32", -1),
    ("y_crc32", 2 ** 32), ("x_raw_size", -4), ("y_raw_size", 1.5),
])
def test_b03_malformed_index_fields_raise_invalid_file_error(tmp_path, field, value):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    idx = [dict(c) for c in parsed["idx"]]
    idx[0][field] = value
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(build(str(tmp_path / "i.aidata"), parsed, idx=idx))


def test_b03_index_container_wrong_type(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    for raw in (b"[]", b'{"chunks": 5}', b'{"chunks": {"a": 1}}', b"null", b"\xff\xfe"):
        with pytest.raises(InvalidAIDATAFile):
            AIDATAReader(build(str(tmp_path / "i.aidata"), parsed, raw_index=raw))


# --------------------------------------------------------------------------- B-04 / B-05
def test_b04_forged_raw_size_is_rejected_before_any_allocation(tmp_path):
    """A tiny payload that *declares* a multi-GiB raw size must be refused at open."""
    p = str(tmp_path / "a.aidata")
    make_file(p, n=1, features=3, chunk_size=1)
    parsed = parse(p)
    huge = 2 ** 40  # float32 elements per sample -> 4 TiB declared
    meta = dict(parsed["meta"], x_shape=[1, huge], features=huge)
    idx = [dict(c) for c in parsed["idx"]]
    idx[0]["x_raw_size"] = huge * 4
    with pytest.raises(InvalidAIDATAFile, match="compression ratio"):
        AIDATAReader(build(str(tmp_path / "f.aidata"), parsed, meta=meta, idx=idx))


def test_b04_worst_case_real_zlib_ratio_is_below_the_validation_bound():
    """The ratio bound must never reject genuine data: zeros are zlib's best case."""
    data = bytes(32 * 2 ** 20)
    ratio = len(data) / len(zlib.compress(data, 9))
    assert ratio < reader_mod._MAX_ZLIB_RATIO


def test_b04_highly_compressible_genuine_file_still_opens_and_reads(tmp_path):
    p = str(tmp_path / "z.aidata")
    X = np.zeros((4, 1 << 20), dtype=np.float32)  # 4 MiB/sample, compresses ~1000:1
    AIDATAWriter(p).write(X, np.arange(4), chunk_size=2, compression_level=9, verbose=False)
    with AIDATAReader(p) as r:
        a, b = r.get_batch(0, 4)
        assert a.shape == (4, 1 << 20) and not a.any() and b.tolist() == [0, 1, 2, 3]


def test_b04_max_chunk_bytes_is_enforced_and_validated(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=16, features=1000, chunk_size=8, dtype=np.float64)  # 64,000-byte X chunks
    with pytest.raises(InvalidAIDATAFile, match="max_chunk_bytes"):
        AIDATAReader(p, max_chunk_bytes=1000)
    with AIDATAReader(p, max_chunk_bytes=64_000) as r:
        assert len(r) == 16
    for bad in (0, -1, True, 1.5, "10"):
        with pytest.raises(ValueError):
            AIDATAReader(p, max_chunk_bytes=bad)


def test_b05_int64_overflowing_shape_product_is_rejected_at_open(tmp_path):
    """x_shape [1, 2**32, 2**32] wrapped to 0 bytes in int64 arithmetic and passed validation."""
    p = str(tmp_path / "a.aidata")
    make_file(p, n=1, features=3, chunk_size=1)
    parsed = parse(p)
    ds = 16 + parsed["meta_size"]
    xz, yraw = zlib.compress(b""), np.zeros(1, np.int64).tobytes()
    yz = zlib.compress(yraw)
    meta = dict(parsed["meta"], x_shape=[1, 2 ** 32, 2 ** 32], x_ndim=3, features=[2 ** 32, 2 ** 32])
    idx = [dict(start=0, end=1, x_offset=ds, y_offset=ds + len(xz), x_size=len(xz), y_size=len(yz),
                x_raw_size=0, y_raw_size=8, x_crc32=0, y_crc32=zlib.crc32(yraw))]
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(build(str(tmp_path / "o.aidata"), parsed, meta=meta, idx=idx,
                           payload=xz + yz, chunk_count=1))


def test_uncompressed_stored_size_must_equal_raw_size(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, compression=False)
    parsed = parse(p)
    idx = [dict(c) for c in parsed["idx"]]
    idx[0]["x_raw_size"] += 4  # inconsistent with x_size
    with pytest.raises(InvalidAIDATAFile):
        AIDATAReader(build(str(tmp_path / "u.aidata"), parsed, idx=idx))


# --------------------------------------------------------------------------- B-06
class _YieldingFile:
    """Wraps a file object and yields the GIL between seek() and read()."""

    def __init__(self, f):
        self._f = f

    def seek(self, *a):
        r = self._f.seek(*a)
        threading.Event().wait(0.0003)
        return r

    def __getattr__(self, name):
        return getattr(self._f, name)


def _hammer(reader, n, threads=8, reads=40):
    errors, ok = [], [0]

    def work(seed):
        rng = random.Random(seed)
        for _ in range(reads):
            i = rng.randrange(n)
            try:
                a, b = reader[i]
                if b != i or a[0] != 3 * i:
                    errors.append(f"wrong data for {i}")
                else:
                    ok[0] += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")

    ts = [threading.Thread(target=work, args=(s,)) for s in range(threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return ok[0], errors


@pytest.mark.parametrize("use_pread", [True, False])
def test_b06_shared_reader_is_thread_safe(tmp_path, use_pread):
    if use_pread and not hasattr(os, "pread"):
        pytest.skip("os.pread unavailable on this platform")
    p = str(tmp_path / "a.aidata")
    make_file(p)
    saved = getattr(reader_mod, "_HAS_PREAD", None)
    if saved is not None:
        reader_mod._HAS_PREAD = use_pread
    try:
        with AIDATAReader(p, cache_size=1) as r:
            r._file = _YieldingFile(r._file)
            ok, errors = _hammer(r, 40)
    finally:
        if saved is not None:
            reader_mod._HAS_PREAD = saved
    assert errors == [] and ok == 8 * 40


def test_b06_cache_stays_bounded_under_concurrency(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=400, chunk_size=10)
    with AIDATAReader(p, cache_size=3) as r:
        def work(seed):
            rng = random.Random(seed)
            for _ in range(200):
                r[rng.randrange(400)]
        ts = [threading.Thread(target=work, args=(s,)) for s in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        info = r.cache_info()
        assert info["cached_chunks"] <= 3 and len(info["cache_keys"]) <= 3


@pytest.mark.skipif(not hasattr(os, "fork") or not hasattr(os, "pread"), reason="needs fork + pread")
def test_b06_reader_inherited_across_fork_reads_correctly(tmp_path):
    """Forked children share the parent's file offset; pread makes that harmless.

    Guard test: the race window is tiny, so this was *not* observed to fail on 0.5.6.
    """
    p = str(tmp_path / "a.aidata")
    make_file(p, n=200, chunk_size=7)
    r = AIDATAReader(p, cache_size=1)
    r[0]
    pids = []
    for k in range(4):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                rng = random.Random(k)
                for _ in range(150):
                    i = rng.randrange(200)
                    a, b = r[i]
                    if b != i or a[0] != 3 * i:
                        code = 1
            except BaseException:  # noqa: BLE001
                code = 2
            os._exit(code)
        pids.append(pid)
    rng = random.Random(99)
    for _ in range(150):
        i = rng.randrange(200)
        a, b = r[i]
        assert b == i and a[0] == 3 * i
    for pid in pids:
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    r.close()


# --------------------------------------------------------------------------- B-07 / B-11 / writer robustness
def _tmp_files(tmp_path):
    return glob.glob(str(tmp_path / ".*.tmp"))


def test_b07_keyboard_interrupt_does_not_leak_temp_file(tmp_path):
    X, y = np.arange(12, dtype=np.float32).reshape(4, 3), np.arange(4)
    saved = writer_mod.os.fsync

    def boom(fd):
        raise KeyboardInterrupt()

    writer_mod.os.fsync = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            AIDATAWriter(str(tmp_path / "k.aidata")).write(X, y, verbose=False)
    finally:
        writer_mod.os.fsync = saved
    assert _tmp_files(tmp_path) == []
    assert not (tmp_path / "k.aidata").exists()


def test_failed_overwrite_leaves_original_intact(tmp_path):
    p = str(tmp_path / "a.aidata")
    X, y = make_file(p)
    with open(p, "rb") as f:
        before = f.read()
    calls, real = [0], zlib.compress

    def flaky(data, level=-1):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("simulated disk failure")
        return real(data, level=level)

    writer_mod.zlib.compress = flaky
    try:
        with pytest.raises(RuntimeError):
            AIDATAWriter(p).write(X * 2, y, chunk_size=10, verbose=False)
    finally:
        writer_mod.zlib.compress = real
    with open(p, "rb") as f:
        assert f.read() == before
    assert _tmp_files(tmp_path) == []
    with AIDATAReader(p) as r:
        assert np.array_equal(r.get_batch(0, 40)[0], X)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_b11_overwrite_preserves_existing_permissions(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    os.chmod(p, 0o664)
    make_file(p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o664


def _concurrent_writer(args):
    path, k = args
    arr = np.full((300, 8), k, dtype=np.float32)
    AIDATAWriter(path).write(arr, np.full(300, k, np.int64), chunk_size=64, verbose=False)
    return k


def test_concurrent_writers_never_corrupt_the_destination(tmp_path):
    import multiprocessing as mp
    dst = str(tmp_path / "shared.aidata")
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        pool.map(_concurrent_writer, [(dst, k) for k in range(24)])
    with AIDATAReader(dst) as r:
        a, b = r.get_batch(0, 300)
        assert (a == a[0, 0]).all() and (b == b[0]).all()  # exactly one writer's data
    assert _tmp_files(tmp_path) == []


def test_b12_ragged_input_raises_aidata_error(tmp_path):
    with pytest.raises(AIDATAError):
        AIDATAWriter(str(tmp_path / "r.aidata")).write([[1, 2], [3]], [0, 1], verbose=False)


# --------------------------------------------------------------------------- B-08 integer validation
@pytest.mark.parametrize("bad", [True, False, 2.0, "3", None, np.bool_(True)])
def test_b08_writer_rejects_non_integers_and_bools(tmp_path, bad):
    X, y = np.ones((4, 2), np.float32), np.arange(4)
    with pytest.raises(AIDATAError):
        AIDATAWriter(str(tmp_path / "w.aidata")).write(X, y, chunk_size=bad, verbose=False)
    with pytest.raises(AIDATAError):
        AIDATAWriter(str(tmp_path / "w.aidata")).write(X, y, compression_level=bad, verbose=False)


def test_b08_writer_accepts_numpy_integers(tmp_path):
    X, y = np.ones((4, 2), np.float32), np.arange(4)
    AIDATAWriter(str(tmp_path / "w.aidata")).write(
        X, y, chunk_size=np.int64(2), compression_level=np.int8(5), verbose=False)
    with AIDATAReader(str(tmp_path / "w.aidata")) as r:
        assert r.chunk_count == 2 and r.metadata["compression_level"] == 5


@pytest.mark.parametrize("bad", [True, False, 0, -3, 2.0, "3", None])
def test_b08_reader_cache_size_validation(tmp_path, bad):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with pytest.raises(ValueError, match="cache_size"):
        AIDATAReader(p, cache_size=bad)


def test_b08_reader_cache_size_accepts_numpy_integer(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with AIDATAReader(p, cache_size=np.int64(4)) as r:
        assert r.cache_size == 4 and type(r.cache_size) is int


def test_b08_reader_indexing_rejects_bools_but_accepts_numpy_ints(tmp_path):
    p = str(tmp_path / "a.aidata")
    X, y = make_file(p)
    with AIDATAReader(p) as r:
        for bad in (True, False, np.bool_(True), 1.0, "1", None):
            with pytest.raises(TypeError):
                r[bad]
            with pytest.raises(TypeError):
                r.get_batch(bad, 2)
            with pytest.raises(TypeError):
                r.get_batch(0, bad)
            with pytest.raises(TypeError):
                r.get_chunk(bad)
        assert r[np.int32(3)][1] == 3
        assert r.get_batch(np.int64(2), np.uint8(3))[1].tolist() == [2, 3, 4]
        assert r.get_chunk(np.int64(1))[1].tolist() == list(range(10, 20))


@pytest.mark.parametrize("bad", [True, 2.7, "5", None, 0, -1])
def test_b08_dataset_cache_size_is_validated_not_coerced(tmp_path, bad):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with pytest.raises(ValueError, match="cache_size"):
        AIDATADataset(p, cache_size=bad)


@pytest.mark.parametrize("bad", [True, 0, -1, 2.0, "4", None])
def test_b08_batch_dataset_batch_size_validation(tmp_path, bad):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with pytest.raises(ValueError, match="batch_size"):
        AIDATABatchDataset(p, batch_size=bad)


def test_b08_batch_dataset_accepts_numpy_batch_size(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with AIDATABatchDataset(p, batch_size=np.int64(16), return_tensors=False) as bd:
        assert len(bd) == 3 and bd.batch_size == 16
        assert bd[2][1].tolist() == list(range(32, 40))


# --------------------------------------------------------------------------- B-09
def test_b09_info_returns_an_independent_copy(tmp_path):
    p = str(tmp_path / "a.aidata")
    X, _ = make_file(p)
    with AIDATAReader(p) as r:
        m = r.info()
        m["x_shape"][1] = 99
        m["samples"] = 5
        assert r.info()["x_shape"] == [40, 3]
        assert len(r) == 40
        assert np.array_equal(r[0][0], X[0])


def test_b09_mutating_public_metadata_cannot_corrupt_reads(tmp_path):
    p = str(tmp_path / "a.aidata")
    X, _ = make_file(p)
    with AIDATAReader(p) as r:
        r.metadata["x_shape"][1] = 99
        r.metadata["chunk_size"] = 1
        assert np.array_equal(r.get_batch(5, 10)[0], X[5:15])


# --------------------------------------------------------------------------- B-10
def test_b10_dataset_len_does_not_hold_a_file_open_and_is_cached(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    opened, real = [], dataset_mod.AIDATAReader

    class Counting(real):
        def __init__(self, *a, **k):
            opened.append(1)
            super().__init__(*a, **k)

    dataset_mod.AIDATAReader = Counting
    try:
        ds = AIDATADataset(p, return_tensors=False)
        assert opened == []                    # constructing never touches the file
        assert len(ds) == 40 and len(opened) == 1
        assert ds._reader is None              # ...and len() leaves no handle behind
        assert len(ds) == 40 and len(opened) == 1   # cached
        x, y = ds[3]
        assert isinstance(x, np.ndarray) and y == 3
        assert len(opened) == 2                # item access opens the worker-local reader
        assert len(ds) == 40 and len(opened) == 2
        ds.close()
    finally:
        dataset_mod.AIDATAReader = real


def test_b10_numpy_mode_dataset_works_without_torch(tmp_path):
    p = str(tmp_path / "a.aidata")
    X, y = make_file(p)
    with AIDATADataset(p, return_tensors=False) as ds:
        assert len(ds) == 40
        x3, y3 = ds[3]
        assert np.array_equal(x3, X[3]) and y3 == 3 and x3.flags.writeable
        bx, by = ds.get_batch(8, 5)
        assert np.array_equal(bx, X[8:13]) and by.tolist() == list(range(8, 13))


def test_b10_dataset_len_validates_the_file(tmp_path):
    p = str(tmp_path / "bad.aidata")
    with open(p, "wb") as f:
        f.write(b"not an aidata file at all, just some bytes....")
    with pytest.raises(InvalidAIDATAFile):
        len(AIDATADataset(p, return_tensors=False))


# --------------------------------------------------------------------------- cache, lifecycle
def test_lru_order_hits_misses_and_cached_bytes(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=50, features=3, chunk_size=10)
    with AIDATAReader(p, cache_size=2) as r:
        r.get_chunk(0)
        r.get_chunk(1)
        r.get_chunk(0)            # refresh 0 -> eviction victim is 1
        r.get_chunk(2)
        info = r.cache_info()
        assert info["cache_keys"] == [0, 2]
        assert (info["cache_hits"], info["cache_misses"]) == (1, 3)
        # 2 chunks * (10*3*4 bytes X + 10*8 bytes y)
        assert info["cached_bytes"] == 2 * (10 * 3 * 4 + 10 * 8)
        r.clear_cache()
        info = r.cache_info()
        assert info["cached_chunks"] == 0 and info["cached_bytes"] == 0 and info["cache_hits"] == 0


def test_cache_memory_is_bounded_by_cache_size_during_full_scan(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=1000, features=4, chunk_size=50)
    with AIDATAReader(p, cache_size=2) as r:
        for s in range(0, 1000, 37):
            r.get_batch(s, 37)
            assert r.cache_info()["cached_chunks"] <= 2
        assert r.cache_info()["cached_bytes"] <= 2 * (50 * 4 * 4 + 50 * 8)


def test_close_is_idempotent_and_reads_after_close_fail_cleanly(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    r = AIDATAReader(p)
    r[0]
    r.close()
    r.close()
    for call in (lambda: r[0], lambda: r.get_batch(0, 2), lambda: r.get_chunk(0)):
        with pytest.raises(ValueError, match="closed"):
            call()
    assert len(r) == 40 and r.info()["samples"] == 40   # metadata stays available
    with AIDATAReader(p) as again:                       # "reopening" = a new reader
        assert again[39][1] == 39


def test_context_manager_closes_even_when_body_raises(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with pytest.raises(RuntimeError):
        with AIDATAReader(p) as r:
            r[0]
            raise RuntimeError("boom")
    assert r._file is None


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="Linux /proc only")
def test_failed_opens_do_not_leak_file_descriptors(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    parsed = parse(p)
    bad_files = [
        build(str(tmp_path / "bad_index.aidata"), parsed, raw_index=b"null"),     # fails at index parse
        build(str(tmp_path / "bad_hash.aidata"), parsed, meta=dict(parsed["meta"], note="x"),
              rehash=False),                                                     # fails at metadata hash
    ]
    before = len(os.listdir("/proc/self/fd"))
    for bad in bad_files:
        for _ in range(50):
            with pytest.raises(InvalidAIDATAFile):
                AIDATAReader(bad)
    assert len(os.listdir("/proc/self/fd")) == before


def test_nonexistent_and_directory_paths_raise_os_errors(tmp_path):
    with pytest.raises(OSError):
        AIDATAReader(str(tmp_path / "missing.aidata"))
    with pytest.raises(OSError):
        AIDATAReader(str(tmp_path))


# --------------------------------------------------------------------------- data-shape / platform matrix
def _case(name):
    rng = np.random.default_rng(0)
    cases = {
        "fortran": lambda: np.asfortranarray(rng.normal(size=(50, 7)).astype(np.float32)),
        "non_contiguous": lambda: rng.normal(size=(100, 14)).astype(np.float32)[::2, ::2],
        "big_endian": lambda: rng.normal(size=(30, 4)).astype(">f8"),
        "read_only": lambda: (lambda a: (a.setflags(write=False), a)[1])(rng.normal(size=(20, 3))),
        "nan_inf": lambda: np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype=np.float32),
        "uint8_4d": lambda: rng.integers(0, 255, size=(9, 3, 4, 4), dtype=np.uint8),
        "bool": lambda: rng.integers(0, 2, size=(11, 5)).astype(bool),
        "float16": lambda: rng.normal(size=(13, 2)).astype(np.float16),
        "int8": lambda: rng.integers(-128, 127, size=(17, 3), dtype=np.int8),
        "datetime64": lambda: np.arange(6).astype("datetime64[s]").reshape(3, 2),
        "unicode": lambda: np.array([["ab", "cde"], ["f", "g"]]),
        "single_sample": lambda: np.ones((1, 3), np.float32),
        "single_feature": lambda: np.arange(10, dtype=np.float32).reshape(10, 1),
    }
    return cases[name]()


@pytest.mark.parametrize("name", [
    "fortran", "non_contiguous", "big_endian", "read_only", "nan_inf", "uint8_4d", "bool",
    "float16", "int8", "datetime64", "unicode", "single_sample", "single_feature",
])
@pytest.mark.parametrize("compression", [True, False])
def test_round_trip_matrix(tmp_path, name, compression):
    X = _case(name)
    y = np.arange(len(X))
    p = str(tmp_path / "rt.aidata")
    AIDATAWriter(p).write(X, y, chunk_size=7, compression=compression, verbose=False)
    with AIDATAReader(p) as r:
        gx, gy = r.get_batch(0, len(X))
        assert gx.dtype == X.dtype.newbyteorder("=")
        assert np.array_equal(gx, X, equal_nan=X.dtype.kind in "fc")
        assert np.array_equal(gy, y)
        assert r.metadata["x_dtype"] == X.dtype.newbyteorder("=").str   # always native-endian


def test_empty_dataset_round_trip_and_access_errors(tmp_path):
    p = str(tmp_path / "e.aidata")
    AIDATAWriter(p).write(np.zeros((0, 3), np.float32), np.zeros((0,), np.int64), verbose=False)
    with AIDATAReader(p) as r:
        assert len(r) == 0 and r.chunk_count == 0
        for call in (lambda: r[0], lambda: r[-1], lambda: r.get_batch(0, 1), lambda: r.get_chunk(0)):
            with pytest.raises(IndexError):
                call()


def test_invalid_writer_inputs(tmp_path):
    w = AIDATAWriter(str(tmp_path / "w.aidata"))
    ok = np.ones((4, 2), np.float32)
    for X, y in [(np.ones(4), np.arange(4)), (ok, np.arange(3)), (ok, np.float32(1)),
                 (np.array([[object(), 1]] * 4), np.arange(4)),
                 (np.zeros((4, 0), np.float32), np.arange(4))]:
        with pytest.raises(AIDATAError):
            w.write(X, y, verbose=False)
    with pytest.raises(AIDATAError):
        w.write(ok, np.arange(4), metadata={"samples": 3}, verbose=False)      # reserved key
    with pytest.raises(AIDATAError):
        w.write(ok, np.arange(4), metadata={"k": float("nan")}, verbose=False)  # not JSON-safe
    with pytest.raises(AIDATAError):
        w.write(ok, np.arange(4), metadata=[1], verbose=False)
    assert _tmp_files(tmp_path) == [] and not (tmp_path / "w.aidata").exists()


def test_user_metadata_round_trips(tmp_path):
    p = str(tmp_path / "m.aidata")
    AIDATAWriter(p).write(np.ones((3, 2), np.float32), np.arange(3),
                          metadata={"name": "ünïcode", "nested": {"a": [1, 2]}}, verbose=False)
    with AIDATAReader(p) as r:
        assert r.metadata["name"] == "ünïcode" and r.metadata["nested"] == {"a": [1, 2]}


def test_large_dataset_round_trip(tmp_path):
    n = 120_000
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = rng.integers(0, 10, size=n)
    p = str(tmp_path / "big.aidata")
    AIDATAWriter(p).write(X, y, chunk_size=4096, verbose=False)
    with AIDATAReader(p, cache_size=2) as r:
        assert len(r) == n and r.chunk_count == 30
        for s in range(0, n, 10_000):
            bx, by = r.get_batch(s, 10_000)
            assert np.array_equal(bx, X[s:s + 10_000]) and np.array_equal(by, y[s:s + 10_000])


# --------------------------------------------------------------------------- strict corruption sweeps
def test_every_single_bit_flip_raises_only_aidata_errors(tmp_path):
    """Stricter than test_fuzzing: no raw ValueError/TypeError/OverflowError may escape."""
    p = str(tmp_path / "orig.aidata")
    make_file(p, n=12, chunk_size=5)
    with open(p, "rb") as f:
        raw = f.read()
    rng = random.Random(7)
    target = str(tmp_path / "m.aidata")
    for pos in range(len(raw)):
        for bit in {rng.randrange(8), 0, 7}:
            mutated = bytearray(raw)
            mutated[pos] ^= 1 << bit
            with open(target, "wb") as f:
                f.write(mutated)
            try:
                with AIDATAReader(target) as r:
                    for cid in range(r.chunk_count):
                        r.get_chunk(cid)
            except AIDATAError:
                pass


def test_every_truncation_length_is_rejected(tmp_path):
    p = str(tmp_path / "orig.aidata")
    make_file(p, n=12, chunk_size=5)
    with open(p, "rb") as f:
        raw = f.read()
    target = str(tmp_path / "t.aidata")
    for cut in range(len(raw)):
        with open(target, "wb") as f:
            f.write(raw[:cut])
        with pytest.raises(AIDATAError):
            AIDATAReader(target)


def test_trailing_garbage_after_footer_is_rejected(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    with open(p, "ab") as f:
        f.write(b"extra")
    with pytest.raises(AIDATAError):
        AIDATAReader(p)


def test_payload_corruption_is_detected_on_read_for_both_codecs(tmp_path):
    for comp in (True, False):
        p = str(tmp_path / f"c{int(comp)}.aidata")
        make_file(p, compression=comp)
        parsed = parse(p)
        pos = 16 + parsed["meta_size"] + parsed["idx"][1]["x_offset"] - (16 + parsed["meta_size"]) + 2
        with open(p, "r+b") as f:
            f.seek(pos)
            byte = f.read(1)
            f.seek(pos)
            f.write(bytes([byte[0] ^ 0xFF]))
        with AIDATAReader(p) as r:
            assert r[0][1] == 0                     # untouched chunk still readable
            with pytest.raises(InvalidAIDATAFile):  # corrupted chunk is refused, never returned
                r.get_chunk(1)
