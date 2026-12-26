"""Property-based round-trip tests (Hypothesis). Skipped when Hypothesis is not installed."""
import tempfile
import os

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings, strategies as st  # noqa: E402

from aidata import AIDATAReader, AIDATAWriter  # noqa: E402

DTYPES = ["float32", "float64", "int64", "int16", "uint8", "bool"]


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(1, 80),
    features=st.integers(1, 4),
    chunk_size=st.integers(1, 90),
    compression=st.booleans(),
    dtype=st.sampled_from(DTYPES),
    seed=st.integers(0, 2 ** 16),
    data=st.data(),
)
def test_any_chunking_round_trips(n, features, chunk_size, compression, dtype, seed, data):
    rng = np.random.default_rng(seed)
    X = (rng.integers(0, 100, size=(n, features))).astype(dtype)
    y = rng.integers(0, 10, size=n)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "p.aidata")
        AIDATAWriter(path).write(X, y, chunk_size=chunk_size, compression=compression, verbose=False)
        with AIDATAReader(path, cache_size=data.draw(st.integers(1, 4))) as r:
            start = data.draw(st.integers(0, n - 1))
            size = data.draw(st.integers(1, n + 5))
            bx, by = r.get_batch(start, size)
            assert np.array_equal(bx, X[start:start + size])
            assert np.array_equal(by, y[start:start + size])
            i = data.draw(st.integers(-n, n - 1))
            assert np.array_equal(r[i][0], X[i]) and r[i][1] == y[i]


@settings(max_examples=80, deadline=None)
@given(junk=st.binary(min_size=0, max_size=300))
def test_arbitrary_bytes_never_escape_as_non_aidata_errors(junk):
    from aidata.exceptions import AIDATAError
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "j.aidata")
        with open(path, "wb") as f:
            f.write(junk)
        try:
            AIDATAReader(path).close()
        except AIDATAError:
            pass
