# AIDATA

> Fast, validated dataset storage and loading for machine learning.

AIDATA is a Python library for storing NumPy `X`/`y` datasets in a compact, chunked binary format with optional zlib compression, indexed random access, integrity checks, caching, and optional PyTorch integration.

**Current release:** `0.5.7`  
**Python:** `>=3.10`  
**License:** MIT

---

## Why AIDATA?

Machine-learning training pipelines repeatedly need the same operations:

- store large numerical datasets efficiently
- read samples or contiguous batches without loading the entire dataset
- detect damaged or incomplete dataset files
- keep training data in a format designed around sample-oriented access
- integrate cleanly with PyTorch workers

AIDATA focuses on that layer. It is **not** a replacement for NumPy, pandas, Parquet, a database, or a model-training framework.

### Current capabilities

| Capability | AIDATA 0.5.7 |
|---|:---:|
| Chunked binary storage | ✓ |
| Optional zlib compression | ✓ |
| Per-chunk CRC32 | ✓ |
| Metadata SHA-256 integrity check | ✓ |
| Atomic writes | ✓ |
| Random sample access | ✓ |
| Contiguous batch reads | ✓ |
| LRU chunk cache | ✓ |
| Multi-dimensional targets | ✓ |
| PyTorch Dataset | ✓ |
| PyTorch batch dataset | ✓ |
| Worker-safe PyTorch loading | ✓ |
| Deterministic corruption tests | ✓ |
| Python 3.10–3.14 CI | ✓ |
| Dataset profiling | Planned |
| Data validation engine | Planned |
| Dataset versioning | Planned |
| Data drift detection | Planned |

---

## Installation (under dev)

### Core

currently use this

```bash
pip install git+https://github.com/collegeCodingID/aidata.git
```

```bash
pip install aidata
```

### PyTorch integration

```bash
pip install "aidata[torch]"
```

### Development

```bash
git clone https://github.com/YOUR_USERNAME/aidata.git
cd aidata
python -m pip install -e ".[dev]"
pytest -q
```

Replace `YOUR_USERNAME` with the actual repository owner before publishing.

---

## 30-second example

```python
import numpy as np
from aidata import AIDATAWriter, AIDATAReader

X = np.random.rand(100_000, 128).astype(np.float32)
y = np.random.randint(0, 10, 100_000, dtype=np.int64)

AIDATAWriter("train.aidata").write(
    X,
    y,
    compression=True,
    compression_level=3,
    chunk_size=4096,
    verbose=False,
)

with AIDATAReader("train.aidata") as reader:
    x0, y0 = reader[0]
    xb, yb = reader.get_batch(0, 256)

print(x0.shape, y0.shape)
print(xb.shape, yb.shape)
```

The first dimension is always the sample dimension.

---

## PyTorch

Install:

```bash
pip install "aidata[torch]"
```

Then:

```python
from torch.utils.data import DataLoader
from aidata import AIDATADataset

dataset = AIDATADataset("train.aidata")

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True,
    num_workers=4,
    persistent_workers=True,
)

for X, y in loader:
    # X and y are torch.Tensor objects.
    ...
```

`AIDATADataset` creates worker-local readers so path-based datasets can be used with multiple PyTorch workers.

For contiguous batch-oriented access:

```python
from torch.utils.data import DataLoader
from aidata import AIDATABatchDataset

batches = AIDATABatchDataset("train.aidata", batch_size=256)
loader = DataLoader(
    batches,
    batch_size=None,
    shuffle=True,
    num_workers=0,
)
```

For sequential high-throughput loading:

```python
from aidata import AIDATALoader

with AIDATALoader("train.aidata", batch_size=256, shuffle=True) as loader:
    for X, y in loader:
        ...
```

`AIDATALoader(shuffle=True)` shuffles **batch order**, not individual samples. This preserves contiguous reads.

See [PyTorch integration](docs/pytorch.md).

---

## Supported data

AIDATA currently stores fixed-width NumPy arrays:

- `X`: at least 2 dimensions; axis 0 is the sample axis.
- `y`: at least 1 dimension; axis 0 is the sample axis.
- Multi-dimensional targets are supported, e.g. `(N,H,W)` and `(N,D,H,W)`.
- Object, structured, and unsupported void dtypes are rejected.
- Non-empty datasets cannot have zero-sized dimensions after the sample axis.
- Native-endian fixed-width dtypes are stored.

Examples include:

```text
(N, features)
(N, channels, height, width)
(N, sequence_length, embedding_dim)
(N, height, width)
(N, depth, height, width)
```

AIDATA does not currently store arbitrary Python objects, strings, ragged arrays, or structured NumPy records.

---

## Reliability and hardening

AIDATA 0.5.7 validates the file structure before serving data. The implementation includes:

- atomic temporary-file writes followed by `os.replace`
- CRC32 validation for X/y chunk payloads
- SHA-256 validation of metadata
- strict header, footer, metadata, index, range, and size validation
- bounded zlib decompression
- rejection of incomplete zlib streams
- rejection of trailing bytes after compressed members
- LRU chunk caching
- worker-local PyTorch file handles
- deterministic mutation and truncation tests

CRC32 is used for corruption detection, **not cryptographic authentication**. AIDATA is not an encrypted or authenticated container.

See [Reliability and security](docs/reliability.md).

---

## File format

AIDATA v1 is intentionally simple:

```text
┌──────────────┐
│ Header       │
├──────────────┤
│ JSON metadata│
├──────────────┤
│ Chunk 0      │
│   X payload  │
│   y payload  │
├──────────────┤
│ Chunk 1      │
│   X payload  │
│   y payload  │
├──────────────┤
│ ...          │
├──────────────┤
│ JSON index   │
├──────────────┤
│ Footer       │
└──────────────┘
```

The footer points to the JSON index. The index stores byte offsets, compressed sizes, raw sizes, sample ranges, and CRC32 values for each chunk.

See [Format specification](docs/format.md).

---

## Performance philosophy

AIDATA is designed around **sample-oriented, chunked I/O**, not around claiming a universal speed advantage over every format.

Performance depends on:

- storage device
- filesystem
- dataset shape and dtype
- chunk size
- compression level
- access pattern
- operating system
- CPU and memory bandwidth
- number of workers

Run the repository benchmarks on your own hardware before making production decisions:

```bash
python examples/benchmark.py
python examples/training_benchmark.py
```

Benchmark methodology is documented in [Benchmarking](docs/benchmarking.md).

---

## API surface

The main public API is intentionally small:

```python
from aidata import (
    AIDATAWriter,
    AIDATAReader,
    AIDATADataset,
    AIDATABatchDataset,
    AIDATALoader,
)
```

AIDATA-specific exceptions are available from `aidata.exceptions`:

```python
from aidata.exceptions import AIDATAError, InvalidAIDATAFile, UnsupportedVersion
```

See [API reference](docs/api.md).

---

## Examples

The repository includes examples for:

```text
examples/
├── basic.py
├── benchmark.py
├── multidim_targets.py
├── profile_training.py
├── pytorch_dataloader.py
├── pytorch_train.py
├── train_demo.py
└── training_benchmark.py
```

Each script is self-contained: it generates whatever `.aidata` file(s)
it needs (e.g. `training.aidata`, `segmentation.aidata`) on first run,
so nothing needs to be created ahead of time.

Run an example from a source checkout with:

```bash
PYTHONPATH=src python examples/basic.py
```

If installed editable, simply run:

```bash
python examples/basic.py
```

---

## Testing

Run the complete suite:

```bash
pytest -q
```

Useful commands:

```bash
pytest tests/test_basic.py -q
pytest tests/test_hardening.py -q
pytest tests/test_fuzzing.py -q
pytest tests/test_api_compatibility.py -q
```

The suite covers round trips, malformed files, checksums, metadata validation, compression, multidimensional targets, PyTorch integration, worker isolation, API compatibility, truncation, and deterministic corruption mutations.

---

## Compatibility policy

AIDATA `0.5.x` uses the AIDATA v1 file format.

The project distinguishes between:

- **Python API compatibility** — public classes and methods should not be broken casually.
- **File-format compatibility** — future readers should document which older AIDATA files they can read.

The v1 format is still evolving. **Do not treat pre-1.0 file-format compatibility as permanently frozen.**

Before the 1.0 release, format changes should be explicitly documented and covered by compatibility fixtures.

---

## Roadmap

The next major areas are:

1. dataset profiling
2. data validation
3. streaming statistics
4. CLI tooling
5. dataset conversion
6. balanced and stratified sampling
7. data-quality scoring
8. visualization integration
9. optional compression backends
10. distributed training support
11. dataset versioning and diff
12. data-drift detection

See [Roadmap](docs/roadmap.md).

---

## Project structure

```text
aidata/
├── src/aidata/
│   ├── writer.py
│   ├── reader.py
│   ├── dataset.py
│   ├── loader.py
│   ├── format.py
│   ├── exceptions.py
│   └── integrations/
├── tests/
├── examples/
├── docs/
├── benchmarks/
├── .github/
├── README.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── SECURITY.md
├── CODE_OF_CONDUCT.md
├── CITATION.cff
└── pyproject.toml
```

---

## Contributing

Contributions are welcome. Before implementing a large feature, open an issue describing:

- the ML/AI use case
- the expected API
- compatibility implications
- performance implications
- required tests

Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## Security

Do not use AIDATA as an authentication, encryption, or secure-serialization mechanism. The format is intended for numerical datasets and corruption detection.

For security reports, see [SECURITY.md](SECURITY.md).

---

## License

AIDATA is released under the MIT License. See [LICENSE](LICENSE).

---

## Citation

If AIDATA becomes part of a research paper, benchmark, or public project, please cite the repository using [CITATION.cff](CITATION.cff).

---

## Status

AIDATA is currently **beta software**. The implementation is hardened and tested, but the project is not yet promising a permanently stable 1.0 file format.

If you are evaluating AIDATA for production, pin the package version and keep your own benchmark and compatibility tests.
