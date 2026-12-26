# Audit notes (this pass)

The core library (`writer.py`, `reader.py`, `dataset.py`, `loader.py`,
`format.py`, `exceptions.py`) was already solid: the full test suite
(30 tests, including checksum/corruption hardening and a real
multiprocessing worker-safety test) passes without changes. All fixes
below were in the `examples/` scripts and packaging, not the library.

## Fixed

1. **`examples/basic.py`** — crashed at the "PYTORCH BATCH DATASET"
   step. It passed an `AIDATAReader` object into `AIDATABatchDataset`,
   which only accepts a path or an `AIDATADataset`; the reader object
   got silently `str()`-coerced into a bogus path and the file open
   failed. Fixed to reuse the already-open `AIDATADataset`
   (`torch_dataset`) instead.

2. **`examples/pytorch_train.py`**, **`examples/profile_training.py`**,
   **`examples/pytorch_dataloader.py`** — all three assumed
   `training.aidata` already existed and never created it, unlike
   every other example. Running any of them fresh (as the README's
   "run an example" instructions imply you can) raised
   `FileNotFoundError`. Each script now generates its own
   `training.aidata` on first run if the file isn't already there,
   matching the self-contained pattern used by `basic.py`,
   `train_demo.py`, `training_benchmark.py`, and
   `multidim_targets.py`.

3. **`examples/train_demo.py`** — never closed its `AIDATAReader` /
   `AIDATABatchDataset` handles. Added explicit `.close()` calls at
   the end, matching the other examples.

4. **`src/aidata/V1files/`** — a leftover dump of the old writer/reader
   implementation as `.txt` files, sitting inside the shipped package
   source tree. Removed; it wasn't imported by anything and had no
   reason to ship.

5. **`examples/*.aidata` (24 MB of generated data files)** —
   `segmentation.aidata`, `multilabel.aidata`, `volumetric.aidata`,
   and `train_seg.aidata` were committed into the source tree. These
   are exactly the output files `multidim_targets.py` generates when
   run — leftover build artifacts, not source or required sample
   data. Removed (they regenerate instantly when the example is run)
   and updated the `README.md` examples tree listing to match.

## Verified, not changed

- `docs/api.md` was checked against the actual public API and matches.
- `pyproject.toml` version (`0.5.6`) matches `__init__.__version__`.
- All 30 tests pass; `basic.py`, `train_demo.py`,
  `training_benchmark.py`, `pytorch_train.py`, `profile_training.py`,
  and `pytorch_dataloader.py` were each run end-to-end after fixes.
  (No network access was available in this environment, so real
  PyTorch/pytest weren't installable; verification used a minimal
  local shim reproducing the relevant `torch`/`pytest` surface. The
  actual `aidata` code paths and their outputs were exercised for
  real — only PyTorch's own tensor/autograd internals were stubbed.)
