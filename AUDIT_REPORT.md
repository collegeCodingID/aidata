# AIDATA 0.5.6 → 0.5.7 audit report

Scope: every file under `src/`, `tests/`, `examples/`, `docs/`, packaging. Method: read all source,
record a test baseline *before* editing, probe each suspected issue against the **unmodified**
code (including hash-valid malformed files, which byte-flip fuzzing cannot produce because the
metadata SHA-256 rejects every flip), fix only what was demonstrated, then confirm the new
regression tests **fail on 0.5.6 and pass on 0.5.7**.

## A. Executive summary

The storage layer was in good shape for *accidental* corruption (atomic writes, CRC, bounded
decompression, 1,800 chunk-boundary checks and a 26-case dtype/layout matrix all clean). The
weaknesses were in validating *structurally malformed but hash-consistent* files, which matters
because the docs say the SHA-256 is not authentication. One finding is High (silent data loss on
a non-canonical file), the rest Medium/Low. No Critical issues were found. Three of your ten
suspected issues were **not** bugs (see section B, "Investigated, not defects").

**Important limit of this audit:** the sandbox had no network, so pytest, PyTorch, Hypothesis, Ruff
and mypy could not be installed. See section G; the PyTorch items are *not* runtime-verified.

## B. Bug list

| ID | Sev | Where | Problem (verified on 0.5.6) | Status |
|----|-----|-------|------------------------------|--------|
| B-01 | High | `reader.py` `_validate_index`, `get_batch`, `__getitem__` | Validator checked each chunk's *start* but never its *end*. A hash-valid file claiming `chunk_size=10` over 5-sample chunks opened normally; `get_batch(0,10)` then **silently returned 5 rows** and `r[7]` raised a raw numpy `IndexError`. Not reachable via `AIDATAWriter`; reachable via any third-party/tampered file. | Fixed |
| B-02 | Med | `reader.py` `_validate_index` | Bytes between the last chunk and the index (or between metadata and index in an empty file) were accepted (hidden/unaccounted data). | Fixed |
| B-03 | Med | `reader.py` `_validate_metadata/_validate_index` | Hash-valid malformed metadata/index raised raw `ValueError` (`version="abc"`, NaN literal), `TypeError` (`x_ndim=None`, float `x_size`), `OverflowError` (`x_shape=[40,2**70]`); booleans/floats/strings accepted as integers (`version=True`, `x_shape=[40,"3"]`, `x_crc32="123"`). | Fixed |
| B-04 | Med | `reader.py` | Declared `raw_size` was trusted: a 572 KiB genuine file caused a 257 MiB allocation on first read, and a forged file could declare far more (bounded only by deflate's ~1032:1). No way to cap. | Fixed (ratio bound at open + optional `max_chunk_bytes`) |
| B-05 | Low | `reader.py` | Per-sample size used `np.prod(..., int64)`: `x_shape=[1,2**32,2**32]` wrapped to 0 bytes and passed open-time validation. | Fixed (Python ints) |
| B-06 | Med | `reader.py` `_read_chunk` | `seek`+`read` on a shared handle and an unlocked `OrderedDict`. Deterministic interleaving: **166 spurious "corruption" errors in 320 reads**. *Not* reproduced under natural scheduling (0 errors in 3,200 reads) — latent, not field-observed. | Fixed (`os.pread`/lock) |
| B-07 | Low | `writer.py` | `except Exception` missed `KeyboardInterrupt`: `.tmp` file leaked. | Fixed |
| B-08 | Low | reader, writer, dataset, loader | `bool` accepted as integer everywhere (`reader[True]`, `cache_size=True`, `chunk_size=True`); `np.integer` rejected by `AIDATAReader`/`AIDATALoader` `cache_size` but accepted elsewhere; `AIDATADataset` coerced `2.7→2`, `"5"→5`. | Fixed (`_validation.is_integer`) |
| B-09 | Low | `reader.py` `info()` | Shallow copy: mutating `info()["x_shape"]` made later reads fail with a false "corrupt" error. | Fixed |
| B-10 | Low | `dataset.py` | `len(dataset)` opened a reader (contradicting its own comment) and required PyTorch even with `return_tensors=False`. | Fixed |
| B-11 | Low | `writer.py` | Overwriting a `0664` dataset silently produced `0600`. | Fixed (new files stay `0600`) |
| B-12 | Low | `writer.py` | Ragged input leaked a raw numpy `ValueError`. | Fixed |
| B-13 | Low | tests | `test_basic/test_multidim/test_v053` imported torch at module level (collection errors without torch, hiding storage-only tests); unclosed file handles in two tests; hard-coded version. | Fixed, no test removed |

**Investigated, not defects:** concurrent writers corrupting a destination (48 concurrent writers →
always one valid file, no temp leftovers); CRC32 applied to the wrong data (CRC covers raw
uncompressed bytes on both sides; SHA-256 covers canonical metadata minus its own field —
correct); closing/reopening (close is idempotent, post-close reads raise `ValueError`, metadata
stays available; "reopen" = new reader). Cache memory is bounded by *count*, not bytes — now
documented and `cache_info()["cached_bytes"]` added.
Suspected #5 (persistent DataLoader workers): code review only — see G.

## C. Security
- No pickle/eval/exec/subprocess/yaml anywhere in `src/` (grep). Paths are caller-supplied; no
  embedded paths are ever used, so no traversal surface. Temp files use `mkstemp` in the destination directory.
- Decompression-bomb / metadata-driven allocation: B-04/B-05 fixed. **Residual:** a genuine small file can still legitimately expand ~1000× per chunk; use `max_chunk_bytes` for untrusted input.
- CRC32 and the metadata SHA-256 remain integrity checks, not authentication (unchanged, documented).
- No security guarantee is claimed; the byte-flip and truncation sweeps raise only `AIDATAError`, but this is not a formal fuzzing campaign.

## D. Performance (same machine, medians; machine is noisy ±20% run to run)
No improvement is claimed. Sequential batch reads: unchanged (zlib 145.6→147 ms, raw 12.3→12.0 ms in the alternating run).
Cached single-sample reads: **≈5–10% slower** (~0.1 µs/read) — the cost of the lock. Random single-sample reads over a *compressed* file remain ~2.4 ms each (a whole 512 KB chunk is decompressed per cache miss at `cache_size=8`): a design property, not changed; use larger `cache_size`, smaller `chunk_size`, or chunk-aware sampling. Peak RAM for a full sequential scan: 5.8 MB (zlib) / 4.8 MB, unchanged.

## E. Tests
| | 0.5.6 baseline | 0.5.7 |
|---|---|---|
| passed | 16 | **176** |
| failed | 0 | 0 |
| skipped | 2 | 9 (torch-only) |
| collection errors | 3 | 0 |
| warnings | 3 ResourceWarning | 0 |

New file `test_v057_audit.py` = 147 cases; run against 0.5.6 source, **57 fail** (for the bug reasons), 96 pass (characterization tests: round-trips, atomic writes, etc.). `test_property.py` (Hypothesis) and `test_torch_integration.py` were written but **never executed** (skipped here).
Runner: pytest was unavailable, so a small stand-in runner was used (supports only what the tests use). Re-run with real pytest before release.

## F. Changed files
Modified: `src/aidata/reader.py` (validation, I/O, locking), `writer.py`, `dataset.py`, `loader.py`, `format.py` (+`canonical_json_bytes`), `__init__.py`, `pyproject.toml` (version, `hypothesis` dev extra), `tests/test_api_compatibility.py`, `test_basic.py`, `test_multidim.py`, `test_v053.py`, `test_fuzzing.py`, `README.md`, `CHANGELOG.md`, `CITATION.cff`, bug-report template, `docs/{format,api,reliability}.md`.
New: `src/aidata/_validation.py`, `tests/_craft.py`, `tests/test_v057_audit.py`, `tests/test_property.py`, `tests/test_torch_integration.py`, `AUDIT_REPORT.md`.

## G. Not verified / not done
- **PyTorch never ran.** DataLoader, persistent workers, `pin_memory`, spawn/fork worker handles, device transfer, shuffle reproducibility: reviewed by reading only. The 7 existing torch tests and the new `test_torch_integration.py` need a real run.
- Ruff and mypy never ran (substitute: `compileall -W error`, an AST check for unused imports/bare except/mutable defaults — clean). Type hints were added only lightly.
- Examples: only `benchmark.py` could run (others import torch).
- Python 3.10/3.11/3.13/3.14 and Windows/macOS untested (3.12 / Linux only). The non-`pread` path was tested by forcing the flag.
- Hypothesis tests unexecuted.
- Design limits left alone: JSON index scales poorly to huge chunk counts; random access on compressed files is chunk-granular; `verbose=True` default prints from the writer.

## H. Release recommendation
**Conditional go for 0.5.7.** No known Critical or High bug remains in code I could run. Gate the release on one CI run with real pytest + PyTorch + Ruff/mypy on 3.10–3.14 (the repo's workflow already does this). Note the behaviour tightening in the changelog: previously-accepted *malformed* files (non-canonical layout, stray bytes, non-integer fields) are now rejected; files written by `AIDATAWriter` are unaffected.
