# Changelog

All notable changes to AIDATA are documented here.

## [0.5.7] - 2026-12-20

Audit release. See `AUDIT_REPORT.md` for evidence, reproduction steps and the full list.

### Fixed

- **Reader validation (B-01, High):** the reader now requires the canonical fixed-`chunk_size`
  layout. Previously a file whose chunks did not match `chunk_size` opened fine and then made
  `get_batch()` silently return fewer rows than requested and `reader[i]` raise `IndexError`.
- **Reader validation (B-02):** bytes between the last chunk and the index are rejected.
- **Reader validation (B-03):** hash-consistent but malformed metadata/index (wrong JSON types,
  `NaN`, oversized integers) now raises `InvalidAIDATAFile` instead of raw `ValueError`,
  `TypeError` or `OverflowError`; booleans/floats/strings are no longer accepted as integers.
- **Memory (B-04/B-05):** declared chunk sizes are bounded by stored size (deflate ratio) and
  per-sample sizes are computed without int64 overflow. New optional `max_chunk_bytes`.
- **Thread safety (B-06):** reads use `os.pread` (POSIX) or a lock; the LRU cache is locked.
- **Writer (B-07/B-11/B-12):** temp file removed on `KeyboardInterrupt`; overwriting keeps the
  destination's permission bits; ragged input raises `AIDATAError`; directory fsync after rename.
- **Integer validation (B-08):** one shared rule everywhere: Python/NumPy ints accepted, `bool`
  rejected. `AIDATADataset(cache_size=...)` no longer silently coerces `2.7`, `"5"` or `True`.
- **`AIDATAReader.info()` (B-09)** returns a deep copy.
- **`AIDATADataset` (B-10):** `len()` no longer leaves a reader open and is cached;
  `return_tensors=False` no longer requires PyTorch.

### Added

- `AIDATAReader(..., max_chunk_bytes=None)`; `cache_info()["cached_bytes"]`.
- `tests/test_v057_audit.py` (regression tests), `tests/_craft.py` (builds hash-valid malformed files).

### Changed

- Behaviour tightening that can reject previously-opened *malformed* files: non-canonical chunk
  layouts, stray bytes before the index, non-integer numeric fields. Files written by
  `AIDATAWriter` are unaffected.
- Tests: torch-only tests are skipped (not collection errors) when PyTorch is absent.

## [0.5.6] - 2026-08-19

### Added

- Deterministic corruption mutation/fuzz-style tests.
- Random truncation tests.
- Public API compatibility tests.
- GitHub Actions testing for Python 3.10, 3.11, 3.12, 3.13, and 3.14.
- Expanded project documentation and contribution/security files.

### Changed

- Standardized public error messages for common argument validation failures.
- Preserved detailed decompression failure reasons in `InvalidAIDATAFile` messages.
- Cleaned compatibility, error-handling, and hardening documentation.

## [0.5.5]

### Fixed

- Fixed `examples/train_demo.py` to use the canonical batch dataset API.
- Fixed strict zlib validation to reject trailing bytes after a compressed payload.

### Changed

- Consolidated PyTorch dataset implementations around `aidata.dataset`; the legacy integrations import path provides compatibility aliases.
- Expanded corruption/hardening tests for trailing compressed data and truncated files.
- Updated documentation and version metadata.

## [0.5.4]

### Changed

- Replaced the mandatory `zstandard` dependency with Python standard-library `zlib` compression.
- Added bounded zlib decompression and strict compression-level validation.
- Added `compression_level` to reserved metadata keys.
- Fixed PyTorch batch dataset integration and examples.
- Added regression coverage for compression and PyTorch integration.

## [0.5.3]

### Fixed

- Made `AIDATADataset` safe for PyTorch `DataLoader(num_workers > 0)`.
- Added worker-local reader/cache lifecycle for fork and spawn.
- Prevented open file handles from being serialized into workers.
- Made PyTorch optional rather than a core runtime dependency.
- Added strict validation for compression configuration.
- Added validation for zero-sized sample dimensions.
- Added metadata and index size limits required by v1 binary structures.
- Added strict validation that the index ends immediately before the footer.
- Added checksum range validation.
- Added persistent reader cleanup.

### Changed

- Documented that `AIDATALoader(shuffle=True)` shuffles batch order rather than individual samples.
- Improved worker-safe PyTorch integration.

## [0.5.2]

- Hardened file writing with atomic replacement.
- Added CRC32 payload checksums.
- Added metadata SHA-256 integrity checking.
- Added strict metadata/index/file-bound validation.
- Added persistent reader cleanup.
- Added multidimensional target support.

## [0.5.1]

- Initial AIDATA release.
