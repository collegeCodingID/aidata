# Reliability and security

## What AIDATA protects against

The reader is designed to reject common accidental corruption cases:

- truncated files
- invalid magic/version
- invalid metadata
- metadata hash mismatch
- malformed index
- invalid chunk ranges
- out-of-bounds offsets and sizes
- checksum mismatch
- incomplete zlib streams
- trailing bytes after compressed members
- inconsistent raw sizes
- non-canonical chunk layouts and stray bytes between the last chunk and the index (0.5.7)
- malformed metadata/index field types (booleans, floats, strings, `NaN`) (0.5.7)
- implausible declared compression ratios (0.5.7)

## Atomic writes

The writer creates a sibling temporary file and uses `os.replace` after a successful write. It also flushes and fsyncs the temporary file before replacement.

This is intended to reduce the chance of exposing an incomplete destination after an interrupted write.

## Memory limits when reading untrusted files

Metadata and index sizes are bounded by the file size. Since 0.5.7 a chunk's *declared*
decompressed size is also bounded by its stored size (deflate cannot exceed ~1032:1), so a
file can make the reader allocate at most about 1000x its own size per chunk. A genuine
2 MiB file can therefore still require ~2 GiB for one chunk. If that matters, pass
`max_chunk_bytes=` to `AIDATAReader` and keep `cache_size` small.

## File permissions

The writer creates a temporary file with owner-only permissions (`0600`) and renames it into
place. When overwriting an existing dataset, its permission bits are preserved (0.5.7); new
files are created `0600`. Use `os.chmod` afterwards if group/world access is wanted.

## CRC32 is not authentication

CRC32 detects many accidental changes but is not a cryptographic signature.

Do not interpret this as protection against a malicious file author. A malicious party can modify payload data and calculate a new CRC32.

## SHA-256 metadata integrity

Metadata includes a SHA-256 digest calculated over canonical metadata. This catches accidental or inconsistent metadata changes.

It is still not an authenticated signature because the same party that modifies metadata can recompute the digest.

## Untrusted files

AIDATA files should be treated as untrusted input. The reader performs extensive structural validation, but no binary parser should be considered a sandbox.

If your application processes files from unknown parties, isolate parsing appropriately and keep the library updated.

## Fuzzing

The repository includes deterministic mutation/truncation tests that exercise headers, metadata, payloads, index data, footer data, and file length changes.

For deeper fuzzing, use an external fuzzing framework against the public reader boundary.

## Security reporting

See the repository's `SECURITY.md` for the reporting process.
