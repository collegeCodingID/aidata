import json

MAGIC = b"AIDT"
VERSION = 1
HEADER_FORMAT = "<4sIII"
HEADER_SIZE = 16
FOOTER_FORMAT = "<QI"
FOOTER_SIZE = 12


def canonical_json_bytes(obj) -> bytes:
    """Serialize ``obj`` to the canonical JSON used for metadata and the index.

    Keys are sorted, separators are compact and non-finite floats are rejected,
    so the same logical metadata always hashes to the same SHA-256 digest.
    Raises ``TypeError``/``ValueError`` for values that cannot be represented.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
