"""Small shared argument-validation helpers (private API)."""

from __future__ import annotations

from typing import Any

import numpy as np


def is_integer(value: Any) -> bool:
    """Return True for Python/NumPy integers, and False for everything else.

    ``bool`` and ``np.bool_`` are rejected on purpose: ``True`` silently acting
    as ``1`` (e.g. ``reader[True]`` or ``cache_size=True``) is almost always a
    caller bug. ``np.integer`` is accepted so that values coming out of NumPy
    code (``np.int64(4)``) behave exactly like plain ``int``.
    """
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
