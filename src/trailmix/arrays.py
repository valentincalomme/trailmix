"""Lookups for many values at once, with NumPy.

This is the only module that imports NumPy. It is loaded on first use, because
the rest of the package works without it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

try:
    import numpy as np
except ImportError as error:
    raise ImportError("array lookups need NumPy: install trailmix[numpy]") from error

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    IntArray = NDArray[np.int64] | NDArray[np.uint64]

_CHUNK = 16_384
"""Values handled at once. Small enough for the processor's cache."""

_FEW = 32
"""From this many values down, NumPy is slower than one value at a time."""


def as_array(values: Any) -> Any:
    """View a buffer of integers as an array, without copying it."""
    return np.asarray(values)


def look_up(
    values: ArrayLike, n: int, function: Callable[[Any], Any], error: type[Exception]
) -> IntArray:
    """Apply a permutation of ``[0, 2**width)`` to values in ``[0, n)``.

    Results outside ``[0, n)`` go through the function again (cycle-walking), as
    in `SeekablePermutation.at`. The result has the shape of ``values``. It holds
    signed integers, except for ``n`` above ``2**63``, where they do not fit.

    Raises:
        TypeError: If the values are not integers.
        error: If a value is not in ``[0, n)``.
    """
    array = np.asarray(values)
    if array.size and array.dtype.kind not in "iu":
        raise TypeError(f"expected integers, got an array of {array.dtype}")
    if array.size and not (int(array.min()) >= 0 and int(array.max()) < n):
        raise error(
            f"all values must be in [0, {n}), got {array.min()} to {array.max()}"
        )
    flat = array.reshape(-1).astype(np.uint64)
    for start in range(0, flat.size, _CHUNK):
        chunk = function(flat[start : start + _CHUNK])
        outside = np.flatnonzero(chunk > n - 1)
        while outside.size > _FEW:
            chunk[outside] = function(chunk[outside])
            outside = outside[chunk[outside] > n - 1]
        for i in outside.tolist():
            value = int(chunk[i])
            while value >= n:
                value = function(value)
            chunk[i] = value
        flat[start : start + _CHUNK] = chunk
    result = flat.reshape(array.shape)
    return result if n > 2**63 else result.view(np.int64)


def from_range(values: range) -> NDArray[np.uint64]:
    """Return a range as an array, for values up to ``2**64 - 1``."""
    counter = np.arange(len(values), dtype=np.uint64)
    return counter * np.uint64(values.step) + np.uint64(values.start)


def concatenate(arrays: list[Any]) -> Any:
    """Join arrays, or return an empty one if there are none."""
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
