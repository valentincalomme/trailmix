"""Lookups for many values at once, with NumPy.

This is the only module that imports NumPy. It is loaded on first use, because
the rest of the package works without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

try:
    import numpy as np
except ImportError as error:
    msg = "array lookups need NumPy: install trailmix[numpy]"
    raise ImportError(msg) from error

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable, Sequence

    from numpy.typing import ArrayLike, NDArray

    IntArray = NDArray[np.int64] | NDArray[np.uint64]

_CHUNK = 16_384
"""Values handled at once. Small enough for the processor's cache."""

_FEW = 32
"""From this many values down, NumPy is slower than one value at a time."""


def as_array(values: array[int]) -> NDArray[np.uint64]:
    """View a buffer of integers as an array, without copying it."""
    return np.asarray(values)


def look_up(
    values: ArrayLike, n: int, function: Callable[[Any], Any], error: type[Exception]
) -> IntArray:
    """Apply a permutation of ``[0, 2**width)`` to values in ``[0, n)``.

    Results outside ``[0, n)`` go through the function again (cycle-walking), as
    in `SeekablePermutation.at`. The result has the shape of ``values``. It holds
    signed integers, except for ``n`` above ``2**63``, where they do not fit.

    Raises `TypeError` if the values are not integers, and `error` if a value is not in
    ``[0, n)``.
    """
    given = np.asarray(values)
    if given.size and given.dtype.kind not in "iu":
        msg = f"expected integers, got an array of {given.dtype}"
        raise TypeError(msg)
    if given.size and not (int(given.min()) >= 0 and int(given.max()) < n):
        msg = f"all values must be in [0, {n}), got {given.min()} to {given.max()}"
        raise error(msg)
    flat = given.reshape(-1).astype(np.uint64)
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
    result = flat.reshape(given.shape)
    return result if n > 2**63 else result.view(np.int64)


def from_range(values: range) -> NDArray[np.uint64]:
    """Return a range as an array, for values up to ``2**64 - 1``."""
    counter = np.arange(len(values), dtype=np.uint64)
    return counter * np.uint64(values.step) + np.uint64(values.start)


def concatenate(arrays: Sequence[NDArray[Any]]) -> NDArray[Any]:
    """Join arrays, or return an empty one if there are none."""
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
