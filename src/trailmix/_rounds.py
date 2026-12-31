"""The key schedule, and the round function of the Feistel network."""

from hashlib import shake_256
from struct import unpack
from typing import Any, TypeAlias

from trailmix._version import ALGO_VERSION

Blocks: TypeAlias = Any
"""An integer, or a ``uint64`` array. What goes in is also what comes out.

A type variable would say so, but ty loses track of one behind an operator.
"""

_PREFIX = b"permstream"
"""Part of the order. A new package name must not change it."""
_MASK = 2**64 - 1
# The multipliers of the SplitMix64 generator.
_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
_MULTIPLIER_2 = 0x94D049BB133111EB


def random_words(
    count: int, *, n: int, seed: int, epoch: int, rounds: int
) -> tuple[int, ...]:
    """Derive ``count`` pseudorandom 64-bit integers from the parameters.

    Every parameter goes into the hash, so changing any one of them gives an
    unrelated order. That includes ``n``: without it, two dataset sizes with the
    same bit width would share a cipher and produce nearly the same order.

    ``n``, ``seed`` and ``epoch`` must fit in 64 bits, with ``n`` stored as
    ``n - 1`` so that ``2**64`` is allowed.
    """
    parameters = (ALGO_VERSION, n - 1, seed, epoch, rounds)
    message = _PREFIX + b"".join(value.to_bytes(8, "little") for value in parameters)
    return unpack(f"<{count}Q", shake_256(message).digest(8 * count))


def mix(half: Blocks, key: int) -> Blocks:
    """Return 32 pseudorandom bits for one half of a block.

    ``half`` is an integer below ``2**32`` or a ``uint64`` array of them. The mask
    does nothing for an array, which wraps around by itself. It is there so that
    one definition serves both, and they cannot give different orders.
    """
    x = (half ^ key) * _MULTIPLIER_1 & _MASK
    x = (x ^ x >> 32) * _MULTIPLIER_2 & _MASK
    return x >> 32
