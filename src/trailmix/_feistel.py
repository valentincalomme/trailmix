"""A Feistel network over ``[0, 2**width)`` for even and odd widths."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trailmix._rounds import mix

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trailmix._rounds import Blocks


class FeistelNetwork:
    """A keyed bijection on ``[0, 2**width)``, and its inverse.

    The block is split into a left and a right half. For an odd width the left
    half is one bit wider. Rounds alternate: one changes the left half from the
    right one, the next changes the right half from the left one. Each half
    keeps its own width and mask throughout, so nothing is swapped and no output
    can leave the domain. See ``docs/contributing/odd-widths.md`` for why.

    Blocks are integers or ``uint64`` arrays.
    """

    __slots__ = ("_key_pairs", "_left_mask", "_right_bits", "_right_mask")

    def __init__(self, width: int, keys: Sequence[int]) -> None:
        """Build the network with one 64-bit key per round, an even number of them."""
        self._right_bits = width // 2
        self._right_mask = (1 << self._right_bits) - 1
        self._left_mask = (1 << (width - self._right_bits)) - 1
        self._key_pairs = tuple(zip(keys[::2], keys[1::2], strict=True))

    def forward(self, block: Blocks) -> Blocks:
        """Encrypt one block, or an array of blocks."""
        left, right = block >> self._right_bits, block & self._right_mask
        for left_key, right_key in self._key_pairs:
            left ^= mix(right, left_key) & self._left_mask
            right ^= mix(left, right_key) & self._right_mask
        return left << self._right_bits | right

    def backward(self, block: Blocks) -> Blocks:
        """Decrypt: the same steps as `forward`, in reverse."""
        left, right = block >> self._right_bits, block & self._right_mask
        for left_key, right_key in reversed(self._key_pairs):
            right ^= mix(left, right_key) & self._right_mask
            left ^= mix(right, left_key) & self._left_mask
        return left << self._right_bits | right
