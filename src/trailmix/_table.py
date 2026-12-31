"""A stored shuffle, for sizes at which a Feistel network is not random enough."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trailmix._rounds import Blocks


class ShuffledTable:
    """A stored permutation of ``0..n-1`` with the interface of `FeistelNetwork`.

    This is a Fisher-Yates shuffle. With random words, every ordering is equally
    likely, up to a rounding error of about ``n / 2**64`` per swap.
    """

    __slots__ = ("_items", "_positions")

    def __init__(self, n: int, words: Sequence[int]) -> None:
        """Shuffle with ``n`` random 64-bit integers."""
        items = list(range(n))
        for last in range(n - 1, 0, -1):
            # Scales the word to [0, last], without the bias of a remainder.
            other = words[last] * (last + 1) >> 64
            items[last], items[other] = items[other], items[last]
        self._items = array("Q", items)
        self._positions = array("Q", sorted(range(n), key=items.__getitem__))

    def forward(self, block: Blocks) -> Blocks:
        """Return the item at a position, or an array of items."""
        return _look_up(self._items, block)

    def backward(self, block: Blocks) -> Blocks:
        """Return the position of an item, or an array of positions."""
        return _look_up(self._positions, block)


def _look_up(table: array[int], index: Blocks) -> Blocks:
    if isinstance(index, int):
        return table[index]
    from trailmix._arrays import as_array

    return as_array(table)[index]
