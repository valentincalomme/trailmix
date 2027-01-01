"""A family of permutations, one per epoch."""

from __future__ import annotations

from functools import lru_cache, partial
from operator import index
from typing import TYPE_CHECKING

from trailmix._core import DEFAULT_ROUNDS, SeekablePermutation
from trailmix._stream import ItemStream

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from trailmix._arrays import IntArray

_CACHED_EPOCHS = 8


class EpochPermutations:
    """An independent pseudorandom permutation of ``0..n-1`` for every epoch.

    All lookups are pure functions of ``(n, seed, rounds, epoch)`` and the
    position or item, so they can be made in any order and from any thread or
    process.
    """

    __slots__ = ("_first", "_permutation")

    def __init__(self, n: int, seed: int, *, rounds: int = DEFAULT_ROUNDS) -> None:
        """Create the family. See `SeekablePermutation` for the valid ranges."""
        self._first = SeekablePermutation(n, seed, rounds=rounds)
        # Deriving keys costs several times as much as a lookup, so keep recent epochs.
        self._permutation = lru_cache(maxsize=_CACHED_EPOCHS)(
            partial(SeekablePermutation, self.n, self.seed, rounds=self.rounds)
        )

    @property
    def n(self) -> int:
        """Number of items in each epoch."""
        return self._first.n

    @property
    def seed(self) -> int:
        """The seed shared by all epochs."""
        return self._first.seed

    @property
    def rounds(self) -> int:
        """Number of Feistel rounds."""
        return self._first.rounds

    def __repr__(self) -> str:
        """Show the parameters."""
        return f"EpochPermutations(n={self.n}, seed={self.seed}, rounds={self.rounds})"

    def __eq__(self, other: object) -> bool:
        """Compare by parameters: equal parameters give equal orders."""
        if not isinstance(other, EpochPermutations):
            return NotImplemented
        return self._first == other._first

    def __hash__(self) -> int:
        """Hash by parameters."""
        return hash(self._first)

    def __reduce__(self) -> tuple[object, ...]:
        """Pickle the parameters only, so that worker processes can receive it."""
        return _rebuild, (self.n, self.seed, self.rounds)

    def permutation(self, epoch: int) -> SeekablePermutation:
        """Return the permutation used in ``epoch``."""
        return self._permutation(epoch)

    def at(self, epoch: int, position: int) -> int:
        """Return the item at ``position`` in ``epoch``.

        Raises `IndexError` if ``position`` is not in ``[0, n)``.
        """
        return self._permutation(epoch).at(position)

    def position_of(self, epoch: int, item: int) -> int:
        """Return the position of ``item`` in ``epoch``. The inverse of `at`.

        Raises `ValueError` if ``item`` is not in ``[0, n)``.
        """
        return self._permutation(epoch).position_of(item)

    def at_batch(self, epoch: int, positions: ArrayLike) -> IntArray:
        """Return the items at many positions in ``epoch``. Needs NumPy.

        Raises `IndexError` if a position is not in ``[0, n)``.
        """
        return self._permutation(epoch).at_batch(positions)

    def position_of_batch(self, epoch: int, items: ArrayLike) -> IntArray:
        """Return the positions of many items in ``epoch``. Needs NumPy.

        Raises `ValueError` if an item is not in ``[0, n)``.
        """
        return self._permutation(epoch).position_of_batch(items)

    def schedule(self, start_item: int, count: int) -> IntArray:
        """Return the next ``count`` items from ``start_item`` on. Needs NumPy.

        These are the items that ``stream(start_item)`` gives. They can span
        several epochs.
        """
        from trailmix._arrays import concatenate, from_range

        start_item, count = index(start_item), index(count)
        if start_item < 0 or count < 0:
            msg = (
                f"start_item and count must not be negative, got {start_item}, {count}"
            )
            raise ValueError(msg)
        parts = []
        while count:
            epoch, position = divmod(start_item, self.n)
            size = min(count, self.n - position)
            positions = range(position, position + size)
            parts.append(self.at_batch(epoch, from_range(positions)))
            start_item += size
            count -= size
        return concatenate(parts)

    def stream(self, start_item: int = 0) -> ItemStream:
        """Iterate over the items of this and all later epochs, without end.

        Args:
            start_item: Number of items to skip, counted from the start of epoch
                0. Skipping takes no time.
        """
        return ItemStream(self, start_item)


def _rebuild(n: int, seed: int, rounds: int) -> EpochPermutations:
    return EpochPermutations(n, seed, rounds=rounds)
