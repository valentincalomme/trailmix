"""A family of permutations, one per epoch."""

from __future__ import annotations

from functools import lru_cache, partial
from operator import index
from typing import TYPE_CHECKING

from trailmix.core import DEFAULT_ROUNDS, SeekablePermutation
from trailmix.stream import IndexStream

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from trailmix.arrays import IntArray

_CACHED_EPOCHS = 8


class PermutationStream:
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
        return f"PermutationStream(n={self.n}, seed={self.seed}, rounds={self.rounds})"

    def __eq__(self, other: object) -> bool:
        """Compare by parameters: equal streams give equal orders."""
        if not isinstance(other, PermutationStream):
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

        Raises:
            IndexError: If ``position`` is not in ``[0, n)``.
        """
        return self._permutation(epoch).at(position)

    def position_of(self, epoch: int, item: int) -> int:
        """Return the position of ``item`` in ``epoch``. The inverse of `at`.

        Raises:
            ValueError: If ``item`` is not in ``[0, n)``.
        """
        return self._permutation(epoch).index_of(item)

    def at_batch(self, epoch: int, positions: ArrayLike) -> IntArray:
        """Return the items at many positions in ``epoch``. Needs NumPy.

        Raises:
            IndexError: If a position is not in ``[0, n)``.
        """
        return self._permutation(epoch).at_batch(positions)

    def position_of_batch(self, epoch: int, items: ArrayLike) -> IntArray:
        """Return the positions of many items in ``epoch``. Needs NumPy.

        Raises:
            ValueError: If an item is not in ``[0, n)``.
        """
        return self._permutation(epoch).index_of_batch(items)

    def schedule(self, start_step: int, count: int) -> IntArray:
        """Return the next ``count`` items from ``start_step`` on. Needs NumPy.

        These are the items that ``stream(start_step)`` gives, so a step is one
        item, and the items can span several epochs.
        """
        from trailmix.arrays import concatenate, from_range

        start_step, count = index(start_step), index(count)
        if start_step < 0 or count < 0:
            raise ValueError(
                f"start_step and count must not be negative, got {start_step}, {count}"
            )
        parts = []
        while count:
            epoch, position = divmod(start_step, self.n)
            size = min(count, self.n - position)
            positions = range(position, position + size)
            parts.append(self.at_batch(epoch, from_range(positions)))
            start_step += size
            count -= size
        return concatenate(parts)  # type: ignore[no-any-return]

    def stream(self, start_step: int = 0) -> IndexStream:
        """Iterate over the items of this and all later epochs, without end.

        Args:
            start_step: Number of items to skip, counted from the start of epoch
                0. Skipping takes no time. A step is one item, not one batch.
        """
        return IndexStream(self, start_step)


def _rebuild(n: int, seed: int, rounds: int) -> PermutationStream:
    return PermutationStream(n, seed, rounds=rounds)
