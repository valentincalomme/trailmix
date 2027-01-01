"""The generic core: one fixed, seekable permutation."""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index
from typing import TYPE_CHECKING

from trailmix._feistel import FeistelNetwork
from trailmix._rounds import random_words
from trailmix._table import ShuffledTable

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from trailmix._arrays import IntArray

DEFAULT_ROUNDS = 8
"""With fewer rounds, ``benchmarks/quality.py`` finds patterns above `MAX_TABLE`."""

MIN_ROUNDS = 4
"""With fewer, a Feistel network can't look random in both directions."""

MAX_TABLE = 1024
"""Largest ``n`` that is shuffled in memory.

With 8 rounds, ``benchmarks/quality.py`` finds patterns in a Feistel network up to
about 128 items. This leaves a margin, and costs at most 16 KB per epoch.
"""

_MAX_N = 2**64
_MAX_KEY = 2**64


@dataclass(frozen=True, slots=True)
class SeekablePermutation:
    """A pseudorandom permutation of ``0..n-1`` that is never stored.

    `at` and `position_of` are pure functions and inverses of each other. Both take
    constant time on average and constant memory, whatever ``n`` is. Up to 1,024
    items are shuffled in memory instead, because the cipher is not random enough
    for so few.

    The same parameters always give the same permutation. It is pseudorandom,
    not a uniform draw from all ``n!`` orderings, and not cryptographically
    secure.

    Attributes:
        n: Number of items, from 1 to ``2**64``.
        seed: Any integer in ``[0, 2**64)``.
        epoch: Selects one permutation from the family that belongs to ``seed``,
            in ``[0, 2**64)``.
        rounds: Number of Feistel rounds: even, and at least 4. Fewer rounds are
            faster and less random.
    """

    n: int
    seed: int
    epoch: int = 0
    rounds: int = field(default=DEFAULT_ROUNDS, kw_only=True)
    _cipher: FeistelNetwork | ShuffledTable = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate the parameters and derive the keys."""
        for name in ("n", "seed", "epoch", "rounds"):
            # Accepts NumPy integers and rejects floats.
            object.__setattr__(self, name, index(getattr(self, name)))
        if not 1 <= self.n <= _MAX_N:
            msg = f"n must be between 1 and 2**64, got {self.n}"
            raise ValueError(msg)
        if not 0 <= self.seed < _MAX_KEY:
            msg = f"seed must be in [0, 2**64), got {self.seed}"
            raise ValueError(msg)
        if not 0 <= self.epoch < _MAX_KEY:
            msg = f"epoch must be in [0, 2**64), got {self.epoch}"
            raise ValueError(msg)
        if self.rounds < MIN_ROUNDS or self.rounds % 2:
            msg = f"rounds must be even and at least {MIN_ROUNDS}, got {self.rounds}"
            raise ValueError(msg)
        in_memory = self.n <= MAX_TABLE
        words = random_words(
            self.n if in_memory else self.rounds,
            n=self.n,
            seed=self.seed,
            epoch=self.epoch,
            rounds=self.rounds,
        )
        cipher = (
            ShuffledTable(self.n, words)
            if in_memory
            else FeistelNetwork((self.n - 1).bit_length(), words)
        )
        object.__setattr__(self, "_cipher", cipher)

    def __reduce__(self) -> tuple[object, ...]:
        """Pickle the parameters only. The keys follow from them."""
        return _rebuild, (self.n, self.seed, self.epoch, self.rounds)

    def at(self, position: int) -> int:
        """Return the item at ``position``.

        Raises `IndexError` if ``position`` is not in ``[0, n)``.
        """
        position = index(position)
        if not 0 <= position < self.n:
            msg = f"position must be in [0, {self.n}), got {position}"
            raise IndexError(msg)
        # Cycle-walking: the cipher permutes [0, 2**width), so keep applying it
        # until the result is below n. Fewer than 2 steps are needed on average.
        item: int = self._cipher.forward(position)
        while item >= self.n:
            item = self._cipher.forward(item)
        return item

    def position_of(self, item: int) -> int:
        """Return the position of ``item``. The inverse of `at`.

        Raises `ValueError` if ``item`` is not in ``[0, n)``.
        """
        item = index(item)
        if not 0 <= item < self.n:
            msg = f"item must be in [0, {self.n}), got {item}"
            raise ValueError(msg)
        position: int = self._cipher.backward(item)
        while position >= self.n:
            position = self._cipher.backward(position)
        return position

    def at_batch(self, positions: ArrayLike) -> IntArray:
        """Return the items at many positions, as an array of the same shape.

        The items are the same as from `at`, only faster for more than about 40
        positions. Needs NumPy.

        Raises `IndexError` if a position is not in ``[0, n)``.
        """
        from trailmix._arrays import look_up

        return look_up(positions, self.n, self._cipher.forward, IndexError)

    def position_of_batch(self, items: ArrayLike) -> IntArray:
        """Return the positions of many items. The inverse of `at_batch`.

        Raises `ValueError` if an item is not in ``[0, n)``.
        """
        from trailmix._arrays import look_up

        return look_up(items, self.n, self._cipher.backward, ValueError)


def _rebuild(n: int, seed: int, epoch: int, rounds: int) -> SeekablePermutation:
    return SeekablePermutation(n, seed, epoch, rounds=rounds)
