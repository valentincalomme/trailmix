"""A stateful iterator over the items of `EpochPermutations`."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, Any

from trailmix._state import check_same, check_state
from trailmix._version import ALGO_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trailmix._epochs import EpochPermutations

_STATE_KEYS = ("algo_version", "n", "seed", "rounds", "items_done")


class ItemStream:
    """An endless iterator over the items of epoch 0, then epoch 1, and so on.

    The only state is `items_done`. The epoch and the position are computed from it, so
    they cannot disagree with each other or with the items returned.
    """

    __slots__ = ("_items_done", "_permutations")

    def __init__(self, permutations: EpochPermutations, start_item: int = 0) -> None:
        """Skip ``start_item`` items, counted from the start of epoch 0."""
        start_item = index(start_item)
        if start_item < 0:
            msg = f"start_item must not be negative, got {start_item}"
            raise ValueError(msg)
        self._permutations = permutations
        self._items_done = start_item

    @property
    def items_done(self) -> int:
        """Number of items given before the next one, counted from epoch 0."""
        return self._items_done

    @property
    def epoch(self) -> int:
        """Epoch of the next item."""
        return self._items_done // self._permutations.n

    @property
    def position(self) -> int:
        """Position of the next item within its epoch."""
        return self._items_done % self._permutations.n

    def __repr__(self) -> str:
        """Show the order and the place in it."""
        return f"ItemStream({self._permutations}, items_done={self._items_done})"

    def __iter__(self) -> ItemStream:
        """Return the stream itself."""
        return self

    def __next__(self) -> int:
        """Return the next item. Never raises `StopIteration`."""
        item = self._permutations.at(self.epoch, self.position)
        self._items_done += 1
        return item

    def state_dict(self) -> dict[str, Any]:
        """Return the state, ready for JSON."""
        return {
            "algo_version": ALGO_VERSION,
            "n": self._permutations.n,
            "seed": self._permutations.seed,
            "rounds": self._permutations.rounds,
            "items_done": self._items_done,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> ItemStream:
        """Continue from a saved state, and return the stream itself.

        Raises `ValueError` if the state belongs to another order.
        """
        check_state(state, _STATE_KEYS)
        own = self.state_dict()
        del own["items_done"]
        check_same(state, own)
        restored = ItemStream(self._permutations, state["items_done"])
        self._items_done = restored.items_done
        return self
