"""A stateful iterator over a `PermutationStream`."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, Any

from trailmix._state import check_same, check_state
from trailmix._version import ALGO_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trailmix._epochs import PermutationStream

_STATE_KEYS = ("algo_version", "n", "seed", "rounds", "step")


class IndexStream:
    """An endless iterator over the items of epoch 0, then epoch 1, and so on.

    The only state is `step`. The epoch and the position are computed from it, so
    they cannot disagree with each other or with the items returned.
    """

    __slots__ = ("_permutations", "_step")

    def __init__(self, permutations: PermutationStream, start_step: int = 0) -> None:
        """Start at ``start_step``, counted in items from the start of epoch 0."""
        start_step = index(start_step)
        if start_step < 0:
            msg = f"start_step must not be negative, got {start_step}"
            raise ValueError(msg)
        self._permutations = permutations
        self._step = start_step

    @property
    def step(self) -> int:
        """Number of items before the next one, counted from epoch 0."""
        return self._step

    @property
    def epoch(self) -> int:
        """Epoch of the next item."""
        return self._step // self._permutations.n

    @property
    def position(self) -> int:
        """Position of the next item within its epoch."""
        return self._step % self._permutations.n

    def __iter__(self) -> IndexStream:
        """Return the stream itself."""
        return self

    def __next__(self) -> int:
        """Return the next item. Never raises `StopIteration`."""
        item = self._permutations.at(self.epoch, self.position)
        self._step += 1
        return item

    def state_dict(self) -> dict[str, Any]:
        """Return the state, ready for JSON."""
        return {
            "algo_version": ALGO_VERSION,
            "n": self._permutations.n,
            "seed": self._permutations.seed,
            "rounds": self._permutations.rounds,
            "step": self._step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> IndexStream:
        """Continue from a saved state, and return the stream itself.

        Raises `ValueError` if the state belongs to another order.
        """
        check_state(state, _STATE_KEYS)
        check_same(state, {k: v for k, v in self.state_dict().items() if k != "step"})
        self._step = IndexStream(self._permutations, state["step"]).step
        return self
