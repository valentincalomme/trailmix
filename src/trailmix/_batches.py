"""A stateful iterator over the batches of one rank."""

from __future__ import annotations

from dataclasses import asdict
from itertools import count
from operator import index
from typing import TYPE_CHECKING, Any

from trailmix._state import check_same

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from trailmix._lineage import TrainingRun


class BatchStream:
    """An endless iterator over the batches of one rank, epoch after epoch.

    Every rank gives one batch per step, so the ranks stay in step. With the
    ``"uneven"`` policy that batch can be empty at the end of an epoch.
    """

    __slots__ = ("_rank", "_run", "_step")

    def __init__(self, run: TrainingRun, rank: int = 0, start_step: int = 0) -> None:
        """Start at ``start_step``, for a rank of the current layout."""
        rank, start_step = index(rank), index(start_step)
        if not 0 <= rank < run.layout.world_size:
            msg = f"rank must be in [0, {run.layout.world_size}), got {rank}"
            raise ValueError(msg)
        first_step = run.segments[-1].start_step
        if start_step < first_step:
            msg = (
                f"start_step must be at least {first_step}, where the current "
                f"layout starts, got {start_step}"
            )
            raise ValueError(msg)
        self._run = run
        self._rank = rank
        self._step = start_step

    @property
    def run(self) -> TrainingRun:
        """The run, for lineage lookups. It includes layouts from loaded states."""
        return self._run

    @property
    def rank(self) -> int:
        """The rank this stream belongs to."""
        return self._rank

    @property
    def step(self) -> int:
        """Step of the next batch, which is also the number of steps finished."""
        return self._step

    def __iter__(self) -> BatchStream:
        """Return the stream itself."""
        return self

    def __next__(self) -> tuple[int, ...]:
        """Return the next batch. Never raises `StopIteration`."""
        batch = self._run.batch(self._step, self._rank)
        self._step += 1
        return batch

    def for_worker(self, worker: int, num_workers: int) -> Iterator[tuple[int, ...]]:
        """Iterate over the batches that one loader process prepares.

        Workers take turns in whole batches, starting at the current step. Taking
        one batch from each worker in turn gives the same batches as the stream
        itself, so the number of workers does not affect lineage.

        This does not advance the stream. Save the state with
        `TrainingRun.state_dict` and the number of steps the model was trained on.
        """
        worker, num_workers = index(worker), index(num_workers)
        if not 0 <= worker < num_workers:
            msg = f"worker must be in [0, {num_workers}), got {worker}"
            raise ValueError(msg)
        run, rank = self._run, self._rank
        steps = count(self._step + worker, num_workers)
        return (run.batch(step, rank) for step in steps)

    def state_dict(self) -> dict[str, Any]:
        """Return the state after the batches given so far, ready for JSON.

        The state is the same on every rank. If batches are read ahead of
        training, use `TrainingRun.state_dict` with the number of trained steps.
        """
        return self._run.state_dict(self._step)

    def load_state_dict(self, state: Mapping[str, Any]) -> BatchStream:
        """Continue from a saved state, and return the stream itself.

        The batch size, number of ranks and policies of this stream apply from
        the saved step on. Earlier steps keep the ones they were trained with.

        Raises `ValueError` if the state belongs to another order or is invalid.
        """
        saved = type(self._run).from_state_dict(state)
        permutations = self._run.permutations
        check_same(
            state,
            {
                "n": permutations.n,
                "seed": permutations.seed,
                "rounds": permutations.rounds,
            },
        )
        self._run = saved.resume(state["step"], **asdict(self._run.layout))
        self._step = state["step"]
        return self
