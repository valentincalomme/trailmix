"""A batch sampler for PyTorch data loaders. Needs ``trailmix[torch]``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from torch.utils.data import Sampler

if TYPE_CHECKING:
    from trailmix._lineage import TrainingRun

__all__ = ["LineageBatchSampler"]

_ITEMS_AHEAD = 4096
"""Items to compute at once. NumPy is slow for a few items at a time."""


class LineageBatchSampler(Sampler[list[int]]):
    """The batches of one rank of a `TrainingRun`, for a PyTorch ``DataLoader``.

    Pass it as ``batch_sampler``. Each pass over the loader gives the rest of the
    current epoch, and the next pass continues with the next epoch. You don't
    have to call `set_epoch`. Every epoch has its own order without it.

    Count the steps you train on, over all epochs. That number is what lineage
    lookups expect. It is also what to save, because a loader with worker
    processes asks for batches long before they are used:

        state = sampler.run.state_dict(step)

    To resume, pass that state to `load_state_dict` on a new sampler. The batch size
    and number of ranks may differ from the saved ones.

    ``StatefulDataLoader`` from torchdata counts by itself. Its own ``state_dict``
    and ``load_state_dict`` work with this sampler.

    The run already divides the batches over the ranks. Accelerate does that too, so
    call its ``prepare_data_loader`` with ``num_processes=1`` and ``process_index=0``.

    Two things break the link between steps and batches: ``in_order=False`` in the
    loader, and leaving a pass early without calling `start_from`.
    """

    def __init__(
        self, run: TrainingRun, rank: int | None = None, start_step: int = 0
    ) -> None:
        """Start at ``start_step``, for a rank of the current layout.

        Raises `ValueError` if the rank is missing, or if it or the start does not fit
        the current layout.

        Args:
            run: Describes the dataset size, the seed and the layout.
            rank: The rank of this process. Required if the run has several.
            start_step: Number of steps already finished.
        """
        if rank is None:
            if run.layout.world_size > 1:
                msg = f"rank is required: the run has {run.layout.world_size} ranks"
                raise ValueError(msg)
            rank = 0
        # Holds the step at which the next pass starts.
        self._stream = run.stream(rank, start_step)
        self._in_pass = False

    @property
    def run(self) -> TrainingRun:
        """The run, for lineage lookups. It includes layouts from loaded states."""
        return self._stream.run

    @property
    def rank(self) -> int:
        """The rank this sampler belongs to."""
        return self._stream.rank

    @property
    def step(self) -> int:
        """The step at which the current pass started or the next one starts.

        It moves to the next epoch when the loader has asked for the last batch,
        not when that batch was trained on.
        """
        return self._stream.step

    def __repr__(self) -> str:
        """Show the run, the rank and the step at which a pass starts."""
        return f"LineageBatchSampler({self.run}, rank={self.rank}, step={self.step})"

    def __len__(self) -> int:
        """Return the number of batches in a pass that starts at `step`."""
        return self.run.end_of_epoch(self.step) - self.step

    def __iter__(self) -> _Pass:
        """Iterate over the rest of the epoch.

        Raises `RuntimeError` on the first batch, if the previous pass stopped early.
        """
        return _Pass(self, self._begin_pass)

    def _begin_pass(self) -> None:
        if self._in_pass:
            msg = (
                "the previous pass stopped before the end of the epoch, so it is "
                "unknown how many of its batches were used: call "
                "start_from(step) with the number of steps finished"
            )
            raise RuntimeError(msg)
        self._in_pass = True

    def start_from(self, step: int) -> None:
        """Start the next pass at ``step``, the number of steps finished.

        Call this after leaving a pass early, for example with ``break``. The
        sampler cannot know how many of the batches it gave were trained on.

        Raises `ValueError` if ``step`` is before the current layout.
        """
        self._stream = self.run.stream(self.rank, step)
        self._in_pass = False

    def set_epoch(self, epoch: int) -> None:
        """Start the next pass at the first step of ``epoch``, if that lies ahead.

        Training libraries call this before each epoch. After a restart, it tells the
        sampler how far the training was. An epoch that has started or is over changes
        nothing, because a library can count from 0 again after a state was loaded. Use
        `start_from` to go back.
        """
        # A pass that stopped early still raises an error, because skipping its last
        # steps would shift the count of the training loop
        if epoch > self.run.epoch_of(self.step):
            step = self.run.start_of_epoch(epoch)
            self._stream = self.run.stream(self.rank, step)

    @property
    def sampler(self) -> LineageBatchSampler:
        """This sampler itself, where training libraries look for `set_epoch`.

        The batch samplers of PyTorch take their items from another sampler, which has
        the epoch. Some versions of Accelerate only call it there.
        """
        return self

    @property
    def drop_last(self) -> bool:
        """Always an error: only code that divides the batches again asks for this.

        Accelerate does so in ``prepare``, if there are several processes. Each process
        would then train on a part of its batches, and nobody would see it.
        """
        msg = (
            "the run already divides the batches over the processes, and something "
            "wants to divide them again: with Accelerate, use prepare_data_loader "
            "with num_processes=1 and process_index=0 instead of prepare"
        )
        raise RuntimeError(msg)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue from a state saved with `TrainingRun.state_dict`.

        The batch size, number of ranks and policies of this sampler apply from the
        saved step on. Earlier steps keep the ones they were trained with.

        Raises `ValueError` if the state belongs to another order or is invalid.
        """
        run = self.run.load_state_dict(state)
        self._stream = run.stream(self.rank, state["step"])
        self._in_pass = False


class _Pass(Iterator[list[int]]):
    """One pass over the rest of an epoch.

    ``StatefulDataLoader`` saves the state of this iterator after each batch it
    asks for, and later picks the state that belongs to the batches it delivered.
    """

    def __init__(self, sampler: LineageBatchSampler, begin: Callable[[], None]) -> None:
        self._sampler = sampler
        self._begin = begin
        self._restart()

    def _restart(self) -> None:
        self._batches = self._generate()
        self._step: int | None = None

    def __next__(self) -> list[int]:
        return next(self._batches)

    def state_dict(self) -> dict[str, Any]:
        step = self._sampler.step if self._step is None else self._step
        return self._sampler.run.state_dict(step)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._sampler.load_state_dict(state)
        self._restart()

    def _generate(self) -> Iterator[list[int]]:
        # Runs from the first batch on. Loaders create passes that they never use.
        sampler = self._sampler
        self._begin()
        run, rank, step = sampler.run, sampler.rank, sampler.step
        end = run.end_of_epoch(step)
        block = max(1, _ITEMS_AHEAD // run.layout.batch_size)
        while step < end:
            for batch in run.schedule(step, min(block, end - step), rank):
                step += 1
                self._step = step
                if step == end:
                    sampler.start_from(end)
                yield batch.tolist()
