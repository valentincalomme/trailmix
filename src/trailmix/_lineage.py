"""Which items were used at a training step, and when an item was used."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from itertools import groupby
from operator import index, itemgetter
from typing import TYPE_CHECKING, Any, NamedTuple

from trailmix._batches import BatchStream
from trailmix._core import DEFAULT_ROUNDS
from trailmix._epochs import EpochPermutations
from trailmix._layout import BatchLayout, Remainder
from trailmix._state import check_same, check_segments, check_state
from trailmix._version import ALGO_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trailmix._arrays import IntArray

_STATE_KEYS = ("algo_version", "n", "seed", "rounds", "dataset", "step", "segments")


class StepItems(NamedTuple):
    """The items used at one training step."""

    step: int
    epoch: int
    batches: tuple[tuple[int, ...], ...]
    """One batch per rank. ``batches[2]`` belongs to rank 2."""


class ItemUse(NamedTuple):
    """One use of an item during training."""

    step: int
    epoch: int
    rank: int
    slot: int
    """Place within the batch of that rank."""
    padding: bool
    """Whether this use is an extra copy that fills up the ranks."""


@dataclass(frozen=True, slots=True)
class Segment:
    """A part of a run during which the layout did not change.

    Attributes:
        start_step: First step of the segment.
        epoch: Epoch of that step.
        offset: Number of positions of that epoch used before the segment.
        layout: How positions are divided over steps and ranks.
    """

    start_step: int
    epoch: int
    offset: int
    layout: BatchLayout


# Each method is one question about a run, and people look for them in one place
# ruff: ignore[too-many-public-methods]
class TrainingRun:
    """The items of every step and rank of a training run, in both directions.

    A step is one batch on every rank. Steps count from 0 and continue over the
    epochs. With gradient accumulation, count every batch as a step, not every
    optimizer update.

    A run is immutable. `resume` returns a new run that uses another batch size
    or number of ranks from a given step on, and remembers the earlier ones, so
    lookups before the change stay correct.

    Lookups are computed, not recorded. They describe what a run with these
    parameters uses, including steps that were not reached yet.
    """

    __slots__ = ("_dataset", "_permutations", "_segments")

    # These describe one run, and all but the first two are named by the caller
    # ruff: ignore[too-many-parameters]
    def __init__(
        self,
        n: int,
        seed: int,
        *,
        batch_size: int,
        world_size: int = 1,
        remainder: Remainder = "pad",
        drop_last: bool = False,
        rounds: int = DEFAULT_ROUNDS,
        dataset: str | None = None,
    ) -> None:
        """Describe a run from step 0.

        Raises `ValueError` if a value is out of range, or if an epoch has no batch,
        and `TypeError` if ``dataset`` is not text.

        Args:
            n: Number of items in the dataset.
            seed: Any integer in ``[0, 2**64)``.
            batch_size: Items per batch on one rank.
            world_size: Number of ranks.
            remainder: What to do when the items do not divide equally over the
                ranks: ``"pad"``, ``"drop"`` or ``"uneven"``. See `BatchLayout`.
            drop_last: Whether each rank leaves out a last batch that is not full.
            rounds: See `SeekablePermutation`.
            dataset: A name for the dataset and its version, such as
                ``"wiki-2026-12"``. It is saved in the state, and a run with another
                name refuses that state. It does not affect the order.
        """
        if dataset is not None and not isinstance(dataset, str):
            msg = f"dataset must be a name or None, got {dataset!r}"
            raise TypeError(msg)
        self._dataset = dataset
        self._permutations = EpochPermutations(n, seed, rounds=rounds)
        layout = BatchLayout(batch_size, world_size, remainder, drop_last)
        self._check_layout(layout)
        self._segments: tuple[Segment, ...] = (Segment(0, 0, 0, layout),)

    @property
    def permutations(self) -> EpochPermutations:
        """The order of the items in each epoch, independent of the layout."""
        return self._permutations

    @property
    def dataset(self) -> str | None:
        """The name of the dataset, if it has one."""
        return self._dataset

    @property
    def segments(self) -> tuple[Segment, ...]:
        """The layouts used so far, oldest first."""
        return self._segments

    @property
    def layout(self) -> BatchLayout:
        """The current layout."""
        return self._segments[-1].layout

    def __repr__(self) -> str:
        """Show the parameters and all layouts."""
        layouts = ", ".join(f"{s.start_step}: {s.layout}" for s in self._segments)
        name = "" if self._dataset is None else f", dataset={self._dataset!r}"
        return f"TrainingRun({self._permutations}, {{{layouts}}}{name})"

    def __eq__(self, other: object) -> bool:
        """Compare by parameters, layouts and the name of the dataset."""
        if not isinstance(other, TrainingRun):
            return NotImplemented
        return (self._permutations, self._segments, self._dataset) == (
            other._permutations,
            other._segments,
            other._dataset,
        )

    def __hash__(self) -> int:
        """Hash by parameters, layouts and the name of the dataset."""
        return hash((self._permutations, self._segments, self._dataset))

    def batch(self, step: int, rank: int) -> tuple[int, ...]:
        """Return the items that ``rank`` uses at ``step``.

        The batch can be empty at the last step of an epoch if the remainder
        policy is ``"uneven"``.

        Raises `IndexError` if the step is negative or the rank did not exist then.
        """
        epoch, positions = self._positions(step, rank)
        permutation = self._permutations.permutation(epoch)
        # Padding continues past the end of the epoch, back at its first position.
        return tuple(permutation.at(p % self._permutations.n) for p in positions)

    def schedule(self, step: int, count: int, rank: int = 0) -> list[IntArray]:
        """Return the batches of ``rank`` for ``count`` steps, from ``step`` on.

        The items are the same as from `batch`. Use this to look ahead, for example
        to load the coming batches into a cache. For many items it is much faster
        than one call to `batch` per step. Needs NumPy.

        Raises `ValueError` if ``count`` is negative, and `IndexError` if a step is
        negative or the rank does not exist then.
        """
        from trailmix._arrays import concatenate, from_range

        step, count = index(step), index(count)
        if count < 0:
            msg = f"count must not be negative, got {count}"
            raise ValueError(msg)
        steps = [self._positions(s, rank) for s in range(step, step + count)]
        batches: list[IntArray] = []
        for epoch, group in groupby(steps, key=itemgetter(0)):
            positions = [from_range(positions) for _, positions in group]
            items = self._permutations.at_batch(
                epoch, concatenate(positions) % self._permutations.n
            )
            start = 0
            for batch in positions:
                batches.append(items[start : start + batch.size])
                start += batch.size
        return batches

    def epoch_of(self, step: int) -> int:
        """Return the epoch that ``step`` belongs to.

        Raises `IndexError` if ``step`` is negative.
        """
        return self._find(self._segment_at(step), step)[0]

    def start_of_epoch(self, epoch: int) -> int:
        """Return the first step of ``epoch``.

        Raises `ValueError` if ``epoch`` is negative.
        """
        # Every layout uses the first position of an epoch, and uses it first
        item = self._permutations.at(epoch, 0)
        return self.when(item, epoch)[0].step

    def end_of_epoch(self, step: int) -> int:
        """Return the first step of the epoch after the one of ``step``.

        That is also the number of steps finished when the epoch is complete.

        Raises `IndexError` if ``step`` is negative.
        """
        n = self._permutations.n
        epoch = self.epoch_of(step)
        current = self._segments.index(self._segment_at(step))
        while True:
            segment = self._segments[current]
            found, offset, step_in_epoch = self._find(segment, step)
            if found > epoch:
                # The rest of the epoch was too small for a step of this layout.
                return step
            end = index(step) - step_in_epoch + segment.layout.steps(n - offset)
            later = self._segments[current + 1 : current + 2]
            if not later or later[0].start_step >= end:
                return end
            # The next layout starts within this epoch, and divides the rest of it.
            current, step = current + 1, later[0].start_step

    def locate(self, step: int) -> StepItems:
        """Return the epoch and the items of all ranks at ``step``.

        Raises `IndexError` if ``step`` is negative.
        """
        # A NumPy integer would end up in the result, which JSON can't hold then
        step = index(step)
        ranks = range(self._segment_at(step).layout.world_size)
        batches = tuple(self.batch(step, rank) for rank in ranks)
        return StepItems(step, self.epoch_of(step), batches)

    def when(self, item: int, epoch: int) -> tuple[ItemUse, ...]:
        """Return every use of ``item`` in ``epoch``, earliest first.

        There is one use in most cases, more if the item also served as padding,
        and none if the layout dropped it.

        Raises `ValueError` if ``item`` is not in ``[0, n)`` or ``epoch`` is negative.
        """
        epoch = index(epoch)  # For the same reason as in `locate`
        n = self._permutations.n
        position = self._permutations.position_of(epoch, item)
        uses = []
        ends = (*(segment.start_step for segment in self._segments[1:]), None)
        for segment, end in zip(self._segments, ends, strict=True):
            if segment.epoch > epoch:
                break
            layout = segment.layout
            start_step, offset = self._start_of_epoch(segment, epoch)
            # Copies of the item lie n positions apart, and padding adds fewer
            # than world_size positions.
            for copy in range(position, n + layout.world_size, n):
                if copy < offset:
                    continue
                i, rank = divmod(copy - offset, layout.world_size)
                if i >= layout.items_on_rank(n - offset, rank):
                    continue
                step_in_epoch, slot = divmod(i, layout.batch_size)
                step = start_step + step_in_epoch
                if end is None or step < end:
                    uses.append(ItemUse(step, epoch, rank, slot, copy >= n))
        return tuple(sorted(uses))

    def uses(self, item: int, before_step: int) -> tuple[ItemUse, ...]:
        """Return every use of ``item`` in steps ``0`` to ``before_step - 1``.

        This answers whether a checkpoint saved after ``before_step`` steps has
        seen the item. It takes one lookup per epoch.

        Raises `ValueError` if ``item`` is not in ``[0, n)``, and `IndexError` if
        ``before_step`` is negative.
        """
        return tuple(
            use
            for epoch in range(self.epoch_of(before_step) + 1)
            for use in self.when(item, epoch)
            if use.step < before_step
        )

    def resume(
        self,
        step: int,
        *,
        batch_size: int | None = None,
        world_size: int | None = None,
        remainder: Remainder | None = None,
        drop_last: bool | None = None,
    ) -> TrainingRun:
        """Return the run that continues from ``step`` with another layout.

        Steps before ``step`` keep their items. The rest of the epoch is divided
        in the new way, so an item is neither skipped nor repeated because of the
        change. Layout changes recorded at or after ``step`` are forgotten, which
        is what going back to an earlier checkpoint means.

        Raises `ValueError` if a value is out of range, or if an epoch has no batch, and
        `IndexError` if ``step`` is negative.

        Args:
            step: Number of steps finished before the change.
            batch_size: New value, or ``None`` to keep the current one.
            world_size: New value, or ``None`` to keep the current one.
            remainder: New value, or ``None`` to keep the current one.
            drop_last: New value, or ``None`` to keep the current one.
        """
        old = self.layout
        layout = BatchLayout(
            old.batch_size if batch_size is None else batch_size,
            old.world_size if world_size is None else world_size,
            old.remainder if remainder is None else remainder,
            old.drop_last if drop_last is None else drop_last,
        )
        return self._resume(step, layout)

    def stream(self, rank: int = 0, start_step: int = 0) -> BatchStream:
        """Iterate over the batches of one rank, from ``start_step``, without end."""
        return BatchStream(self, rank, start_step)

    def state_dict(self, step: int) -> dict[str, Any]:
        """Return the state after ``step`` finished steps, ready for JSON.

        The state is the same on every rank. Pass the number of steps the model
        was trained on. A data loader that reads ahead is further than that.

        Raises `IndexError` if ``step`` is negative.
        """
        self._segment_at(step)
        return {
            "algo_version": ALGO_VERSION,
            "n": self._permutations.n,
            "seed": self._permutations.seed,
            "rounds": self._permutations.rounds,
            "dataset": self._dataset,
            "step": index(step),
            "segments": [
                # The epoch and offset follow from the earlier segments.
                {"start_step": segment.start_step, **asdict(segment.layout)}
                for segment in self._segments
                if segment.start_step <= step
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> TrainingRun:
        """Return the run that continues from a saved state.

        The batch size, number of ranks and policies of this run apply from the
        saved step on. Earlier steps keep the ones they were trained with. This run
        itself does not change, so use the one that is returned:

            run = run.load_state_dict(state)
            stream = run.stream(rank, start_step=state["step"])

        If only one of the two has a name for the dataset, the new run gets that name.

        Raises `ValueError` if the state belongs to another order or dataset, or is
        invalid.
        """
        saved = type(self).from_state_dict(state)
        permutations = self._permutations
        check_same(
            state,
            {
                "n": permutations.n,
                "seed": permutations.seed,
                "rounds": permutations.rounds,
            },
        )
        if saved.dataset is None:
            saved = type(self).from_state_dict({**state, "dataset": self._dataset})
        elif self._dataset not in {None, saved.dataset}:
            msg = (
                f"the state belongs to the dataset {saved.dataset!r}, "
                f"and this run to {self._dataset!r}"
            )
            raise ValueError(msg)
        return saved.resume(state["step"], **asdict(self.layout))

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> TrainingRun:
        """Rebuild a run, with all its layouts, from `state_dict`.

        Raises `ValueError` if the state has another algorithm version or is invalid.
        """
        check_state(state, _STATE_KEYS)
        check_segments(state["segments"], [field.name for field in fields(BatchLayout)])
        starts = [segment["start_step"] for segment in state["segments"]]
        if (
            not starts
            or starts[0] != 0
            or starts != sorted(set(starts))
            or state["step"] < starts[-1]
        ):
            msg = (
                "the segments must start at step 0, increase, and not pass "
                f"step {state['step']}, got {starts}"
            )
            raise ValueError(msg)
        parameters = {name: state[name] for name in ("n", "seed", "rounds", "dataset")}
        first, *later = (
            {key: value for key, value in segment.items() if key != "start_step"}
            for segment in state["segments"]
        )
        run = cls(**parameters, **first)
        for start, layout in zip(starts[1:], later, strict=True):
            run = run._resume(start, BatchLayout(**layout))
        return run

    def _resume(self, step: int, layout: BatchLayout) -> TrainingRun:
        step = index(step)
        if step < 0:
            msg = f"step must not be negative, got {step}"
            raise IndexError(msg)
        self._check_layout(layout)
        kept = tuple(s for s in self._segments if s.start_step < step)
        if not kept:
            segments: tuple[Segment, ...] = (Segment(0, 0, 0, layout),)
        elif kept[-1].layout == layout:
            segments = kept
        else:
            old = kept[-1].layout
            epoch, offset, step_in_epoch = self._find(kept[-1], step)
            # All steps of an epoch before its last one are full on every rank.
            offset += step_in_epoch * old.items_per_step
            segments = (*kept, Segment(step, epoch, offset, layout))
        run = object.__new__(TrainingRun)
        run._permutations = self._permutations
        run._dataset = self._dataset
        run._segments = segments
        return run

    def _check_layout(self, layout: BatchLayout) -> None:
        if layout.steps(self._permutations.n) == 0:
            msg = f"{self._permutations.n} items are too few for one step with {layout}"
            raise ValueError(msg)

    def _positions(self, step: int, rank: int) -> tuple[int, range]:
        """Return the epoch of a batch, and its positions there.

        Padding has positions of ``n`` and higher.
        """
        rank = index(rank)
        segment = self._segment_at(step)
        layout = segment.layout
        if not 0 <= rank < layout.world_size:
            msg = f"rank must be in [0, {layout.world_size}) at step {step}, got {rank}"
            raise IndexError(msg)
        epoch, offset, step_in_epoch = self._find(segment, step)
        items = layout.items_on_rank(self._permutations.n - offset, rank)
        start = step_in_epoch * layout.batch_size
        stop = min(start + layout.batch_size, items)
        return epoch, range(
            offset + start * layout.world_size + rank,
            offset + stop * layout.world_size + rank,
            layout.world_size,
        )

    def _segment_at(self, step: int) -> Segment:
        step = index(step)
        if step < 0:
            msg = f"step must not be negative, got {step}"
            raise IndexError(msg)
        return next(s for s in reversed(self._segments) if s.start_step <= step)

    def _find(self, segment: Segment, step: int) -> tuple[int, int, int]:
        """Return the epoch, the offset in it, and the step since that offset."""
        n = self._permutations.n
        steps = index(step) - segment.start_step
        first = segment.layout.steps(n - segment.offset)
        if steps < first:
            return segment.epoch, segment.offset, steps
        epochs, steps = divmod(steps - first, segment.layout.steps(n))
        return segment.epoch + 1 + epochs, 0, steps

    def _start_of_epoch(self, segment: Segment, epoch: int) -> tuple[int, int]:
        """Return the first step and the offset of ``epoch`` within ``segment``."""
        if epoch == segment.epoch:
            return segment.start_step, segment.offset
        n = self._permutations.n
        first = segment.layout.steps(n - segment.offset)
        full_epochs = epoch - segment.epoch - 1
        steps = first + full_epochs * segment.layout.steps(n)
        return segment.start_step + steps, 0
