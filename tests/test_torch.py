"""The sampler inside real PyTorch loaders."""

import json
import pickle
from collections.abc import Iterable
from itertools import islice
from typing import Any

import pytest

from trailmix import TrainingRun

pytest.importorskip("torch")

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from trailmix.torch import LineageBatchSampler

N = 2003
STEPS = 63
"""Steps in an epoch with batches of 32. The last batch is not full."""

Batch = tuple[int, ...]


class Numbers(Dataset[int]):
    """A dataset in which every item is its own index."""

    def __init__(self, n: int = N) -> None:
        """Hold the numbers below ``n``."""
        self.n = n

    def __getitem__(self, index: int) -> int:
        """Return the index."""
        return index

    def __len__(self) -> int:
        """Return how many numbers there are."""
        return self.n


def make_run(**options: Any) -> TrainingRun:
    """Return a run with batches of 32 on one rank, unless told otherwise."""
    defaults: dict[str, Any] = {"batch_size": 32}
    return TrainingRun(N, 7, **defaults | options)


def make_loader(sampler: LineageBatchSampler, workers: int = 0) -> DataLoader[int]:
    """Return a loader that gives the numbers of each batch."""
    return DataLoader(Numbers(), batch_sampler=sampler, num_workers=workers)


def one_pass(loader: Iterable[torch.Tensor]) -> list[Batch]:
    """Return all batches that a loader gives before it stops."""
    return [tuple(batch.tolist()) for batch in loader]


def expected(run: TrainingRun, start: int, stop: int, rank: int = 0) -> list[Batch]:
    """Return the batches that lineage reports for these steps."""
    return [run.batch(step, rank) for step in range(start, stop)]


class TestPasses:
    """Each pass over the loader is one epoch, and lineage knows what is in it."""

    @pytest.mark.parametrize("workers", [0, 2])
    def test_give_the_batches_of_the_run(self, workers: int) -> None:
        run = make_run()
        loader = make_loader(LineageBatchSampler(run), workers)
        batches = []
        for epoch in range(3):
            assert len(loader) == STEPS
            batches += one_pass(loader)
            items = [item for batch in batches[STEPS * epoch :] for item in batch]
            assert sorted(items) == list(range(N)), f"{epoch=}"
        assert batches == expected(run, 0, 3 * STEPS)

    def test_continue_with_the_next_epoch_in_workers_that_stay(self) -> None:
        """Those keep their copy of the dataset, and no `set_epoch` reaches them."""
        run = make_run()
        loader = DataLoader(
            Numbers(),
            batch_sampler=LineageBatchSampler(run),
            num_workers=2,
            persistent_workers=True,
        )
        assert one_pass(loader) + one_pass(loader) == expected(run, 0, 2 * STEPS)

    def test_do_no_harm_when_they_are_not_used(self) -> None:
        """Loaders make some that they never ask for a batch."""
        run = make_run()
        sampler = LineageBatchSampler(run)
        iter(sampler)
        assert list(map(tuple, sampler)) == expected(run, 0, STEPS)


class TestRanks:
    """Each process gets its own part of every step."""

    @pytest.mark.parametrize("remainder", ["pad", "drop"])
    def test_get_their_own_batches(self, remainder: str) -> None:
        run = make_run(world_size=4, remainder=remainder)
        passes = [
            one_pass(make_loader(LineageBatchSampler(run, rank))) for rank in range(4)
        ]
        for step, batches in enumerate(zip(*passes, strict=True)):
            assert run.locate(step).batches == batches, f"{step=}"

    @pytest.mark.parametrize("rank", range(4))
    def test_are_divided_as_by_distributed_sampler(self, rank: int) -> None:
        """People who switch from it get the same division that they had."""
        run = make_run(world_size=4)
        order = [run.permutations.at(0, i) for i in range(N)]
        sampler = DistributedSampler(
            Numbers(), num_replicas=4, rank=rank, shuffle=False
        )
        loader = DataLoader(Numbers(), batch_size=32, sampler=sampler)
        theirs = [tuple(order[i] for i in batch) for batch in one_pass(loader)]
        assert one_pass(make_loader(LineageBatchSampler(run, rank))) == theirs

    def test_can_be_left_with_an_empty_batch(self) -> None:
        """That is what "uneven" means, so the loader has to accept it."""
        run = TrainingRun(9, 7, batch_size=2, world_size=4, remainder="uneven")
        sampler = LineageBatchSampler(run, rank=3)
        loader = DataLoader(Numbers(9), batch_sampler=sampler, collate_fn=tuple)
        assert list(loader) == expected(run, 0, 2, rank=3)
        assert run.batch(1, rank=3) == ()

    def test_have_to_be_named_and_exist(self) -> None:
        """Without a name, every process would train on the batches of rank 0."""
        run = make_run(world_size=2)
        with pytest.raises(ValueError, match="rank is required"):
            LineageBatchSampler(run)
        with pytest.raises(ValueError, match=r"rank must be in \[0, 2\)"):
            LineageBatchSampler(run, rank=2)


class TestResuming:
    """The step to save comes from the training loop, and the sampler goes on there."""

    @pytest.mark.parametrize("workers", [0, 2])
    @pytest.mark.parametrize("trained", [0, 5, 62, 63, 64, 100])
    def test_continues_after_the_trained_step(self, workers: int, trained: int) -> None:
        run = make_run()
        sampler = LineageBatchSampler(run)
        loader = make_loader(sampler, workers)
        step = 0
        while step < trained:
            for _ in loader:
                step += 1
                if step == trained:
                    break
        state = json.loads(json.dumps(sampler.run.state_dict(step)))

        restored = LineageBatchSampler(make_run())
        restored.load_state_dict(state)
        loader = make_loader(restored, workers)
        batches = one_pass(loader) + one_pass(loader)
        assert batches == expected(run, trained, trained + len(batches))
        assert run.epoch_of(trained + len(batches)) == run.epoch_of(trained) + 2

    def test_cannot_use_the_step_of_the_sampler(self) -> None:
        """The workers ask for batches long before the model gets them."""
        sampler = LineageBatchSampler(make_run(batch_size=500))
        batches = iter(make_loader(sampler, workers=2))
        next(batches)
        assert sampler.step == 5, "the loader has not asked for the whole epoch yet"

    def test_works_on_another_number_of_ranks(self, subtests: pytest.Subtests) -> None:
        old = make_run(world_size=2)
        sampler = LineageBatchSampler(make_run(batch_size=16, world_size=3), rank=2)
        sampler.load_state_dict(old.state_dict(step=10))
        with subtests.test("the rest of the epoch is divided again"):
            left = N - 10 * 2 * 32
            assert len(sampler) == -(-left // (3 * 16))
            first = one_pass(make_loader(sampler))[0]
            assert first == sampler.run.batch(10, rank=2)
        with subtests.test("lineage keeps the earlier steps"):
            for step in range(10):
                assert sampler.run.locate(step) == old.locate(step), f"{step=}"

    def test_after_an_early_stop_needs_the_step(self) -> None:
        """The sampler can't know how many of its batches were trained on."""
        run = make_run()
        sampler = LineageBatchSampler(run)
        loader = make_loader(sampler)
        list(islice(loader, 5))
        with pytest.raises(RuntimeError, match="start_from"):
            next(iter(loader))
        sampler.start_from(5)
        assert one_pass(loader) == expected(run, 5, STEPS)

    def test_refuses_the_state_of_another_dataset(self) -> None:
        sampler = LineageBatchSampler(make_run())
        other = TrainingRun(N + 1, 7, batch_size=32)
        with pytest.raises(ValueError, match="the state has n=2004, expected 2003"):
            sampler.load_state_dict(other.state_dict(3))
        assert sampler.step == 0


class TestSetEpoch:
    """Training libraries call it before each epoch, also when that isn't needed."""

    def test_moves_a_new_sampler_to_a_later_epoch(self) -> None:
        run = make_run()
        sampler = LineageBatchSampler(run)
        sampler.set_epoch(2)
        assert one_pass(make_loader(sampler)) == expected(run, 2 * STEPS, 3 * STEPS)

    def test_changes_nothing_when_called_in_every_epoch(self) -> None:
        run = make_run()
        sampler = LineageBatchSampler(run)
        loader = make_loader(sampler)
        batches = []
        for epoch in range(3):
            sampler.set_epoch(epoch)
            batches += one_pass(loader)
        assert batches == expected(run, 0, 3 * STEPS)

    @pytest.mark.parametrize("epoch", [0, 1])
    def test_never_goes_back_after_loading_a_state(self, epoch: int) -> None:
        """Accelerate counts epochs from 0 in every process, whatever was loaded."""
        run = make_run().resume(70, batch_size=16)
        sampler = LineageBatchSampler(make_run(batch_size=16))
        sampler.load_state_dict(run.state_dict(step=70))
        sampler.set_epoch(epoch)
        stop = run.end_of_epoch(70)
        assert one_pass(make_loader(sampler)) == expected(run, 70, stop)

    def test_finds_an_epoch_after_a_change_of_layout(self) -> None:
        run = make_run().resume(70, batch_size=16)
        sampler = LineageBatchSampler(make_run(batch_size=16))
        sampler.load_state_dict(run.state_dict(step=70))
        sampler.set_epoch(2)
        assert sampler.step == run.end_of_epoch(70)

    def test_is_also_found_on_the_inner_sampler(self) -> None:
        """Accelerate 1.0 doesn't look for it on the batch sampler itself."""
        sampler = LineageBatchSampler(make_run())
        sampler.sampler.set_epoch(1)
        assert sampler.step == STEPS

    def test_does_not_hide_a_pass_that_stopped_early(self) -> None:
        """Otherwise, the steps that were left out would shift the count."""
        sampler = LineageBatchSampler(make_run())
        loader = make_loader(sampler)
        list(islice(loader, 5))
        sampler.set_epoch(1)
        with pytest.raises(RuntimeError, match="start_from"):
            next(iter(loader))


def test_printing_a_sampler_shows_where_it_is() -> None:
    run = make_run(world_size=2)
    sampler = LineageBatchSampler(run, rank=1, start_step=5)
    assert repr(sampler) == f"LineageBatchSampler({run}, rank=1, step=5)"


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("stop", [1, 7, 63, 70])
def test_a_stateful_loader_counts_by_itself(workers: int, stop: int) -> None:
    """It saves the state of a pass, and knows which batches it has delivered."""
    stateful = pytest.importorskip("torchdata.stateful_dataloader")

    def make() -> tuple[Any, LineageBatchSampler]:
        sampler = LineageBatchSampler(make_run())
        loader = stateful.StatefulDataLoader(
            Numbers(), batch_sampler=sampler, num_workers=workers
        )
        return loader, sampler

    run = make_run()
    loader, _ = make()
    received: list[Batch] = []
    while len(received) < stop:
        for batch in loader:
            received.append(tuple(batch.tolist()))
            if len(received) == stop:
                state = pickle.loads(pickle.dumps(loader.state_dict()))
                break

    restored, sampler = make()
    restored.load_state_dict(state)
    received += one_pass(restored)
    assert received == expected(run, 0, len(received))
    assert sampler.step == len(received)
    received += one_pass(restored)
    assert received == expected(run, 0, len(received))
    assert len(received) % STEPS == 0, "the last pass stopped within an epoch"
