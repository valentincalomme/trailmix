"""The sampler inside real PyTorch loaders."""

import json
import pickle
from itertools import islice
from typing import Any

import pytest

from trailmix import TrainingRun

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, Dataset  # noqa: E402

from trailmix.torch import LineageBatchSampler  # noqa: E402

Batch = tuple[int, ...]


class Numbers(Dataset[int]):
    def __init__(self, n: int) -> None:
        self.n = n

    def __getitem__(self, index: int) -> int:
        return index

    def __len__(self) -> int:
        return self.n


def make_run(**options: Any) -> TrainingRun:
    options = {"batch_size": 32} | options
    return TrainingRun(2003, 7, **options)


def make_loader(sampler: LineageBatchSampler, workers: int = 0) -> DataLoader[int]:
    return DataLoader(
        Numbers(sampler.run.permutations.n), batch_sampler=sampler, num_workers=workers
    )


def one_pass(loader: Any) -> list[Batch]:
    return [tuple(batch.tolist()) for batch in loader]


def expected(run: TrainingRun, start: int, stop: int, rank: int = 0) -> list[Batch]:
    return [run.batch(step, rank) for step in range(start, stop)]


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_gives_the_batches_of_the_run(workers: int) -> None:
    run = make_run()
    loader = make_loader(LineageBatchSampler(run), workers)
    batches = []
    for epoch in range(3):
        assert len(loader) == 63
        batches += one_pass(loader)
        assert sorted(i for b in batches[63 * epoch :] for i in b) == list(range(2003))
    assert batches == expected(run, 0, 3 * 63)


def test_persistent_workers_continue_with_the_next_epoch() -> None:
    run = make_run()
    loader = DataLoader(
        Numbers(2003),
        batch_sampler=LineageBatchSampler(run),
        num_workers=2,
        persistent_workers=True,
    )
    assert one_pass(loader) + one_pass(loader) == expected(run, 0, 126)


@pytest.mark.parametrize("remainder", ["pad", "drop"])
def test_every_rank_gets_its_own_batches(remainder: Any) -> None:
    run = make_run(world_size=4, remainder=remainder)
    passes = [one_pass(make_loader(LineageBatchSampler(run, r))) for r in range(4)]
    for step, batches in enumerate(zip(*passes, strict=True)):
        assert run.locate(step).batches == batches


def test_the_default_layout_divides_like_distributed_sampler() -> None:
    from torch.utils.data.distributed import DistributedSampler

    run = make_run(world_size=4)
    order = [run.permutations.at(0, i) for i in range(2003)]
    for rank in range(4):
        sampler: Any = DistributedSampler(
            Numbers(2003), num_replicas=4, rank=rank, shuffle=False
        )
        loader = DataLoader(Numbers(2003), batch_size=32, sampler=sampler)
        theirs = [tuple(order[i] for i in batch) for batch in one_pass(loader)]
        assert one_pass(make_loader(LineageBatchSampler(run, rank))) == theirs


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("trained", [0, 5, 62, 63, 64, 100])
def test_resuming_from_the_trained_step(workers: int, trained: int) -> None:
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


def test_the_loader_reads_ahead_of_training() -> None:
    # This is why the step to save has to come from the training loop.
    sampler = LineageBatchSampler(make_run(batch_size=500))
    batches = iter(make_loader(sampler, workers=2))
    next(batches)
    assert sampler.step == 5  # All five batches of the epoch were asked for.


def test_resuming_on_another_number_of_ranks() -> None:
    old = make_run(world_size=2)
    new = LineageBatchSampler(make_run(batch_size=16, world_size=3), rank=2)
    new.load_state_dict(old.state_dict(step=10))
    assert len(new) == -(-(2003 - 640) // 48)
    assert one_pass(make_loader(new))[0] == new.run.batch(10, rank=2)
    assert [new.run.locate(s) for s in range(10)] == [old.locate(s) for s in range(10)]


def test_stopping_early_must_be_confirmed() -> None:
    run = make_run()
    sampler = LineageBatchSampler(run)
    loader = make_loader(sampler)
    list(islice(loader, 5))
    with pytest.raises(RuntimeError, match="start_from"):
        next(iter(loader))
    sampler.start_from(5)
    assert one_pass(loader) == expected(run, 5, 63)


def test_unused_passes_do_no_harm() -> None:
    run = make_run()
    sampler = LineageBatchSampler(run)
    iter(sampler)
    assert list(map(tuple, sampler)) == expected(run, 0, 63)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("stop", [1, 7, 63, 70])
def test_stateful_data_loader_counts_by_itself(workers: int, stop: int) -> None:
    stateful = pytest.importorskip("torchdata.stateful_dataloader")

    def make() -> tuple[Any, LineageBatchSampler]:
        sampler = LineageBatchSampler(make_run())
        dataset = Numbers(2003)
        loader = stateful.StatefulDataLoader(
            dataset, batch_sampler=sampler, num_workers=workers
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
    assert len(received) in (126, 189)


def test_uneven_ranks_can_get_an_empty_batch() -> None:
    run = TrainingRun(9, 7, batch_size=2, world_size=4, remainder="uneven")
    sampler = LineageBatchSampler(run, rank=3)
    loader = DataLoader(Numbers(9), batch_sampler=sampler, collate_fn=tuple)
    assert list(loader) == expected(run, 0, 2, rank=3)
    assert run.batch(1, rank=3) == ()


def test_rejects_a_missing_or_impossible_rank() -> None:
    run = make_run(world_size=2)
    with pytest.raises(ValueError, match="rank is required"):
        LineageBatchSampler(run)
    with pytest.raises(ValueError, match="rank"):
        LineageBatchSampler(run, rank=2)


def test_rejects_the_state_of_another_dataset() -> None:
    sampler = LineageBatchSampler(make_run())
    with pytest.raises(ValueError, match="n="):
        sampler.load_state_dict(TrainingRun(2004, 7, batch_size=32).state_dict(3))
    assert sampler.step == 0
