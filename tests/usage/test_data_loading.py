"""Examples for the guides on ranks and loading data."""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice

# --8<-- [start:imports]
from trailmix import BatchLayout, TrainingRun

# --8<-- [end:imports]


def test_one_stream_per_rank() -> None:
    # --8<-- [start:ranks]
    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    streams = [run.stream(rank) for rank in range(2)]

    assert next(streams[0]) == run.locate(step=0).batches[0]
    assert next(streams[1]) == run.locate(step=0).batches[1]
    # --8<-- [end:ranks]


def test_steps_per_epoch() -> None:
    # --8<-- [start:epoch_length]
    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    assert run.layout.steps(1000) == 125
    # --8<-- [end:epoch_length]


def test_remainder_policies() -> None:
    # --8<-- [start:remainder]
    pad = TrainingRun(n=10, seed=42, batch_size=2, world_size=4)
    assert pad.locate(step=0).batches == ((1, 4), (7, 9), (5, 2), (6, 8))
    assert pad.locate(step=1).batches == ((3,), (0,), (1,), (7,))

    uneven = TrainingRun(n=10, seed=42, batch_size=2, world_size=4, remainder="uneven")
    assert uneven.locate(step=1).batches == ((3,), (0,), (), ())

    drop = TrainingRun(n=10, seed=42, batch_size=2, world_size=4, remainder="drop")
    assert drop.locate(step=1).epoch == 1
    # --8<-- [end:remainder]


def test_drop_last() -> None:
    # --8<-- [start:drop_last]
    layout = BatchLayout(batch_size=4)
    assert layout.steps(10) == 3  # Batches of 4, 4 and 2.

    layout = BatchLayout(batch_size=4, drop_last=True)
    assert layout.steps(10) == 2  # Batches of 4 and 4.
    # --8<-- [end:drop_last]


def test_loader_workers() -> None:
    # --8<-- [start:workers]
    run = TrainingRun(n=1000, seed=42, batch_size=4)
    stream = run.stream()

    first_worker = stream.for_worker(0, num_workers=2)
    second_worker = stream.for_worker(1, num_workers=2)

    assert next(first_worker) == run.batch(step=0, rank=0)
    assert next(second_worker) == run.batch(step=1, rank=0)
    assert next(first_worker) == run.batch(step=2, rank=0)
    # --8<-- [end:workers]


def test_read_batches_ahead_in_threads() -> None:
    dataset = [f"document {i}" for i in range(1000)]
    trained_on: list[list[str]] = []
    train = trained_on.append

    # --8<-- [start:threads]
    run = TrainingRun(n=len(dataset), seed=42, batch_size=4)

    def load(step: int) -> list[str]:
        return [dataset[item] for item in run.batch(step, rank=0)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, 96, 8):
            for batch in pool.map(load, range(start, start + 8)):
                train(batch)
    # --8<-- [end:threads]

    assert trained_on == [load(step) for step in range(96)]


def test_a_stream_of_single_items() -> None:
    # --8<-- [start:single_items]
    run = TrainingRun(n=1000, seed=42, batch_size=4)

    items = run.permutations.stream()

    assert tuple(islice(items, 4)) == run.batch(step=0, rank=0)
    # --8<-- [end:single_items]
