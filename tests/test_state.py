import json
import pickle
from itertools import islice
from typing import Any

import pytest

from trailmix import ALGO_VERSION, PermutationStream, TrainingRun


def make_run(**options: Any) -> TrainingRun:
    options = {"batch_size": 4, "world_size": 2} | options
    return TrainingRun(100, 7, **options)


@pytest.mark.parametrize("stop", [0, 1, 12, 13, 14, 40])
def test_batches_continue_after_a_restart(stop: int) -> None:
    uninterrupted = list(islice(make_run().stream(rank=1), 60))
    stream = make_run().stream(rank=1)
    before = list(islice(stream, stop))
    state = json.loads(json.dumps(stream.state_dict()))
    restored = make_run().stream(rank=1).load_state_dict(state)
    assert restored.step == stop
    assert restored.run == stream.run
    assert before + list(islice(restored, 60 - stop)) == uninterrupted


def test_loading_into_another_layout_keeps_the_history() -> None:
    old = make_run()
    new = make_run(batch_size=3, world_size=4).stream(rank=3)
    new.load_state_dict(old.state_dict(step=5))
    assert [s.start_step for s in new.run.segments] == [0, 5]
    assert all(new.run.locate(step) == old.locate(step) for step in range(5))
    assert next(new) == old.resume(5, batch_size=3, world_size=4).batch(5, rank=3)

    # The history survives the next checkpoint too.
    again = make_run().stream().load_state_dict(new.state_dict())
    assert [s.start_step for s in again.run.segments] == [0, 5, 6]
    assert all(again.run.locate(step) == old.locate(step) for step in range(5))


def test_state_does_not_depend_on_the_rank() -> None:
    states = [make_run().stream(rank, start_step=9).state_dict() for rank in (0, 1)]
    assert states[0] == states[1]


@pytest.mark.parametrize("num_workers", [1, 2, 3, 8])
def test_workers_do_not_change_the_batches(num_workers: int) -> None:
    stream = make_run().stream(rank=1, start_step=5)
    workers = [stream.for_worker(w, num_workers) for w in range(num_workers)]
    received = [next(workers[i % num_workers]) for i in range(40)]
    assert received == list(islice(stream, 40))


def test_items_continue_after_a_restart() -> None:
    permutations = PermutationStream(10, seed=5)
    stream = permutations.stream()
    before = list(islice(stream, 13))
    state = json.loads(json.dumps(stream.state_dict()))
    after = islice(permutations.stream().load_state_dict(state), 20)
    assert before + list(after) == list(islice(permutations.stream(), 33))


@pytest.mark.parametrize("version", [ALGO_VERSION + 1, None])
def test_rejects_another_algorithm_version(version: Any) -> None:
    items = PermutationStream(100, 7).stream()
    batches = make_run().stream()
    for stream in (items, batches):
        with pytest.raises(ValueError, match="algo_version"):
            stream.load_state_dict({**stream.state_dict(), "algo_version": version})


@pytest.mark.parametrize(("name", "value"), [("n", 101), ("seed", 8), ("rounds", 10)])
def test_rejects_the_state_of_another_order(name: str, value: int) -> None:
    items = PermutationStream(100, 7).stream()
    batches = make_run().stream()
    for stream in (items, batches):
        with pytest.raises(ValueError, match=name):
            stream.load_state_dict({**stream.state_dict(), name: value})


def test_item_and_batch_states_cannot_be_mixed_up() -> None:
    items = PermutationStream(100, 7).stream()
    batches = make_run().stream()
    with pytest.raises(ValueError, match="keys"):
        items.load_state_dict(batches.state_dict())
    with pytest.raises(ValueError, match="keys"):
        batches.load_state_dict(items.state_dict())


@pytest.mark.parametrize("starts", [[], [1], [0, 5, 5], [0, 5, 3], [0, 11]])
def test_rejects_segments_that_do_not_fit(starts: list[int]) -> None:
    state = make_run().state_dict(step=10)
    segment = state["segments"][0]
    state["segments"] = [{**segment, "start_step": start} for start in starts]
    with pytest.raises(ValueError, match="segments"):
        TrainingRun.from_state_dict(state)


def test_a_failed_load_leaves_the_stream_unchanged() -> None:
    stream = make_run().stream(start_step=3)
    before = stream.state_dict()
    with pytest.raises(ValueError):
        stream.load_state_dict({**before, "step": 9, "seed": 8})
    assert stream.state_dict() == before


def test_stream_rejects_a_rank_or_start_outside_its_layout() -> None:
    run = make_run().resume(5, world_size=1)
    with pytest.raises(ValueError, match="rank"):
        run.stream(rank=1)
    with pytest.raises(ValueError, match="start_step"):
        run.stream()
    with pytest.raises(ValueError, match="worker"):
        run.stream(start_step=5).for_worker(2, 2)


def test_runs_and_streams_can_be_pickled() -> None:
    run = make_run().resume(5, world_size=1)
    stream = run.stream(start_step=6)
    run_copy, stream_copy = pickle.loads(pickle.dumps((run, stream)))
    assert run_copy == run
    assert list(islice(stream_copy, 30)) == list(islice(stream, 30))
