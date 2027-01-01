"""A saved state continues the same order, or is refused."""

import json
import pickle
from itertools import islice
from typing import Any

import pytest

from trailmix import (
    ALGO_VERSION,
    BatchStream,
    IndexStream,
    PermutationStream,
    TrainingRun,
)


def make_run(**options: Any) -> TrainingRun:
    """Return a run with 2 ranks and 13 steps in an epoch, unless told otherwise."""
    defaults: dict[str, Any] = {"batch_size": 4, "world_size": 2}
    return TrainingRun(100, 7, **defaults | options)


@pytest.fixture(params=["items", "batches"])
def stream(request: pytest.FixtureRequest) -> IndexStream | BatchStream:
    """Return a stream of each kind, because both can be saved."""
    if request.param == "items":
        return PermutationStream(100, 7).stream()
    return make_run().stream()


class TestRestart:
    """After a restart, training goes on as if nothing happened."""

    @pytest.mark.parametrize("stop", [0, 1, 12, 13, 14, 40])
    def test_continues_with_the_next_batch(
        self, stop: int, subtests: pytest.Subtests
    ) -> None:
        """The stops are around the end of an epoch, which is after step 13."""
        stream = make_run().stream(rank=1)
        before = list(islice(stream, stop))
        state = json.loads(json.dumps(stream.state_dict()))
        restored = make_run().stream(rank=1).load_state_dict(state)
        with subtests.test("place"):
            assert restored.step == stop
            assert restored.run == stream.run
        with subtests.test("batches"):
            after = list(islice(restored, 60 - stop))
            assert before + after == list(islice(make_run().stream(rank=1), 60))

    def test_continues_with_the_next_item(self) -> None:
        permutations = PermutationStream(10, seed=5)
        stream = permutations.stream()
        before = list(islice(stream, 13))
        state = json.loads(json.dumps(stream.state_dict()))
        after = islice(permutations.stream().load_state_dict(state), 20)
        assert before + list(after) == list(islice(permutations.stream(), 33))

    def test_needs_the_state_of_only_one_rank(self) -> None:
        """So a checkpoint also works with another number of ranks."""
        one, other = (make_run().stream(rank, start_step=9) for rank in (0, 1))
        assert one.state_dict() == other.state_dict()

    def test_with_another_layout_keeps_the_history(
        self, subtests: pytest.Subtests
    ) -> None:
        """Lineage has to stay right for the steps before the change."""
        old = make_run()
        new = make_run(batch_size=3, world_size=4).stream(rank=3)
        new.load_state_dict(old.state_dict(step=5))
        again = make_run().stream()
        with subtests.test("the next batch has the new layout"):
            expected = old.resume(5, batch_size=3, world_size=4).batch(5, rank=3)
            assert next(new) == expected
        again.load_state_dict(new.state_dict())
        for name, run, starts in [
            ("after a change", new.run, [0, 5]),
            ("after the next checkpoint", again.run, [0, 5, 6]),
        ]:
            with subtests.test(name):
                assert [segment.start_step for segment in run.segments] == starts
                for step in range(5):
                    assert run.locate(step) == old.locate(step), f"{step=}"


class TestCopies:
    """Loaders send streams to other processes, and divide the work over them."""

    @pytest.mark.parametrize("num_workers", [1, 2, 3, 8])
    def test_in_workers_give_the_batches_in_turn(self, num_workers: int) -> None:
        """The number of workers is about speed, so it must not change the training."""
        stream = make_run().stream(rank=1, start_step=5)
        workers = [stream.for_worker(w, num_workers) for w in range(num_workers)]
        received = [next(workers[i % num_workers]) for i in range(40)]
        assert received == list(islice(stream, 40))

    def test_that_are_pickled_continue_at_the_same_place(self) -> None:
        run = make_run().resume(5, world_size=1)
        stream = run.stream(start_step=6)
        run_copy, stream_copy = pickle.loads(pickle.dumps((run, stream)))
        assert run_copy == run
        assert list(islice(stream_copy, 30)) == list(islice(stream, 30))


class TestRefused:
    """A state that doesn't fit would continue with another order, unnoticed."""

    @pytest.mark.parametrize(
        "version",
        [pytest.param(ALGO_VERSION + 1, id="newer"), pytest.param(None, id="missing")],
    )
    def test_from_another_algorithm(
        self, stream: IndexStream | BatchStream, version: int | None
    ) -> None:
        with pytest.raises(ValueError, match="gives a different order"):
            stream.load_state_dict({**stream.state_dict(), "algo_version": version})

    @pytest.mark.parametrize(
        ("name", "value"), [("n", 101), ("seed", 8), ("rounds", 10)]
    )
    def test_from_another_order(
        self, stream: IndexStream | BatchStream, name: str, value: int
    ) -> None:
        with pytest.raises(ValueError, match=f"the state has {name}={value}, expected"):
            stream.load_state_dict({**stream.state_dict(), name: value})

    def test_from_the_other_kind_of_stream(self) -> None:
        """One counts items and the other batches, so the steps mean something else."""
        items, batches = PermutationStream(100, 7).stream(), make_run().stream()
        with pytest.raises(ValueError, match="must have the keys"):
            items.load_state_dict(batches.state_dict())
        with pytest.raises(ValueError, match="must have the keys"):
            batches.load_state_dict(items.state_dict())

    @pytest.mark.parametrize(
        "starts",
        [
            pytest.param([], id="none"),
            pytest.param([1], id="not from the start"),
            pytest.param([0, 5, 5], id="twice at the same step"),
            pytest.param([0, 5, 3], id="in the wrong order"),
            pytest.param([0, 11], id="after the saved step"),
        ],
    )
    def test_with_layouts_that_cannot_follow_each_other(
        self, starts: list[int]
    ) -> None:
        state = make_run().state_dict(step=10)
        [segment] = state["segments"]
        state["segments"] = [{**segment, "start_step": start} for start in starts]
        with pytest.raises(ValueError, match="the segments must start at step 0"):
            TrainingRun.from_state_dict(state)

    @pytest.mark.parametrize(
        ("damage", "message"),
        [
            pytest.param({"remainder": None}, "must have the keys", id="no policy"),
            pytest.param({"drop_last": None}, "must have the keys", id="no drop_last"),
            pytest.param({"batch_size": None}, "must have the keys", id="no size"),
            pytest.param({"start_step": None}, "must have the keys", id="no start"),
            pytest.param({"color": 1}, "must have the keys", id="unknown key"),
            pytest.param({"batch_size": 4.0}, "integer as batch_size", id="not whole"),
            pytest.param({"world_size": True}, "integer as world_size", id="a bool"),
            pytest.param({"start_step": "0"}, "integer as start_step", id="text"),
            pytest.param({"drop_last": "no"}, "true or false", id="text for a bool"),
            pytest.param({"remainder": "wrap"}, "remainder must be", id="other policy"),
        ],
    )
    def test_with_a_damaged_segment(self, damage: dict[str, Any], message: str) -> None:
        """A default in its place could make lineage wrong. None removes the key."""
        state = make_run().state_dict(step=10)
        segment = state["segments"][0] | damage
        state["segments"] = [{k: v for k, v in segment.items() if v is not None}]
        with pytest.raises(ValueError, match=message):
            TrainingRun.from_state_dict(state)

    @pytest.mark.parametrize("segments", [None, 3, [None], "ab"])
    def test_without_a_list_of_segments(self, segments: Any) -> None:
        state = make_run().state_dict(step=10) | {"segments": segments}
        with pytest.raises(ValueError, match="of the state must be a"):
            TrainingRun.from_state_dict(state)

    @pytest.mark.parametrize("name", ["n", "seed", "rounds", "step"])
    @pytest.mark.parametrize("value", [8.0, 3.5, "8", None, True])
    def test_with_anything_but_an_integer(
        self, stream: IndexStream | BatchStream, name: str, value: Any
    ) -> None:
        """8.0 is equal to 8, so a comparison alone would let it through."""
        with pytest.raises(ValueError, match=f"must have an integer as {name}"):
            stream.load_state_dict({**stream.state_dict(), name: value})

    def test_without_changing_the_stream(self) -> None:
        """Someone can catch the error, and go on where they were."""
        stream = make_run().stream(start_step=3)
        before = stream.state_dict()
        with pytest.raises(ValueError, match="seed"):
            stream.load_state_dict({**before, "step": 9, "seed": 8})
        assert stream.state_dict() == before


def test_a_stream_has_to_fit_its_layout(subtests: pytest.Subtests) -> None:
    run = make_run().resume(5, world_size=1)
    with (
        subtests.test("rank"),
        pytest.raises(ValueError, match=r"rank must be in \[0, 1\)"),
    ):
        run.stream(rank=1)
    with (
        subtests.test("start before the layout"),
        pytest.raises(ValueError, match="start_step must be at least 5"),
    ):
        run.stream()
    with (
        subtests.test("worker"),
        pytest.raises(ValueError, match=r"worker must be in \[0, 2\)"),
    ):
        run.stream(start_step=5).for_worker(2, 2)
