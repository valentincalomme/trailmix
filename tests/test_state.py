"""A saved state continues the same order, or is refused."""

import json
import pickle
from itertools import islice
from typing import Any

import pytest

from trailmix import (
    ALGO_VERSION,
    EpochPermutations,
    ItemStream,
    TrainingRun,
)


def make_run(**options: Any) -> TrainingRun:
    """Return a run with 2 ranks and 13 steps in an epoch, unless told otherwise."""
    defaults: dict[str, Any] = {"batch_size": 4, "world_size": 2}
    return TrainingRun(100, 7, **defaults | options)


@pytest.fixture(params=["items", "run"])
def saved(
    request: pytest.FixtureRequest,
) -> tuple[ItemStream | TrainingRun, dict[str, Any]]:
    """Return each of the two things that load a state, with a state that fits."""
    if request.param == "items":
        items = EpochPermutations(100, 7).stream()
        return items, items.state_dict()
    return make_run(), make_run().state_dict(step=0)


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
        restored = (
            make_run().load_state_dict(state).stream(rank=1, start_step=state["step"])
        )
        with subtests.test("place"):
            assert restored.step == stop
            assert restored.run == stream.run
        with subtests.test("batches"):
            after = list(islice(restored, 60 - stop))
            assert before + after == list(islice(make_run().stream(rank=1), 60))

    def test_continues_with_the_next_item(self) -> None:
        permutations = EpochPermutations(10, seed=5)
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
        new = make_run(batch_size=3, world_size=4).load_state_dict(old.state_dict(5))
        with subtests.test("the next batch has the new layout"):
            expected = old.resume(5, batch_size=3, world_size=4).batch(5, rank=3)
            assert new.batch(5, rank=3) == expected
        again = make_run().load_state_dict(new.state_dict(6))
        for name, run, starts in [
            ("after a change", new, [0, 5]),
            ("after the next checkpoint", again, [0, 5, 6]),
        ]:
            with subtests.test(name):
                assert [segment.start_step for segment in run.segments] == starts
                for step in range(5):
                    assert run.locate(step) == old.locate(step), f"{step=}"


class TestNameOfTheDataset:
    """Another dataset can have the same size, and a state can't see the difference."""

    @pytest.mark.parametrize(
        ("saved_name", "name", "result"),
        [
            pytest.param("a", "a", "a", id="the same"),
            pytest.param("a", None, "a", id="only in the state"),
            pytest.param(None, "a", "a", id="only in the run"),
            pytest.param(None, None, None, id="none"),
        ],
    )
    def test_is_kept(
        self, saved_name: str | None, name: str | None, result: str | None
    ) -> None:
        """People can start to use names in the middle of a run."""
        state = json.loads(json.dumps(make_run(dataset=saved_name).state_dict(5)))
        assert TrainingRun.from_state_dict(state).dataset == saved_name
        run = make_run(dataset=name, batch_size=8).load_state_dict(state)
        assert run.dataset == result
        assert run.resume(9, batch_size=2).dataset == result

    def test_has_to_be_the_same(self) -> None:
        with pytest.raises(ValueError, match="the dataset 'a', and this run to 'b'"):
            make_run(dataset="b").load_state_dict(make_run(dataset="a").state_dict(5))

    def test_has_to_be_text(self) -> None:
        """Anything else may not fit in JSON, or come back as something else."""
        with pytest.raises(TypeError, match="dataset must be a name or None, got 3"):
            make_run(dataset=3)
        with pytest.raises(ValueError, match="text or null as dataset, got 3"):
            TrainingRun.from_state_dict(make_run().state_dict(5) | {"dataset": 3})

    def test_does_not_change_the_order(self) -> None:
        named, other = make_run(dataset="a"), make_run()
        assert named.locate(20) == other.locate(20)
        assert named != other, "they are about different records"
        assert "dataset='a'" in repr(named)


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
        self,
        saved: tuple[ItemStream | TrainingRun, dict[str, Any]],
        version: int | None,
    ) -> None:
        target, state = saved
        with pytest.raises(ValueError, match="gives a different order"):
            target.load_state_dict({**state, "algo_version": version})

    @pytest.mark.parametrize(
        ("name", "value"), [("n", 101), ("seed", 8), ("rounds", 10)]
    )
    def test_from_another_order(
        self,
        saved: tuple[ItemStream | TrainingRun, dict[str, Any]],
        name: str,
        value: int,
    ) -> None:
        target, state = saved
        with pytest.raises(ValueError, match=f"the state has {name}={value}, expected"):
            target.load_state_dict({**state, name: value})

    def test_from_the_other_kind(self) -> None:
        """One counts items and the other batches, so the steps mean something else."""
        items, run = EpochPermutations(100, 7).stream(), make_run()
        with pytest.raises(ValueError, match="must have the keys"):
            items.load_state_dict(run.state_dict(step=0))
        with pytest.raises(ValueError, match="must have the keys"):
            run.load_state_dict(items.state_dict())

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
        self,
        saved: tuple[ItemStream | TrainingRun, dict[str, Any]],
        name: str,
        value: Any,
    ) -> None:
        """8.0 is equal to 8, so a comparison alone would let it through."""
        target, state = saved
        if name == "step" and isinstance(target, ItemStream):
            name = "items_done"
        with pytest.raises(ValueError, match=f"must have an integer as {name}"):
            target.load_state_dict({**state, name: value})

    def test_without_changing_the_stream(self) -> None:
        """Someone can catch the error, and go on where they were."""
        stream = EpochPermutations(100, 7).stream(start_item=3)
        before = stream.state_dict()
        with pytest.raises(ValueError, match="seed"):
            stream.load_state_dict({**before, "items_done": 9, "seed": 8})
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
