"""Which items a step used, and which steps used an item.

`tests/properties/test_lineage.py` compares these lookups with a log, for any layout.
"""

import json
from collections import Counter
from itertools import islice
from typing import Any

import pytest

from trailmix import EpochPermutations, ItemUse, TrainingRun


class TestRemainder:
    """Ten items on four ranks don't divide equally, and the policy says what then."""

    @pytest.mark.parametrize(
        ("options", "sizes"),
        [
            pytest.param(
                {"remainder": "pad"}, [[2, 2, 2, 2], [1, 1, 1, 1]], id="pad repeats two"
            ),
            pytest.param(
                {"remainder": "uneven"},
                [[2, 2, 2, 2], [1, 1, 0, 0]],
                id="uneven leaves two ranks empty",
            ),
            pytest.param({"remainder": "drop"}, [[2, 2, 2, 2]], id="drop loses two"),
            pytest.param(
                {"remainder": "pad", "drop_last": True},
                [[2, 2, 2, 2]],
                id="drop_last loses a batch that is not full",
            ),
        ],
    )
    def test_decides_the_sizes_of_the_batches(
        self, options: dict[str, Any], sizes: list[list[int]]
    ) -> None:
        run = TrainingRun(10, seed=1, batch_size=2, world_size=4, **options)
        steps = [run.locate(step) for step in range(4)]
        first_epoch = [step.batches for step in steps if step.epoch == 0]
        assert [[len(batch) for batch in batches] for batches in first_epoch] == sizes

    def test_marks_the_copies_that_fill_up_the_ranks(self) -> None:
        """They count for what a model saw, but not as another item."""
        run = TrainingRun(10, seed=1, batch_size=2, world_size=4)
        uses = Counter(len(run.when(item, epoch=0)) for item in range(10))
        assert uses == {1: 8, 2: 2}
        repeated = run.permutations.at(0, 0)
        assert run.when(repeated, epoch=0) == (
            ItemUse(step=0, epoch=0, rank=0, slot=0, padding=False),
            ItemUse(step=1, epoch=0, rank=2, slot=0, padding=True),
        )

    def test_can_leave_items_without_a_use(self) -> None:
        run = TrainingRun(10, seed=1, batch_size=2, world_size=4, remainder="drop")
        uses = Counter(len(run.when(item, epoch=0)) for item in range(10))
        assert uses == {1: 8, 0: 2}


class TestLayoutChange:
    """A run can go on with another batch size or number of ranks."""

    def test_within_an_epoch_uses_every_item_once(
        self, subtests: pytest.Subtests
    ) -> None:
        before = TrainingRun(1000, seed=1, batch_size=8, world_size=4)
        after = before.resume(10, batch_size=5, world_size=2)
        with subtests.test("nothing is skipped or repeated"):
            steps = range(10 + (1000 - 320) // 10)
            batches = [batch for step in steps for batch in after.locate(step).batches]
            assert sorted(i for batch in batches for i in batch) == list(range(1000))
        with subtests.test("earlier steps keep their items"):
            for step in range(10):
                assert after.locate(step) == before.locate(step), f"{step=}"
        with subtests.test("the next step is different"):
            assert after.locate(10) != before.locate(10)

    def test_can_end_the_epoch_early(self) -> None:
        """Two items are left, which is too few for a full batch of four."""
        run = TrainingRun(10, seed=3, batch_size=2)
        run = run.resume(4, batch_size=4, drop_last=True)
        assert run.end_of_epoch(3) == 4
        assert run.epoch_of(4) == 1

    def test_is_forgotten_when_you_go_back_before_it(self) -> None:
        """An earlier checkpoint knows nothing of what came after."""
        run = TrainingRun(1000, seed=1, batch_size=8)
        changed = run.resume(10, batch_size=5).resume(20, batch_size=3)
        assert [segment.start_step for segment in changed.segments] == [0, 10, 20]
        assert changed.resume(15, batch_size=5) == run.resume(10, batch_size=5)
        assert changed.resume(5, batch_size=8) == run
        assert changed.resume(0, batch_size=3) == TrainingRun(1000, 1, batch_size=3)


class TestOrder:
    """The ranks share one order, which doesn't depend on how many there are."""

    @pytest.mark.parametrize("world_size", [1, 2, 8])
    def test_is_the_same_for_any_number_of_ranks(self, world_size: int) -> None:
        """Otherwise the same experiment on other hardware sees other steps."""
        run = TrainingRun(64, 5, batch_size=8 // world_size, world_size=world_size)
        used = [
            item
            for step in range(8)
            for slot in zip(*run.locate(step).batches, strict=True)
            for item in slot
        ]
        assert used == [EpochPermutations(64, 5).at(0, i) for i in range(64)]

    def test_is_divided_over_the_ranks_as_before(self) -> None:
        """Another division needs a new `ALGO_VERSION`, just like another order."""
        run = TrainingRun(10, seed=42, batch_size=2, world_size=2, rounds=8)
        assert run.locate(0).batches == ((1, 5), (7, 6))
        assert run.locate(2).batches == ((3,), (0,))

    def test_gives_each_stream_the_batches_of_its_rank(self) -> None:
        run = TrainingRun(10, seed=1, batch_size=2, world_size=2)
        for rank in range(2):
            batches = list(islice(run.stream(rank), 12))
            assert batches == [run.locate(step).batches[rank] for step in range(12)]


def test_a_result_can_be_saved_when_the_step_came_from_an_array() -> None:
    """Steps often come from NumPy, and JSON refuses its integers."""
    np = pytest.importorskip("numpy")
    run = TrainingRun(10, seed=1, batch_size=2)
    # Accepted at runtime, but the type of a step is int
    numbers: Any = np.arange(8)
    for step in numbers:
        assert json.dumps(run.locate(step)) == json.dumps(run.locate(int(step)))
    for epoch in numbers[:2]:
        assert json.dumps(run.when(3, epoch)) == json.dumps(run.when(3, int(epoch)))


def test_far_away_steps_of_large_datasets_are_found_at_once() -> None:
    """A lookup that went through the steps before it would never finish."""
    run = TrainingRun(10**12, seed=1, batch_size=32, world_size=8)
    run = run.resume(10**11, world_size=3)
    used = run.locate(10**13)
    [use] = run.when(used.batches[2][31], epoch=used.epoch)
    assert (use.step, use.rank, use.slot) == (10**13, 2, 31)


class TestMistakes:
    """A run that can't exist and a step that never happened are errors."""

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            pytest.param({"batch_size": 0}, "batch_size must be", id="empty batches"),
            pytest.param(
                {"batch_size": 1, "world_size": 0}, "world_size must be", id="no ranks"
            ),
            pytest.param(
                {"batch_size": 1, "remainder": "wrap"},
                "remainder must be one of",
                id="unknown policy",
            ),
            pytest.param(
                {"batch_size": 11, "drop_last": True},
                "too few for one step",
                id="no full batch",
            ),
            pytest.param(
                {"batch_size": 1, "world_size": 11, "remainder": "drop"},
                "too few for one step",
                id="more ranks than items",
            ),
        ],
    )
    def test_a_layout_without_any_step(
        self, options: dict[str, Any], message: str
    ) -> None:
        """Such a run would look for its first batch forever."""
        with pytest.raises(ValueError, match=message):
            TrainingRun(10, seed=1, **options)
        with pytest.raises(ValueError, match=message):
            TrainingRun(10, seed=1, batch_size=1).resume(3, **options)

    def test_a_lookup_outside_the_run(self, subtests: pytest.Subtests) -> None:
        run = TrainingRun(10, seed=1, batch_size=2, world_size=2)
        with (
            subtests.test("step to look up"),
            pytest.raises(IndexError, match="step must not be negative"),
        ):
            run.locate(-1)
        with (
            subtests.test("step to resume from"),
            pytest.raises(IndexError, match="step must not be negative"),
        ):
            run.resume(-1)
        with (
            subtests.test("rank that is gone after a change"),
            pytest.raises(IndexError, match=r"rank must be in \[0, 1\) at step 3"),
        ):
            run.resume(3, world_size=1).batch(3, rank=1)
        with (
            subtests.test("item"),
            pytest.raises(ValueError, match="item must be in"),
        ):
            run.when(10, epoch=0)
        with (
            subtests.test("epoch"),
            pytest.raises(ValueError, match="epoch must be in"),
        ):
            run.when(1, epoch=-1)
