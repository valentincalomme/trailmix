"""Lookups for many values at once agree with the single ones."""

import sys
from typing import Any

import pytest

pytest.importorskip("numpy")

import numpy as np

from trailmix import EpochPermutations, SeekablePermutation, TrainingRun

SIZES = [1, 2, 3, 1000, 1024, 1025, 2**16 + 1, 2**33, 2**63, 2**63 + 1, 2**64]


class TestItems:
    """One array of positions gives one array of items."""

    @pytest.mark.parametrize("n", SIZES)
    def test_are_the_same_as_from_single_lookups(self, n: int) -> None:
        """A difference would make lineage wrong for everyone who has NumPy."""
        permutation = SeekablePermutation(n, seed=5)
        random = np.random.default_rng(0)
        values = random.integers(0, n - 1, 300, dtype=np.uint64, endpoint=True)
        items = permutation.at_batch(values)
        assert items.tolist() == [permutation.at(int(value)) for value in values]
        assert permutation.position_of_batch(items).tolist() == values.tolist()

    @pytest.mark.parametrize("n", [1025, 40_000, 65_537])
    def test_of_all_positions_are_every_item_once(self, n: int) -> None:
        """These arrays are handled in several parts, which must not overlap."""
        items = EpochPermutations(n, seed=3).at_batch(1, np.arange(n))
        assert np.array_equal(np.sort(items), np.arange(n))

    def test_belong_to_their_epoch(self) -> None:
        permutations = EpochPermutations(5000, seed=3)
        items = permutations.at_batch(2, [0, 1, 4999])
        assert items.tolist() == [permutations.at(2, i) for i in (0, 1, 4999)]
        assert permutations.position_of_batch(2, items).tolist() == [0, 1, 4999]


class TestTypes:
    """Any array of integers will do, and the result fits in with other arrays."""

    @pytest.mark.parametrize("n", [10, 5000])
    @pytest.mark.parametrize(
        "dtype",
        [
            "int8",
            "uint8",
            "int32",
            "int64",
            "uint64",
            pytest.param(">i4", id="swapped"),
        ],
    )
    def test_keep_the_shape(self, n: int, dtype: str) -> None:
        permutation = SeekablePermutation(n, seed=1)
        items = permutation.at_batch(np.arange(6, dtype=dtype).reshape(2, 3))
        assert (items.shape, items.dtype) == ((2, 3), np.int64)
        assert items[1, 2] == permutation.at(5)

    def test_can_be_a_single_number_or_nothing(self, subtests: pytest.Subtests) -> None:
        permutation = SeekablePermutation(5000, seed=1)
        with subtests.test("a number"):
            assert permutation.at_batch(7).shape == ()
            assert permutation.at_batch(7) == permutation.at(7)
        with subtests.test("nothing"):
            assert permutation.at_batch([]).tolist() == []
            assert permutation.at_batch([]).dtype == np.int64

    def test_are_unsigned_only_if_the_items_need_it(self) -> None:
        """Signed ones are what NumPy and PyTorch use for an index."""
        assert SeekablePermutation(2**63, 0).at_batch([0]).dtype == np.int64
        assert SeekablePermutation(2**63 + 1, 0).at_batch([0]).dtype == np.uint64

    def test_leave_the_input_as_it_was(self) -> None:
        """An array of this type could be changed in place, because it needs no copy."""
        positions = np.arange(100, dtype=np.uint64)
        SeekablePermutation(5000, seed=1).at_batch(positions)
        assert np.array_equal(positions, np.arange(100))


class TestMistakes:
    """Impossible values are refused, as they are one at a time."""

    @pytest.mark.parametrize("n", [10, 5000])
    @pytest.mark.parametrize("beyond", [False, True], ids=["negative", "too large"])
    def test_values_outside_the_order(self, n: int, *, beyond: bool) -> None:
        permutation = SeekablePermutation(n, seed=1)
        values = [0, n if beyond else -1]
        with pytest.raises(IndexError, match="all values must be in"):
            permutation.at_batch(values)
        with pytest.raises(ValueError, match="all values must be in"):
            permutation.position_of_batch(values)

    @pytest.mark.parametrize("values", [[0.0], [True], ["1"], [None]])
    def test_values_that_are_not_integers(self, values: Any) -> None:
        """A list of true and false is a mask, and not a list of positions."""
        with pytest.raises(TypeError, match="expected integers"):
            SeekablePermutation(5000, seed=1).at_batch(values)

    def test_schedules_of_what_does_not_exist(self, subtests: pytest.Subtests) -> None:
        run = TrainingRun(100, seed=4, batch_size=3, world_size=2)
        run = run.resume(5, world_size=1)
        with (
            subtests.test("count"),
            pytest.raises(ValueError, match="count must not be negative"),
        ):
            run.schedule(0, -1)
        with (
            subtests.test("step"),
            pytest.raises(IndexError, match="step must not be negative"),
        ):
            run.schedule(-1, 2)
        with (
            subtests.test("rank that is gone halfway"),
            pytest.raises(IndexError, match=r"rank must be in \[0, 1\) at step 5"),
        ):
            run.schedule(3, 5, rank=1)
        for start, count in ((-1, 5), (5, -1)):
            with (
                subtests.test("items", start=start, count=count),
                pytest.raises(ValueError, match="must not be negative"),
            ):
                run.permutations.schedule(start, count)


@pytest.mark.parametrize("remainder", ["pad", "drop", "uneven"])
def test_a_schedule_has_the_coming_batches(remainder: Any) -> None:
    """This goes over the ends of epochs, padding, empty batches and a new layout."""
    run = TrainingRun(101, seed=4, batch_size=3, world_size=5, remainder=remainder)
    run = run.resume(12, batch_size=4, world_size=3)
    for rank in range(3):
        batches = [tuple(batch.tolist()) for batch in run.schedule(2, 60, rank)]
        assert batches == [run.batch(step, rank) for step in range(2, 62)], f"{rank=}"
    assert run.schedule(5, 0) == []


def test_only_arrays_need_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The package has no dependencies, so the error says what to install."""
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "trailmix._arrays", raising=False)
    run = TrainingRun(5000, seed=1, batch_size=4)
    assert run.when(run.batch(3, rank=0)[0], epoch=0)[0].step == 3
    with pytest.raises(ImportError, match=r"install trailmix\[numpy\]"):
        run.schedule(0, 1)
