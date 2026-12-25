"""The array lookups must agree with the single lookups, which other tests cover."""

import sys
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import PermutationStream, SeekablePermutation, TrainingRun

np = pytest.importorskip("numpy")

SIZES = [1, 2, 3, 1000, 1024, 1025, 2**16 + 1, 2**33, 2**63, 2**63 + 1, 2**64]


@pytest.mark.parametrize("n", SIZES)
def test_arrays_agree_with_single_lookups(n: int) -> None:
    permutation = SeekablePermutation(n, seed=5)
    random = np.random.default_rng(0)
    values = random.integers(0, n - 1, 300, dtype=np.uint64, endpoint=True)
    items = permutation.at_batch(values)
    assert items.tolist() == [permutation.at(int(value)) for value in values]
    assert permutation.index_of_batch(items).tolist() == values.tolist()


@pytest.mark.parametrize("n", [1025, 40_000, 65_537])
def test_an_array_of_all_positions_gives_every_item_once(n: int) -> None:
    items = PermutationStream(n, seed=3).at_batch(1, np.arange(n))
    assert (np.sort(items) == np.arange(n)).all()


def test_epochs_have_their_own_arrays() -> None:
    permutations = PermutationStream(5000, seed=3)
    items = permutations.at_batch(2, [0, 1, 4999])
    assert items.tolist() == [permutations.at(2, i) for i in (0, 1, 4999)]
    assert permutations.position_of_batch(2, items).tolist() == [0, 1, 4999]


@pytest.mark.parametrize("n", [10, 5000])
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int32", "int64", "uint64", ">i4"])
def test_shape_is_kept_for_every_integer_type(n: int, dtype: str) -> None:
    permutation = SeekablePermutation(n, seed=1)
    items = permutation.at_batch(np.arange(6, dtype=dtype).reshape(2, 3))
    assert (items.shape, items.dtype) == ((2, 3), np.int64)
    assert items[1, 2] == permutation.at(5)


def test_a_single_number_and_nothing_at_all() -> None:
    permutation = SeekablePermutation(5000, seed=1)
    assert permutation.at_batch(7).shape == ()
    assert permutation.at_batch(7) == permutation.at(7)
    assert permutation.at_batch([]).tolist() == []
    assert permutation.at_batch([]).dtype == np.int64


def test_the_input_is_not_changed() -> None:
    positions = np.arange(100, dtype=np.uint64)
    SeekablePermutation(5000, seed=1).at_batch(positions)
    assert (positions == np.arange(100)).all()


def test_only_very_large_n_gives_unsigned_items() -> None:
    assert SeekablePermutation(2**63, 0).at_batch([0]).dtype == np.int64
    assert SeekablePermutation(2**63 + 1, 0).at_batch([0]).dtype == np.uint64


@pytest.mark.parametrize("n", [10, 5000])
def test_rejects_values_outside_the_domain(n: int) -> None:
    permutation = SeekablePermutation(n, seed=1)
    for value in (-1, n):
        with pytest.raises(IndexError):
            permutation.at_batch([0, value])
        with pytest.raises(ValueError):
            permutation.index_of_batch([0, value])


@pytest.mark.parametrize("values", [[0.0], [True], ["1"], [None]])
def test_rejects_values_that_are_not_integers(values: Any) -> None:
    with pytest.raises(TypeError):
        SeekablePermutation(5000, seed=1).at_batch(values)


@given(
    n=st.integers(1, 3000),
    start=st.integers(0, 10**12),
    count=st.integers(0, 5000),
)
def test_item_schedule_agrees_with_the_stream(n: int, start: int, count: int) -> None:
    permutations = PermutationStream(n, seed=9)
    stream = permutations.stream(start)
    expected = [next(stream) for _ in range(count)]
    assert permutations.schedule(start, count).tolist() == expected


@pytest.mark.parametrize("remainder", ["pad", "drop", "uneven"])
def test_batch_schedule_agrees_with_batches(remainder: Any) -> None:
    # Covers epoch ends, padding, empty batches and a change of layout.
    run = TrainingRun(
        101,
        seed=4,
        batch_size=3,
        world_size=5,
        remainder=remainder,
    ).resume(12, batch_size=4, world_size=3)
    for rank in range(3):
        batches = run.schedule(2, 60, rank)
        assert [tuple(batch.tolist()) for batch in batches] == [
            run.batch(step, rank) for step in range(2, 62)
        ]
    assert run.schedule(5, 0) == []


def test_schedules_reject_impossible_requests() -> None:
    run = TrainingRun(100, seed=4, batch_size=3, world_size=2).resume(5, world_size=1)
    with pytest.raises(ValueError, match="count"):
        run.schedule(0, -1)
    with pytest.raises(IndexError, match="step"):
        run.schedule(-1, 2)
    with pytest.raises(IndexError, match="rank"):
        run.schedule(3, 5, rank=1)
    for arguments in ((-1, 5), (5, -1)):
        with pytest.raises(ValueError, match="must not be negative"):
            run.permutations.schedule(*arguments)


def test_numpy_is_only_needed_for_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "trailmix.arrays", raising=False)
    run = TrainingRun(5000, seed=1, batch_size=4)
    assert run.when(run.batch(3, rank=0)[0], epoch=0)[0].step == 3
    with pytest.raises(ImportError, match=r"trailmix\[numpy\]"):
        run.schedule(0, 1)
