import pickle
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from trailmix import (
    BatchLayout,
    PermutationStream,
    SeekablePermutation,
    TrainingRun,
)


@pytest.mark.parametrize("rounds", [-2, 0, 2, 3, 5, 7, 9])
def test_rejects_odd_or_too_few_rounds(rounds: int) -> None:
    with pytest.raises(ValueError, match="rounds"):
        SeekablePermutation(100, 0, rounds=rounds)
    with pytest.raises(ValueError, match="rounds"):
        PermutationStream(100, 0, rounds=rounds)


@pytest.mark.parametrize(
    ("n", "seed", "epoch", "name"),
    [
        (0, 0, 0, "n"),
        (-1, 0, 0, "n"),
        (2**64 + 1, 0, 0, "n"),
        (10, -1, 0, "seed"),
        (10, 2**64, 0, "seed"),
        (10, 0, -1, "epoch"),
        (10, 0, 2**64, "epoch"),
    ],
)
def test_rejects_values_out_of_range(n: int, seed: int, epoch: int, name: str) -> None:
    with pytest.raises(ValueError, match=f"^{name} must"):
        SeekablePermutation(n, seed, epoch)


@pytest.mark.parametrize("value", [1.0, "1", None])
def test_rejects_values_that_are_not_integers(value: Any) -> None:
    with pytest.raises(TypeError):
        SeekablePermutation(value, 0)
    with pytest.raises(TypeError):
        SeekablePermutation(10, 0).at(value)


@pytest.mark.parametrize("value", [-1, 10])
def test_lookups_reject_values_outside_the_domain(value: int) -> None:
    permutation = SeekablePermutation(10, 0)
    with pytest.raises(IndexError):
        permutation.at(value)
    with pytest.raises(ValueError, match="item"):
        permutation.index_of(value)


def test_parameters_cannot_be_changed() -> None:
    with pytest.raises(FrozenInstanceError):
        SeekablePermutation(10, 0).n = 11  # ty: ignore[invalid-assignment]
    with pytest.raises(AttributeError):
        PermutationStream(10, 0).n = 11  # ty: ignore[invalid-assignment]


def test_every_parameter_changes_the_order() -> None:
    variants = [
        SeekablePermutation(1000, 1),
        SeekablePermutation(1001, 1),
        SeekablePermutation(1000, 2),
        SeekablePermutation(1000, 1, 1),
        SeekablePermutation(1000, 1, rounds=10),
    ]
    orders = [[variant.at(i) for i in range(1000)] for variant in variants]
    for i, one in enumerate(orders):
        for other in orders[i + 1 :]:
            # Two unrelated orders agree in about one position.
            assert sum(a == b for a, b in zip(one, other, strict=True)) < 10


def test_a_stream_is_a_family_of_seekable_permutations() -> None:
    permutations = PermutationStream(50, seed=3, rounds=6)
    assert permutations.permutation(4) == SeekablePermutation(50, 3, 4, rounds=6)


def test_pickling_keeps_the_order() -> None:
    # DataLoader workers started with "spawn" receive pickled copies.
    permutations = PermutationStream(50, seed=3, rounds=6)
    stream = permutations.stream(start_step=70)
    assert pickle.loads(pickle.dumps(permutations.permutation(2))).at(5) == (
        permutations.at(2, 5)
    )
    copy, stream_copy = pickle.loads(pickle.dumps((permutations, stream)))
    assert copy == permutations
    assert copy.permutation(2) == permutations.permutation(2)
    assert [copy.at(2, i) for i in range(50)] == [
        permutations.at(2, i) for i in range(50)
    ]
    assert [next(stream_copy) for _ in range(60)] == [next(stream) for _ in range(60)]


def test_equal_parameters_make_equal_objects() -> None:
    for make in (
        lambda seed: SeekablePermutation(50, seed),
        lambda seed: PermutationStream(50, seed),
        lambda seed: TrainingRun(50, seed, batch_size=4),
    ):
        assert make(3) == make(3) != make(4)
        assert len({make(3), make(3), make(4)}) == 2
        assert make(3) != "something else"


def test_objects_show_their_parameters() -> None:
    assert repr(SeekablePermutation(50, 3)) == (
        "SeekablePermutation(n=50, seed=3, epoch=0, rounds=8)"
    )
    assert repr(PermutationStream(50, 3)) == "PermutationStream(n=50, seed=3, rounds=8)"
    run = repr(TrainingRun(50, 3, batch_size=4).resume(5, batch_size=2))
    assert "0: BatchLayout(batch_size=4" in run
    assert "5: BatchLayout(batch_size=2" in run


def test_drop_last_must_be_a_bool() -> None:
    # A misplaced argument, such as a remainder policy, would count as true.
    with pytest.raises(TypeError, match="drop_last"):
        BatchLayout(4, 1, "pad", "drop")  # ty: ignore[invalid-argument-type]
