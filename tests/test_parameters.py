"""Mistakes in parameters are refused, and objects with the same ones are equal."""

import pickle
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from trailmix import (
    BatchLayout,
    EpochPermutations,
    SeekablePermutation,
    TrainingRun,
)


class TestMistakes:
    """An impossible value is an error, and not another order without a warning."""

    @pytest.mark.parametrize("rounds", [-2, 0, 2, 3, 5, 7, 9])
    def test_an_odd_number_of_rounds_or_too_few(self, rounds: int) -> None:
        with pytest.raises(ValueError, match="rounds must be even and at least 4"):
            SeekablePermutation(100, 0, rounds=rounds)
        with pytest.raises(ValueError, match="rounds must be even and at least 4"):
            EpochPermutations(100, 0, rounds=rounds)

    @pytest.mark.parametrize(
        ("n", "seed", "epoch", "name"),
        [
            pytest.param(0, 0, 0, "n", id="no items"),
            pytest.param(-1, 0, 0, "n", id="negative size"),
            pytest.param(2**64 + 1, 0, 0, "n", id="size too large"),
            pytest.param(10, -1, 0, "seed", id="negative seed"),
            pytest.param(10, 2**64, 0, "seed", id="seed too large"),
            pytest.param(10, 0, -1, "epoch", id="negative epoch"),
            pytest.param(10, 0, 2**64, "epoch", id="epoch too large"),
        ],
    )
    def test_a_value_out_of_range(
        self, n: int, seed: int, epoch: int, name: str
    ) -> None:
        with pytest.raises(ValueError, match=f"^{name} must"):
            SeekablePermutation(n, seed, epoch)

    @pytest.mark.parametrize("value", [1.0, "1", None])
    def test_a_value_that_is_not_an_integer(self, value: Any) -> None:
        with pytest.raises(TypeError):
            SeekablePermutation(value, 0)
        with pytest.raises(TypeError):
            SeekablePermutation(10, 0).at(value)

    @pytest.mark.parametrize("value", [-1, 10])
    def test_a_lookup_of_what_does_not_exist(self, value: int) -> None:
        """-1 is not the last item, as it would be in a list."""
        permutation = SeekablePermutation(10, 0)
        with pytest.raises(IndexError, match="position must be in"):
            permutation.at(value)
        with pytest.raises(ValueError, match="item must be in"):
            permutation.position_of(value)

    def test_a_policy_in_the_place_of_drop_last(self) -> None:
        """Any text counts as true, so this would drop items without a warning."""
        misplaced: Any = "drop"
        with pytest.raises(TypeError, match="drop_last must be a bool"):
            BatchLayout(4, 1, "pad", misplaced)


class TestObjects:
    """The parameters are all there is to an object, and they never change."""

    @pytest.mark.parametrize(
        ("made", "error"),
        [
            (SeekablePermutation(10, 0), FrozenInstanceError),
            (EpochPermutations(10, 0), AttributeError),
        ],
        ids=["permutation", "stream"],
    )
    def test_cannot_be_changed(self, made: Any, error: type[Exception]) -> None:
        with pytest.raises(error):
            made.n = 11

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda seed: SeekablePermutation(50, seed), id="permutation"),
            pytest.param(lambda seed: EpochPermutations(50, seed), id="stream"),
            pytest.param(lambda seed: TrainingRun(50, seed, batch_size=4), id="run"),
        ],
    )
    def test_are_equal_if_their_parameters_are(self, make: Any) -> None:
        """Two runs can then be compared, or be the key of a cache."""
        assert make(3) == make(3) != make(4)
        assert len({make(3), make(3), make(4)}) == 2
        assert make(3) != "something else"

    def test_show_their_parameters(self) -> None:
        assert repr(SeekablePermutation(50, 3)) == (
            "SeekablePermutation(n=50, seed=3, epoch=0, rounds=8)"
        )
        assert repr(EpochPermutations(50, 3)) == (
            "EpochPermutations(n=50, seed=3, rounds=8)"
        )
        permutations = EpochPermutations(50, 3)
        assert repr(permutations.stream(start_item=7)) == (
            f"ItemStream({permutations}, items_done=7)"
        )
        training = TrainingRun(50, 3, batch_size=4, world_size=2)
        assert repr(training.stream(rank=1, start_step=5)) == (
            f"BatchStream({training}, rank=1, step=5)"
        )
        run = repr(TrainingRun(50, 3, batch_size=4).resume(5, batch_size=2))
        assert "0: BatchLayout(batch_size=4" in run
        assert "5: BatchLayout(batch_size=2" in run


class TestPickling:
    """A loader that starts its workers with "spawn" sends them pickled copies."""

    def test_keeps_the_order(self, subtests: pytest.Subtests) -> None:
        permutations = EpochPermutations(50, seed=3, rounds=6)
        single = permutations.permutation(2)
        copy, single_copy = pickle.loads(pickle.dumps((permutations, single)))
        with subtests.test("all epochs"):
            assert copy == permutations
            items = [copy.at(2, i) for i in range(50)]
            assert items == [permutations.at(2, i) for i in range(50)]
        with subtests.test("one epoch"):
            assert single_copy == single
            assert single_copy.at(5) == permutations.at(2, 5)

    def test_keeps_the_place_in_a_stream(self) -> None:
        stream = EpochPermutations(50, seed=3).stream(start_item=70)
        copy = pickle.loads(pickle.dumps(stream))
        assert [next(copy) for _ in range(60)] == [next(stream) for _ in range(60)]
