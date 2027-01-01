"""An order has every item once, can be read both ways, and never changes."""

from collections import Counter
from itertools import islice, permutations, product

import pytest

from trailmix import ALGO_VERSION, EpochPermutations, SeekablePermutation
from trailmix._core import MAX_TABLE
from trailmix._feistel import FeistelNetwork
from trailmix._rounds import random_words
from trailmix._table import ShuffledTable

SIZES = sorted(
    {1, 2, 3, 5, 7, 9, 13, 33, 97, 1000, 1009}
    | {2**k + offset for k in range(2, 12) for offset in (-1, 0, 1)}
)
"""Around the powers of two, where the width of the network changes."""


class TestEveryItem:
    """An epoch is a permutation: nothing is skipped, and nothing comes twice."""

    @pytest.mark.parametrize("n", SIZES)
    @pytest.mark.parametrize("seed", [0, 1, 42, pytest.param(2**64 - 1, id="largest")])
    def test_appears_exactly_once_in_an_epoch(self, n: int, seed: int) -> None:
        """A model that misses items, or sees some twice, is trained on other data."""
        stream = EpochPermutations(n, seed)
        for epoch in range(3):
            items = [stream.at(epoch, position) for position in range(n)]
            assert sorted(items) == list(range(n)), f"{epoch=}"

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9, 31, 32, 33, 1000, 1009, 2049])
    def test_can_be_found_again(self, n: int) -> None:
        """The two lookups undo each other, in both directions."""
        stream = EpochPermutations(n, seed=7)
        for epoch, i in product(range(3), range(n)):
            assert stream.position_of(epoch, stream.at(epoch, i)) == i
            assert stream.at(epoch, stream.position_of(epoch, i)) == i

    @pytest.mark.parametrize("width", range(13))
    @pytest.mark.parametrize("rounds", [4, 6, 8])
    def test_comes_out_of_the_network_once(self, width: int, rounds: int) -> None:
        """An odd width has halves of different sizes, which no result may leave."""
        keys = random_words(rounds, n=2**width, seed=3, epoch=0, rounds=rounds)
        network = FeistelNetwork(width, keys)
        outputs = [network.forward(block) for block in range(2**width)]
        assert sorted(outputs) == list(range(2**width))
        assert [network.backward(block) for block in outputs] == list(range(2**width))


class TestParameters:
    """Each parameter selects another order, and the same ones always give the same."""

    def test_all_change_the_order(self) -> None:
        """Without the size in the key, a grown dataset keeps nearly the same order."""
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
                same = sum(a == b for a, b in zip(one, other, strict=True))
                assert same < 10, "two unrelated orders agree in about one position"

    def test_with_other_rounds_change_the_order_of_small_sizes_too(self) -> None:
        """Those don't use rounds, but the parameter would seem broken without this."""
        orders = {
            tuple(map(SeekablePermutation(100, 1, rounds=rounds).at, range(100)))
            for rounds in (4, 6, 8)
        }
        assert len(orders) == 3

    def test_give_each_epoch_its_own_permutation(self) -> None:
        """A stream of all epochs is a family of single permutations."""
        stream = EpochPermutations(50, seed=3, rounds=6)
        assert stream.permutation(4) == SeekablePermutation(50, 3, 4, rounds=6)


class TestSmallSizes:
    """The network isn't random enough for few items, so those are shuffled."""

    def test_are_the_only_ones_in_memory(self) -> None:
        """Above the limit, memory must not grow with the number of items."""
        small = SeekablePermutation(MAX_TABLE, seed=1)
        large = SeekablePermutation(MAX_TABLE + 1, seed=1)
        assert isinstance(small._cipher, ShuffledTable)
        assert isinstance(large._cipher, FeistelNetwork)

    @pytest.mark.parametrize("n", [2, 3, 4, 5])
    def test_have_every_ordering_equally_often(self, n: int) -> None:
        """The seeds are fixed, so this can't fail by chance on another run."""
        orderings = list(permutations(range(n)))
        draws = 200 * len(orderings)
        counts = Counter(
            tuple(map(SeekablePermutation(n, seed).at, range(n)))
            for seed in range(draws)
        )
        chi_square = sum((counts[ordering] - 200) ** 2 / 200 for ordering in orderings)
        freedom = len(orderings) - 1
        deviations = (chi_square - freedom) / (2 * freedom) ** 0.5
        assert abs(deviations) < 4, "some orderings come too often"


class TestStability:
    """Saved states and lineage depend on the order, so it never changes unnoticed.

    After a deliberate change, increase `ALGO_VERSION` together with these values.
    """

    def test_belongs_to_this_version(self) -> None:
        """A state from another version is refused, because its order is different."""
        assert ALGO_VERSION == 1

    @pytest.mark.parametrize(
        ("n", "seed", "epoch", "items"),
        [
            (1, 0, 0, [0]),
            (2, 1, 0, [0, 1]),
            (3, 1, 0, [2, 0, 1]),
            (5, 42, 0, [4, 1, 2, 3, 0]),
            (10, 42, 0, [3, 0, 6, 7, 5, 4, 2, 1, 8, 9]),
            (10, 42, 1, [8, 2, 7, 1, 4, 6, 5, 3, 0, 9]),
            (1000, 42, 0, [286, 360, 431, 402, 7, 827, 713, 246, 438, 532]),
            (1000, 42, 1, [930, 871, 684, 955, 542, 829, 949, 839, 631, 896]),
            pytest.param(
                *(1024, 42, 0, [753, 288, 333, 48, 402]), id="last size in memory"
            ),
            pytest.param(
                *(1025, 42, 0, [946, 862, 1013, 879, 799]),
                id="first size not in memory",
            ),
            pytest.param(
                *(2**20, 42, 0, [470236, 967271, 261780, 845968, 679907]),
                id="even width",
            ),
            pytest.param(
                *(2**20 + 1, 42, 0, [1048055, 577708, 263104, 923779, 457879]),
                id="odd width",
            ),
            pytest.param(
                *(10**9, 1234, 3),
                [107446894, 258903297, 893653228, 650083350, 267869310],
                id="a billion items",
            ),
            pytest.param(
                *(2**64, 2**64 - 1, 2**64 - 1),
                [16970074341873092059, 1108798550037040707, 3821149392444796885],
                id="largest of everything",
            ),
        ],
    )
    def test_keeps_the_order(
        self, n: int, seed: int, epoch: int, items: list[int]
    ) -> None:
        """The first items of an order stand for the rest of it."""
        stream = EpochPermutations(n, seed, rounds=8)
        assert [stream.at(epoch, i) for i in range(len(items))] == items

    def test_keeps_the_default_number_of_rounds(self) -> None:
        """Another default would change the order of everyone who didn't choose one."""
        assert EpochPermutations(10, seed=42).rounds == 8


class TestStream:
    """Iterating gives epoch after epoch, from any starting point."""

    def test_has_a_new_order_in_each_epoch(self) -> None:
        """Repeating the first order would go unnoticed, because every item is there."""
        n = 100
        stream = EpochPermutations(n, seed=1).stream()
        epochs = [tuple(islice(stream, n)) for _ in range(5)]
        assert all(sorted(epoch) == list(range(n)) for epoch in epochs)
        assert len(set(epochs)) == 5, "two epochs have the same order"

    @pytest.mark.parametrize("stop", [0, 1, 9, 10, 11, 25])
    def test_continues_from_the_step_where_another_stopped(self, stop: int) -> None:
        """The step is all there is to remember, also around the end of an epoch."""
        permutations = EpochPermutations(10, seed=5)
        first = permutations.stream()
        before = list(islice(first, stop))
        after = list(islice(permutations.stream(first.items_done), 40 - stop))
        assert before + after == list(islice(permutations.stream(), 40))

    def test_does_not_affect_another_one(self) -> None:
        """They share the permutations, but not the step."""
        permutations = EpochPermutations(10, seed=5)
        one, other = permutations.stream(), permutations.stream()
        next(one)
        assert (one.items_done, other.items_done) == (1, 0)

    def test_cannot_start_before_the_first_item(self) -> None:
        """A negative step would otherwise count from the end."""
        with pytest.raises(ValueError, match="start_item must not be negative"):
            EpochPermutations(10, seed=5).stream(-1)
