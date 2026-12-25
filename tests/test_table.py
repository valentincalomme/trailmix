from collections import Counter
from itertools import permutations

import pytest

from trailmix import SeekablePermutation
from trailmix.core import MAX_TABLE
from trailmix.feistel import FeistelNetwork
from trailmix.table import ShuffledTable


def test_only_small_sizes_are_shuffled_in_memory() -> None:
    small = SeekablePermutation(MAX_TABLE, seed=1)
    large = SeekablePermutation(MAX_TABLE + 1, seed=1)
    assert isinstance(small._cipher, ShuffledTable)
    assert isinstance(large._cipher, FeistelNetwork)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_every_ordering_is_equally_likely(n: int) -> None:
    orderings = list(permutations(range(n)))
    draws = 200 * len(orderings)
    counts = Counter(
        tuple(map(SeekablePermutation(n, seed).at, range(n))) for seed in range(draws)
    )
    chi_square = sum((counts[ordering] - 200) ** 2 / 200 for ordering in orderings)
    freedom = len(orderings) - 1
    # The seeds are fixed, so this cannot fail by chance on another run.
    assert abs(chi_square - freedom) < 4 * (2 * freedom) ** 0.5


def test_rounds_change_the_order_of_small_sizes_too() -> None:
    orders = {
        tuple(map(SeekablePermutation(100, 1, rounds=rounds).at, range(100)))
        for rounds in (4, 6, 8)
    }
    assert len(orders) == 3
