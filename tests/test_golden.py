import pytest

from trailmix import ALGO_VERSION, PermutationStream

# Fixed outputs, so that no change to the order goes unnoticed. Saved states and
# lineage depend on them: after a deliberate change, increase ALGO_VERSION too.
GOLDEN = [
    (1, 0, 0, [0]),
    (2, 1, 0, [0, 1]),
    (3, 1, 0, [2, 0, 1]),
    (5, 42, 0, [4, 1, 2, 3, 0]),
    (10, 42, 0, [3, 0, 6, 7, 5, 4, 2, 1, 8, 9]),
    (10, 42, 1, [8, 2, 7, 1, 4, 6, 5, 3, 0, 9]),
    (1000, 42, 0, [286, 360, 431, 402, 7, 827, 713, 246, 438, 532]),
    (1000, 42, 1, [930, 871, 684, 955, 542, 829, 949, 839, 631, 896]),
    # The last size that is shuffled in memory, and the first that is not.
    (1024, 42, 0, [753, 288, 333, 48, 402]),
    (1025, 42, 0, [946, 862, 1013, 879, 799]),
    (2**20, 42, 0, [470236, 967271, 261780, 845968, 679907]),
    (2**20 + 1, 42, 0, [1048055, 577708, 263104, 923779, 457879]),
    (10**9, 1234, 3, [107446894, 258903297, 893653228, 650083350, 267869310]),
    (
        2**64,
        2**64 - 1,
        2**64 - 1,
        [16970074341873092059, 1108798550037040707, 3821149392444796885],
    ),
]


def test_golden_values_belong_to_this_version() -> None:
    assert ALGO_VERSION == 1


@pytest.mark.parametrize(("n", "seed", "epoch", "items"), GOLDEN)
def test_order_has_not_changed(n: int, seed: int, epoch: int, items: list[int]) -> None:
    permutations = PermutationStream(n, seed, rounds=8)
    assert [permutations.at(epoch, i) for i in range(len(items))] == items


def test_default_rounds_have_not_changed() -> None:
    assert PermutationStream(10, seed=42).rounds == 8
