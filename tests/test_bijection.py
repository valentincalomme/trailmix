import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import PermutationStream, SeekablePermutation
from trailmix.feistel import FeistelNetwork
from trailmix.rounds import random_words

SIZES = sorted(
    {1, 2, 3, 5, 7, 9, 13, 33, 97, 1000, 1009}
    | {2**k + offset for k in range(2, 12) for offset in (-1, 0, 1)}
)
SEEDS = (0, 1, 42, 2**64 - 1)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_item_appears_exactly_once_per_epoch(n: int, seed: int) -> None:
    permutations = PermutationStream(n, seed)
    for epoch in range(3):
        items = [permutations.at(epoch, position) for position in range(n)]
        assert sorted(items) == list(range(n))


@pytest.mark.parametrize("width", range(13))
@pytest.mark.parametrize("rounds", [4, 6, 8])
def test_network_is_a_bijection_for_even_and_odd_widths(
    width: int, rounds: int
) -> None:
    keys = random_words(rounds, n=2**width, seed=3, epoch=0, rounds=rounds)
    network = FeistelNetwork(width, keys)
    outputs = [network.forward(block) for block in range(2**width)]
    assert sorted(outputs) == list(range(2**width))
    assert [network.backward(block) for block in outputs] == list(range(2**width))


@given(
    n=st.integers(1, 400),
    seed=st.integers(0, 2**64 - 1),
    epoch=st.integers(0, 2**64 - 1),
    half_rounds=st.integers(2, 8),
)
def test_any_parameters_give_a_permutation(
    n: int, seed: int, epoch: int, half_rounds: int
) -> None:
    permutation = SeekablePermutation(n, seed, epoch, rounds=2 * half_rounds)
    assert sorted(map(permutation.at, range(n))) == list(range(n))
