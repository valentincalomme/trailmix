"""Every order has each item once, and can be read in both directions."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import EpochPermutations, SeekablePermutation

KEYS = st.integers(0, 2**64 - 1)
"""All values of a seed or an epoch."""


@given(n=st.integers(1, 400), seed=KEYS, epoch=KEYS, half_rounds=st.integers(2, 8))
def test_any_parameters_give_a_permutation(
    n: int, seed: int, epoch: int, half_rounds: int
) -> None:
    """No combination of parameters skips an item or gives one twice."""
    permutation = SeekablePermutation(n, seed, epoch, rounds=2 * half_rounds)
    assert sorted(map(permutation.at, range(n))) == list(range(n))


@given(data=st.data(), n=st.integers(1, 2**64), seed=KEYS)
def test_lookups_undo_each_other_up_to_the_largest_size(
    data: st.DataObject, n: int, seed: int
) -> None:
    """These sizes are too large to try every item."""
    permutation = SeekablePermutation(n, seed)
    i = data.draw(st.integers(0, n - 1))
    assert 0 <= permutation.at(i) < n
    assert permutation.position_of(permutation.at(i)) == i
    assert permutation.at(permutation.position_of(i)) == i


@given(n=st.integers(1, 50), start=st.integers(0, 10**12), seed=KEYS)
def test_a_stream_gives_the_items_of_the_lookups(n: int, start: int, seed: int) -> None:
    """Wherever it starts, it goes on through the end of the epoch."""
    permutations = EpochPermutations(n, seed)
    stream = permutations.stream(start_item=start)
    for step in range(start, start + 2 * n):
        place = (stream.items_done, stream.epoch, stream.position)
        assert place == (step, *divmod(step, n))
        assert next(stream) == permutations.at(*divmod(step, n)), f"{step=}"


@given(n=st.integers(1, 3000), start=st.integers(0, 10**12), count=st.integers(0, 5000))
def test_a_schedule_gives_the_items_of_the_stream(
    n: int, start: int, count: int
) -> None:
    """Looking ahead gives what comes, over any number of epochs."""
    pytest.importorskip("numpy")
    permutations = EpochPermutations(n, seed=9)
    stream = permutations.stream(start)
    expected = [next(stream) for _ in range(count)]
    assert permutations.schedule(start, count).tolist() == expected
