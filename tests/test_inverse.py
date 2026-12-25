import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import PermutationStream, SeekablePermutation


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9, 31, 32, 33, 1000, 1009, 2049])
def test_at_and_position_of_undo_each_other(n: int) -> None:
    permutations = PermutationStream(n, seed=7)
    for epoch in range(3):
        for i in range(n):
            assert permutations.position_of(epoch, permutations.at(epoch, i)) == i
            assert permutations.at(epoch, permutations.position_of(epoch, i)) == i


@given(data=st.data(), n=st.integers(1, 2**64), seed=st.integers(0, 2**64 - 1))
def test_inverse_holds_up_to_the_largest_domain(
    data: st.DataObject, n: int, seed: int
) -> None:
    permutation = SeekablePermutation(n, seed)
    i = data.draw(st.integers(0, n - 1))
    assert 0 <= permutation.at(i) < n
    assert permutation.index_of(permutation.at(i)) == i
    assert permutation.at(permutation.index_of(i)) == i
