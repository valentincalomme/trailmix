from itertools import islice

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import PermutationStream


def test_each_epoch_is_a_new_permutation_within_one_stream() -> None:
    # The prototype reused the keys of epoch 0 here (plan, section 8.1).
    n = 100
    stream = PermutationStream(n, seed=1).stream()
    epochs = [tuple(islice(stream, n)) for _ in range(5)]
    assert all(sorted(epoch) == list(range(n)) for epoch in epochs)
    assert len(set(epochs)) == 5


@given(
    n=st.integers(1, 50), start=st.integers(0, 10**12), seed=st.integers(0, 2**64 - 1)
)
def test_stream_agrees_with_at(n: int, start: int, seed: int) -> None:
    permutations = PermutationStream(n, seed)
    stream = permutations.stream(start_step=start)
    for step in range(start, start + 2 * n):
        assert (stream.step, stream.epoch, stream.position) == (step, *divmod(step, n))
        assert next(stream) == permutations.at(*divmod(step, n))


@pytest.mark.parametrize("stop", [0, 1, 9, 10, 11, 25])
def test_restarting_from_a_step_continues_the_same_order(stop: int) -> None:
    permutations = PermutationStream(10, seed=5)
    uninterrupted = list(islice(permutations.stream(), 40))
    first = permutations.stream()
    before = list(islice(first, stop))
    after = list(islice(permutations.stream(first.step), 40 - stop))
    assert before + after == uninterrupted


def test_streams_do_not_affect_each_other() -> None:
    permutations = PermutationStream(10, seed=5)
    one, other = permutations.stream(), permutations.stream()
    next(one)
    assert (one.step, other.step) == (1, 0)


def test_rejects_a_negative_start() -> None:
    with pytest.raises(ValueError, match="start_step"):
        PermutationStream(10, seed=5).stream(-1)
