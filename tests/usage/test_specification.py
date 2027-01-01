"""The order, written out again from its description, without the package."""

# --8<-- [start:imports]
from hashlib import shake_256

# --8<-- [end:imports]
import pytest

from trailmix import ALGO_VERSION, EpochPermutations, TrainingRun
from trailmix._layout import Remainder


# --8<-- [start:words]
def random_words(count: int, n: int, seed: int, epoch: int, rounds: int) -> list[int]:
    data = b"trailmix"
    for number in (1, n - 1, seed, epoch, rounds):
        data += number.to_bytes(8, "little")
    output = shake_256(data).digest(8 * count)
    return [int.from_bytes(output[i : i + 8], "little") for i in range(0, 8 * count, 8)]


# --8<-- [end:words]


# --8<-- [start:small]
def small_order(n: int, seed: int, epoch: int, rounds: int = 8) -> list[int]:
    words = random_words(n, n, seed, epoch, rounds)
    items = list(range(n))
    for last in range(n - 1, 0, -1):
        other = (words[last] * (last + 1)) >> 64
        items[last], items[other] = items[other], items[last]
    return items


# --8<-- [end:small]


# --8<-- [start:large]
def mix(half: int, key: int) -> int:
    x = ((half ^ key) * 0xBF58476D1CE4E5B9) % 2**64
    x = ((x ^ (x >> 32)) * 0x94D049BB133111EB) % 2**64
    return x >> 32


def large_item(position: int, n: int, seed: int, epoch: int, rounds: int = 8) -> int:
    keys = random_words(rounds, n, seed, epoch, rounds)
    width = (n - 1).bit_length()
    right_size = 2 ** (width // 2)
    left_size = 2 ** (width - width // 2)

    number = position
    while True:
        left, right = divmod(number, right_size)
        for i in range(0, rounds, 2):
            left ^= mix(right, keys[i]) % left_size
            right ^= mix(left, keys[i + 1]) % right_size
        number = left * right_size + right
        if number < n:
            return number


# --8<-- [end:large]


# --8<-- [start:batch]
def item_at(position: int, n: int, seed: int, epoch: int) -> int:
    if n <= 1024:
        return small_order(n, seed, epoch)[position]
    return large_item(position, n, seed, epoch)


def batches_of_rank(
    rank: int, ranks: int, n: int, size: int, remainder: str
) -> list[list[int]]:
    """Return the positions that a rank uses in an epoch, batch by batch."""
    end = {"pad": -(-n // ranks) * ranks, "drop": n // ranks * ranks, "uneven": n}
    positions = list(range(rank, end[remainder], ranks))
    batches = [positions[i : i + size] for i in range(0, len(positions), size)]
    return [[position % n for position in batch] for batch in batches]


# --8<-- [end:batch]


def test_the_description_is_about_this_version() -> None:
    """Another order needs another description."""
    assert ALGO_VERSION == 1


@pytest.mark.parametrize("n", [1, 2, 10, 1000, 1024, 1025, 2048, 5000, 10**9, 2**64])
@pytest.mark.parametrize(("seed", "epoch"), [(0, 0), (42, 3), (2**64 - 1, 2**64 - 1)])
def test_the_order_is_as_described(n: int, seed: int, epoch: int) -> None:
    order = EpochPermutations(n, seed)
    positions = {0, n // 3, n // 2, n - 1}
    for position in positions:
        assert order.at(epoch, position) == item_at(position, n, seed, epoch)


@pytest.mark.parametrize("remainder", ["pad", "drop", "uneven"])
@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize(("n", "ranks", "size"), [(30, 4, 3), (30, 7, 2), (24, 4, 3)])
def test_the_batches_are_as_described(
    n: int, ranks: int, size: int, remainder: Remainder, *, drop_last: bool
) -> None:
    run = TrainingRun(
        n,
        seed=42,
        batch_size=size,
        world_size=ranks,
        remainder=remainder,
        drop_last=drop_last,
    )
    first = [batches_of_rank(r, ranks, n, size, remainder) for r in range(ranks)]
    if drop_last:
        first = [[batch for batch in own if len(batch) == size] for own in first]
    steps = run.end_of_epoch(0)
    assert steps == len(first[0])
    for step in range(2 * steps):
        epoch, k = divmod(step, steps)
        for rank, batches in enumerate(first):
            positions = batches[k] if k < len(batches) else []
            expected = tuple(item_at(p, n, 42, epoch) for p in positions)
            assert run.batch(step, rank) == expected


def test_the_rest_of_an_epoch_is_divided_as_described() -> None:
    """The change comes after 3 steps of 2 ranks with 4 items each."""
    n, used = 50, 3 * 4 * 2
    run = TrainingRun(n, seed=42, batch_size=4, world_size=2)
    run = run.resume(3, batch_size=5, world_size=3)
    for rank in range(3):
        rest = batches_of_rank(rank, 3, n - used, 5, "pad")
        assert run.end_of_epoch(0) == 3 + len(rest)
        # The last position of rank 2 is padding: 26 left, and 27 needed
        for k, batch in enumerate(rest):
            places = [used + rank + 3 * (5 * k + i) for i in range(len(batch))]
            expected = tuple(item_at(place % n, n, 42, 0) for place in places)
            assert run.batch(3 + k, rank) == expected
    assert run.batch(run.end_of_epoch(0), 0)[0] == item_at(0, n, 42, 1)
