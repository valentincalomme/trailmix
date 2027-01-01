"""Examples for the cookbook."""

from itertools import islice

# --8<-- [start:imports]
from trailmix import EpochPermutations, SeekablePermutation

# --8<-- [end:imports]


def test_lookup_in_both_directions() -> None:
    # --8<-- [start:both_directions]
    permutation = SeekablePermutation(n=1_000_000, seed=2026)

    assert permutation.at(1) == 985180
    assert permutation.position_of(985180) == 1
    # --8<-- [end:both_directions]


def test_sample_without_replacement() -> None:
    # --8<-- [start:sample]
    population = SeekablePermutation(n=1_000_000, seed=2026)

    audit = [population.at(position) for position in range(5)]
    assert audit == [375802, 985180, 930732, 805213, 670063]

    enlarged = [population.at(position) for position in range(100)]
    assert enlarged[:5] == audit
    assert len(set(enlarged)) == 100
    # --8<-- [end:sample]

    # --8<-- [start:was_selected]
    def was_selected(record: int, sample_size: int) -> bool:
        return population.position_of(record) < sample_size

    assert was_selected(930732, sample_size=5)
    assert not was_selected(930733, sample_size=5)
    # --8<-- [end:was_selected]


def test_ticket_numbers() -> None:
    # --8<-- [start:ticket_numbers]
    tickets = SeekablePermutation(n=100_000, seed=7)

    assert [tickets.at(serial) for serial in (1, 2, 3)] == [57582, 74834, 94077]
    assert tickets.position_of(57582) == 1
    # --8<-- [end:ticket_numbers]


def test_workers_without_a_queue() -> None:
    # --8<-- [start:work]
    order = SeekablePermutation(n=12, seed=7)

    def jobs_of(worker: int, workers: int = 3) -> list[int]:
        return [order.at(position) for position in range(worker, order.n, workers)]

    assert jobs_of(0) == [0, 4, 7, 3]
    assert jobs_of(1) == [10, 5, 9, 11]
    assert jobs_of(2) == [6, 8, 1, 2]
    # --8<-- [end:work]


def test_cross_validation_folds() -> None:
    # --8<-- [start:folds]
    order = SeekablePermutation(n=1000, seed=42)

    def fold_of(record: int, folds: int = 5) -> int:
        return order.position_of(record) % folds

    sizes = [0] * 5
    for record in range(1000):
        sizes[fold_of(record)] += 1
    assert sizes == [200, 200, 200, 200, 200]
    # --8<-- [end:folds]


def test_a_new_order_for_every_epoch() -> None:
    # --8<-- [start:epochs]
    permutations = EpochPermutations(n=1000, seed=42)

    first = [permutations.at(epoch=0, position=k) for k in range(1000)]
    second = [permutations.at(epoch=1, position=k) for k in range(1000)]

    assert first != second
    assert sorted(first) == sorted(second) == list(range(1000))
    # --8<-- [end:epochs]


def test_start_anywhere_in_a_huge_order() -> None:
    # --8<-- [start:huge]
    permutations = EpochPermutations(n=1_000_000_000, seed=1234)

    items = permutations.stream(start_item=3_000_000_000)

    assert items.epoch == 3
    assert list(islice(items, 2)) == [107446894, 258903297]
    assert permutations.position_of(epoch=3, item=258903297) == 1
    # --8<-- [end:huge]
