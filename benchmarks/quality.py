"""Look for patterns in the shuffled orders, compared with random orders.

Run with ``uv run python benchmarks/quality.py``. It takes about a minute. Add
``--with grain`` after ``uv run`` to include the shuffle of Grain, Google's data
loading library, with 50 times fewer orders and only from 512 items, because it is
slow for few items.

Each number says how many standard deviations a result lies from what random orders
would give. It is the worst of three checks over many seeds:

- how often each item lands on each position,
- how the difference between two items at a power-of-two distance is distributed,
- how many items stay in place.

Random orders themselves reach about 4, because several checks are made. More orders
would show weaker patterns, so a low number means "not found with this many".
"""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from trailmix import SeekablePermutation
from trailmix._feistel import FeistelNetwork
from trailmix._rounds import random_words

Orders = np.ndarray[Any, Any]

SIZES = [16, 64, 128, 200, 512, 1024, 1025, 2048, 4096]
GRAIN_FROM = 512
"""Grain takes minutes for one cell with fewer items."""

SEEDS_PER_ROUND = 20_000
ITEMS = 20_000_000


def feistel(rounds: int) -> Callable[[int, range], Orders]:
    """Return the orders of a bare Feistel network, for all seeds at once."""

    def orders(n: int, seeds: range) -> Orders:
        words = [
            random_words(rounds, n=n, seed=s, epoch=0, rounds=rounds) for s in seeds
        ]
        keys: Any = np.array(words, dtype=np.uint64).T[:, :, None]
        width = (n - 1).bit_length()
        blocks = np.tile(np.arange(2**width, dtype=np.uint64), (len(seeds), 1))
        table: Orders = FeistelNetwork(width, keys).forward(blocks).astype(np.int64)
        items = table[:, :n]
        while (outside := items >= n).any():
            row, column = np.nonzero(outside)
            items[row, column] = table[row, items[row, column]]
        return items

    return orders


def trailmix(n: int, seeds: range) -> Orders:
    """Return the orders that the package gives by default."""
    positions = np.arange(n)
    return np.stack([SeekablePermutation(n, s).at_batch(positions) for s in seeds])


def grain(n: int, seeds: range) -> Orders:
    """Return the orders of Grain, with the 4 rounds that its Python code uses."""
    from grain._src.python.experimental.index_shuffle.python import (
        index_shuffle_module as module,
    )

    shuffle = module.index_shuffle
    return np.array(
        [
            [shuffle(i, max_index=n - 1, seed=s, rounds=4) for i in range(n)]
            for s in seeds
        ]
    )


def numpy_random(n: int, seeds: range) -> Orders:
    """Return random orders from NumPy, to show what the checks give for those."""
    random = np.random.default_rng(seeds.start)
    return random.permuted(np.tile(np.arange(n), (len(seeds), 1)), axis=1)


def worst_deviation(
    method: Callable[[int, range], Orders], n: int, seeds: int
) -> float:
    """Return the largest deviation of the three checks."""
    distances = [2**k for k in range((n - 1).bit_length()) if 2**k < n]
    at = np.zeros(n * n)
    differences = np.zeros((len(distances), n))
    fixed = 0
    step = max(1, min(SEEDS_PER_ROUND, 2_000_000 // n))
    for start in range(0, seeds, step):
        orders = method(n, range(start, min(start + step, seeds)))
        at += np.bincount((orders + np.arange(n) * n).ravel(), minlength=n * n)
        fixed += int((orders == np.arange(n)).sum())
        for i, distance in enumerate(distances):
            apart = (orders[:, distance:] - orders[:, :-distance]) % n
            differences[i] += np.bincount(apart.ravel(), minlength=n)
    results = [
        deviation(at, freedom=(n - 1) ** 2),
        (fixed / seeds - 1) * seeds**0.5,
        *(deviation(counts[1:], freedom=n - 2) for counts in differences),
    ]
    return max(map(abs, results))


def deviation(counts: Orders, freedom: int) -> float:
    """Return the chi-square statistic in standard deviations from its mean."""
    expected = counts.mean()
    chi_square = ((counts - expected) ** 2 / expected).sum()
    return float((chi_square - freedom) / (2 * freedom) ** 0.5)


METHODS: dict[str, Callable[[int, range], Orders]] = {
    "Random orders": numpy_random,
    "Feistel, 4 rounds": feistel(4),
    "Feistel, 6 rounds": feistel(6),
    "Feistel, 8 rounds": feistel(8),
    "trailmix": trailmix,
}


def measure(name: str, n: int) -> float:
    """Run one cell of the table."""
    method = METHODS.get(name, grain)
    return worst_deviation(method, n, seeds_for(name, n))


def seeds_for(name: str, n: int) -> int:
    """Return the number of orders. Grain is slow, so it gets fewer."""
    return min(200_000, (400_000 if name == "Grain" else ITEMS) // n)


def main() -> None:
    """Print the table."""
    names = list(METHODS)
    try:
        grain(4, range(1))
        names.append("Grain")
    except ImportError:
        pass
    cells = [
        (name, n) for n in SIZES for name in names if name != "Grain" or n >= GRAIN_FROM
    ]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = dict(
            zip(cells, pool.map(measure, *zip(*cells, strict=True)), strict=True)
        )
    print(f"| n | Orders | {' | '.join(names)} |")
    print("|" + "---|" * (len(names) + 2))
    for n in SIZES:
        row = [
            f"{results[name, n]:,.0f}" if (name, n) in results else "" for name in names
        ]
        print(f"| {n:,} | {seeds_for('', n):,} | {' | '.join(row)} |")


if __name__ == "__main__":
    main()
