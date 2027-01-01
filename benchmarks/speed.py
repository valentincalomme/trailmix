"""Measure how long lookups take. Run with ``uv run python benchmarks/speed.py``."""

import time
from collections.abc import Callable, Iterable
from functools import partial
from timeit import Timer
from typing import Any

import numpy as np

from trailmix import EpochPermutations, SeekablePermutation, TrainingRun


def seconds(function: Callable[[], Any]) -> float:
    """Return the time of one call: the best of 5 series of about 0.1 seconds."""
    timer = Timer(function)
    start = time.perf_counter()
    function()
    calls = max(1, int(0.1 / max(time.perf_counter() - start, 1e-7)))
    return min(timer.repeat(repeat=5, number=calls)) / calls


def one_at_a_time(
    permutation: SeekablePermutation, positions: Iterable[int]
) -> list[int]:
    """Look up each item with a call of its own."""
    return [permutation.at(position) for position in positions]


def main() -> None:
    """Print both tables."""
    print_lookups()
    print_operations()


def print_lookups() -> None:
    """Print the time per item, for different numbers of items."""
    print("Time per item, in nanoseconds:\n")
    print(
        "| n | One at a time | Array of 32 | Array of 256 | Array of 4,096 | 65,536 |"
    )
    print("|---|---|---|---|---|---|")
    for n in (1000, 2**20, 2**20 + 1, 10**9):
        permutation = SeekablePermutation(n, seed=1)
        positions = np.random.default_rng(0).integers(0, n, 1000).tolist()
        cells = [seconds(partial(one_at_a_time, permutation, positions)) / 1000]
        for size in (32, 256, 4096, 65_536):
            batch = np.random.default_rng(0).integers(0, n, size)
            cells.append(seconds(partial(permutation.at_batch, batch)) / size)
        print(f"| {n:,} | " + " | ".join(f"{c * 1e9:,.0f}" for c in cells) + " |")


def print_operations() -> None:
    """Print the time of the operations on a run."""
    n = 10_000_000
    run = TrainingRun(n, seed=1, batch_size=256, world_size=8)
    small = EpochPermutations(1024, seed=1)
    epochs = iter(range(10**9))
    shuffled = np.arange(n)
    generator = np.random.default_rng(0)
    print("\nOther operations, for 10 million items unless stated otherwise:\n")
    print("| Operation | Time |")
    print("|---|---|")
    for name, function in {
        "`run.batch`, 256 items": lambda: run.batch(1000, 0),
        "`run.schedule`, 100 batches of 256": lambda: run.schedule(1000, 100),
        "`run.locate`, 8 ranks of 256": lambda: run.locate(1000),
        "`run.when`": lambda: run.when(12_345, epoch=0),
        "`run.uses`, over 100 epochs": lambda: run.uses(12_345, 100 * 4883),
        "First lookup in a new epoch, 1,024 items": lambda: small.at(next(epochs), 0),
        "A full epoch with `schedule`": lambda: run.permutations.schedule(0, n),
        "NumPy: shuffle a stored array": lambda: generator.shuffle(shuffled),
    }.items():
        print(f"| {name} | {seconds(function) * 1e3:,.3f} ms |")


if __name__ == "__main__":
    main()
