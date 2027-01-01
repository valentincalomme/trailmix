"""Measure how long lookups take. Run with ``just benchmark speed``."""

import time
from collections.abc import Callable, Iterable
from functools import partial
from timeit import Timer
from typing import Any

import numpy as np

from benchmarks.results import save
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
    """Measure lookups and the operations on a run."""
    save(
        "speed", ("numpy",), lookups=measure_lookups(), operations=measure_operations()
    )


def measure_lookups() -> list[dict[str, Any]]:
    """Return the time per item, one at a time and in arrays of a few sizes."""
    rows = []
    for n in (1000, 2**20, 2**20 + 1, 10**9):
        permutation = SeekablePermutation(n, seed=1)
        positions = np.random.default_rng(0).integers(0, n, 1000).tolist()
        times = [seconds(partial(one_at_a_time, permutation, positions)) / 1000]
        for size in (32, 256, 4096, 65_536):
            batch = np.random.default_rng(0).integers(0, n, size)
            times.append(seconds(partial(permutation.at_batch, batch)) / size)
        rows.append({"n": n, "seconds": times})
    return rows


def measure_operations() -> dict[str, float]:
    """Return the time of each operation, on 10 million items unless it says so."""
    n = 10_000_000
    run = TrainingRun(n, seed=1, batch_size=256, world_size=8)
    small = EpochPermutations(1024, seed=1)
    epochs = iter(range(10**9))
    shuffled = np.arange(n)
    generator = np.random.default_rng(0)
    operations: dict[str, Callable[[], Any]] = {
        "`run.batch`, 256 items": lambda: run.batch(1000, 0),
        "`run.schedule`, 100 batches of 256": lambda: run.schedule(1000, 100),
        "`run.locate`, 8 ranks of 256": lambda: run.locate(1000),
        "`run.when`": lambda: run.when(12_345, epoch=0),
        "`run.uses`, over 100 epochs": lambda: run.uses(12_345, 100 * 4883),
        "First lookup in a new epoch, 1,024 items": lambda: small.at(next(epochs), 0),
        "A full epoch with `schedule`": lambda: run.permutations.schedule(0, n),
        "NumPy: shuffle a stored array": lambda: generator.shuffle(shuffled),
    }
    return {name: seconds(function) for name, function in operations.items()}


if __name__ == "__main__":
    main()
