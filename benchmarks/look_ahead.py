"""Measure how long training waits for data, with and without look-ahead.

Run with ``just benchmark look_ahead``.

The storage and the training are simulated: reading an item is a pause, and so is
training on a batch. Both ways read the items of a batch at the same time, with the same
number of connections. They only differ in when they start to read: when the batch is
needed, or some steps before.
"""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

from benchmarks.results import save
from trailmix import TrainingRun

STEPS = 30
STEPS_AHEAD = 4
BATCH_SIZE = 32
TRAINING = 0.05
"""Seconds that the model needs for a batch."""


class Storage(NamedTuple):
    """A place to read items from, and how it behaves."""

    name: str
    delay: float
    """Seconds to read one item."""
    connections: int
    """Items that can be read at the same time."""


STORAGES = (
    Storage("Remote", 0.05, 32),
    Storage("Remote, slower than training", 0.1, 64),
    Storage("Fast local disk", 0.0001, 32),
    Storage("Remote, too few connections", 0.05, 8),
)


def waiting_time(storage: Storage, steps_ahead: int) -> float:
    """Return the average seconds per step that training waits for its batch."""
    run = TrainingRun(n=1_000_000, seed=0, batch_size=BATCH_SIZE)
    reads: dict[int, list[Future[None]]] = {}
    waited = 0.0
    with ThreadPoolExecutor(storage.connections) as pool:
        # The threads start now, so that this is not part of the first step
        list(pool.map(time.sleep, [0.01] * storage.connections))
        for step in range(STEPS):
            start = time.perf_counter()
            last = min(step + steps_ahead, STEPS - 1)
            first = step + len(reads)
            for later, batch in enumerate(run.schedule(first, last + 1 - first), first):
                reads[later] = [pool.submit(time.sleep, storage.delay) for _ in batch]
            for read in reads.pop(step):
                read.result()
            waited += time.perf_counter() - start
            time.sleep(TRAINING)
    return waited / STEPS


def main() -> None:
    """Measure both ways with every storage."""
    rows = []
    for storage in STORAGES:
        without, ahead = (waiting_time(storage, steps) for steps in (0, STEPS_AHEAD))
        rows.append(
            {
                "storage": storage.name,
                "delay": storage.delay,
                "connections": storage.connections,
                "without": without,
                "ahead": ahead,
            }
        )
    save("look_ahead", (), rows=rows)


if __name__ == "__main__":
    main()
