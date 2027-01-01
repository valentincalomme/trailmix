"""Measure the memory and start-up time of PyTorch samplers.

Run with ``just benchmark memory``. Linux only.

Every sampler gets a new process. The number is the peak of the physical memory of the
process while the sampler gives its first 1,000 batches of 32, minus the memory in use
before the sampler was made. The dataset is ``range(n)``, which takes no memory.
"""

import multiprocessing
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from benchmarks.results import MOST_ITEMS, save

SIZES = (1_000_000, 10_000_000, MOST_ITEMS)
NAMES = ("RandomSampler", "DistributedSampler, 8 ranks", "LineageBatchSampler")


def physical_memory(field: str) -> int:
    """Return a value of this process in bytes. ``VmHWM`` is the peak."""
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    [kilobytes] = re.findall(rf"{field}:\s+(\d+) kB", status)
    return int(kilobytes) * 1024


def measure(name: str, n: int) -> tuple[int, float]:
    """Return the extra memory in bytes and the seconds until the first batch."""
    import numpy as np
    import torch
    from torch.utils.data import BatchSampler, DistributedSampler, RandomSampler

    from trailmix import TrainingRun
    from trailmix.torch import LineageBatchSampler

    # Both allocate some memory on first use, whatever the sampler does.
    torch.randperm(10).tolist()
    np.random.default_rng(0).permutation(10)

    def make() -> Iterable[list[int]]:
        if name == "LineageBatchSampler":
            return LineageBatchSampler(TrainingRun(n, seed=0, batch_size=32))
        if name == "RandomSampler":
            return BatchSampler(RandomSampler(range(n)), 32, drop_last=False)
        # Typed for PyTorch's own Dataset, but it only asks for the length
        dataset: Any = range(n)
        ranks = DistributedSampler(dataset, num_replicas=8, rank=0)
        return BatchSampler(ranks, 32, drop_last=False)

    Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")  # Resets the peak.
    before = physical_memory("VmRSS")
    start = time.perf_counter()
    batches = iter(make())
    next(batches)
    first = time.perf_counter() - start
    for _ in range(999):
        next(batches)
    return physical_memory("VmHWM") - before, first


def main() -> None:
    """Measure every sampler, each in a new process."""
    rows = []
    for n in SIZES:
        for name in NAMES:
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                memory, first = pool.apply(measure, (name, n))
            rows.append(
                {"n": n, "sampler": name, "bytes": memory, "first_batch": first}
            )
    save("memory", ("numpy", "torch"), rows=rows)


if __name__ == "__main__":
    main()
