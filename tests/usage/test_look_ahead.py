"""Examples for the guide on look-ahead."""

import time
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

pytest.importorskip("numpy")

# --8<-- [start:imports]
import numpy as np

from trailmix import TrainingRun

# --8<-- [end:imports]


def test_download_files_before_they_are_needed() -> None:
    downloaded: list[int] = []

    def download(file: int) -> int:
        time.sleep(0.001)
        downloaded.append(file)
        return file

    # --8<-- [start:prefetch]
    items_per_file = 100
    run = TrainingRun(n=5_000, seed=42, batch_size=4)
    files: dict[int, Future[int]] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for step in range(20):
            for batch in run.schedule(step, count=5):
                for file in np.unique(batch // items_per_file).tolist():
                    if file not in files:
                        files[file] = pool.submit(download, file)

            for item in run.batch(step, rank=0):
                files[item // items_per_file].result()  # Waits only if it is late.
    # --8<-- [end:prefetch]

    assert len(downloaded) == len(set(downloaded)) == len(files)


def test_find_the_files_that_an_epoch_still_needs() -> None:
    # --8<-- [start:still_needed]
    items_per_file = 100
    run = TrainingRun(n=5_000, seed=42, batch_size=50)

    step = 97
    left = run.end_of_epoch(step) - step
    batches = run.schedule(step, count=left)
    still_needed = np.unique(np.concatenate(batches) // items_per_file)

    assert left == 3
    assert len(still_needed) <= 50
    # --8<-- [end:still_needed]


def test_read_each_batch_in_file_order() -> None:
    # --8<-- [start:file_order]
    run = TrainingRun(n=5_000, seed=42, batch_size=64)

    for batch in run.schedule(step=0, count=10):
        in_file_order = np.sort(batch)
        assert set(in_file_order.tolist()) == set(batch.tolist())
    # --8<-- [end:file_order]


def test_look_ahead_across_the_end_of_an_epoch() -> None:
    # --8<-- [start:epoch_end]
    run = TrainingRun(n=1_000, seed=42, batch_size=100)

    batches = run.schedule(step=8, count=4)

    assert [run.epoch_of(step) for step in range(8, 12)] == [0, 0, 1, 1]
    assert [len(batch) for batch in batches] == [100, 100, 100, 100]
    # --8<-- [end:epoch_end]
