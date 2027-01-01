"""Examples for the guide on NumPy."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")

# --8<-- [start:imports]
import numpy as np

from trailmix import SeekablePermutation, TrainingRun

# --8<-- [end:imports]


def test_read_batches_from_a_memory_mapped_file(tmp_path: Path) -> None:
    np.save(tmp_path / "images.npy", np.arange(50_000 * 4).reshape(50_000, 4))

    # --8<-- [start:memory_map]
    images = np.load(tmp_path / "images.npy", mmap_mode="r")
    run = TrainingRun(n=len(images), seed=42, batch_size=256)

    for items in run.schedule(step=0, count=10):
        batch = images[items]
        assert batch.shape == (256, 4)
    # --8<-- [end:memory_map]


def test_draw_a_large_sample() -> None:
    # --8<-- [start:sample]
    visitors = SeekablePermutation(n=1_000_000_000, seed=2026)

    sample = visitors.at_batch(np.arange(100_000))

    assert len(np.unique(sample)) == 100_000
    # --8<-- [end:sample]


def test_assign_many_visitors_to_a_group() -> None:
    # --8<-- [start:assign]
    visitors = SeekablePermutation(n=1_000_000, seed=2026)

    everyone = np.arange(1_000_000)
    in_treatment = visitors.position_of_batch(everyone) < 50_000

    assert in_treatment.sum() == 50_000  # Exactly 5%, not about 5%.
    # --8<-- [end:assign]


def test_the_result_does_not_depend_on_numpy() -> None:
    # --8<-- [start:same_items]
    run = TrainingRun(n=50_000, seed=42, batch_size=256)

    (items,) = run.schedule(step=7, count=1)

    assert tuple(items.tolist()) == run.batch(step=7, rank=0)
    # --8<-- [end:same_items]
