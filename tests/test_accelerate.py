"""The sampler with Accelerate, which also divides batches over processes."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("accelerate")

from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader

from tests.distributed import (
    Batches,
    Numbers,
    assert_two_processes_follow_the_run,
    make_loader,
    make_run,
    needs_processes_on_the_cpu,
)
from trailmix.torch import LineageBatchSampler


def accelerate_passes(folder: str) -> Batches:
    """Return what one process gets in 3 epochs."""
    del folder
    loader = make_loader(Accelerator(cpu=True))
    return [
        [int(item) for item in batch["x"][:, 0]] for _ in range(3) for batch in loader
    ]


@needs_processes_on_the_cpu
def test_two_processes_get_their_own_batches(tmp_path: Path) -> None:
    """Accelerate doesn't divide them again, and the last batch stays as it is."""
    assert_two_processes_follow_the_run(accelerate_passes, tmp_path)


def test_dividing_the_batches_twice_is_refused() -> None:
    """`prepare` does this with several processes, and most data would be lost."""
    sampler = LineageBatchSampler(make_run(2), rank=0)
    loader = DataLoader(Numbers(), batch_sampler=sampler)
    with pytest.raises(RuntimeError, match="num_processes=1"):
        prepare_data_loader(loader, num_processes=2, process_index=0)
