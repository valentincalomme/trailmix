"""Loaders and processes for the tests with Accelerate and the Trainer.

Import it after checking that PyTorch and Accelerate are installed.
"""

import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, Dataset

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

N = 61
"""With batches of 4, the last batch is not full on 1 or 2 processes."""

Batches = list[list[int]]

needs_processes_on_the_cpu = pytest.mark.skipif(
    not (
        dist.is_available()
        and dist.is_gloo_available()
        and hasattr(torch.cpu, "set_device")
    ),
    reason="needs gloo, and a PyTorch with which Accelerate can use the CPU",
)


class Numbers(Dataset[dict[str, torch.Tensor]]):
    """A dataset in which every item holds its own index."""

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return the index, under the name that the model expects."""
        return {"x": torch.tensor([float(index)])}

    def __len__(self) -> int:
        """Return how many numbers there are."""
        return N


def make_run(world_size: int) -> TrainingRun:
    """Return a run with batches of 4."""
    return TrainingRun(N, 7, batch_size=4, world_size=world_size)


def make_loader(accelerator: Accelerator) -> DataLoader[Any]:
    """Return a loader for this process, as the guide shows it."""
    sampler = LineageBatchSampler(
        make_run(accelerator.num_processes), accelerator.process_index
    )
    loader = DataLoader(Numbers(), batch_sampler=sampler)
    return prepare_data_loader(
        loader, accelerator.device, num_processes=1, process_index=0, put_on_device=True
    )


def expected(run: TrainingRun, start: int, stop: int, rank: int = 0) -> Batches:
    """Return the batches that lineage reports for these steps."""
    return [list(run.batch(step, rank)) for step in range(start, stop)]


def run_rank(rank: int, port: int, job: Callable[[str], Batches], folder: str) -> None:
    """Do a job as one of 2 processes, and write down its batches."""
    torch.set_num_threads(1)
    os.environ |= {
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": "2",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    }
    batches = job(folder)
    Path(folder, f"rank{rank}.json").write_text(json.dumps(batches), encoding="utf-8")
    dist.barrier()
    # The reason is in test_distributed.py
    os._exit(0)


def assert_two_processes_follow_the_run(
    job: Callable[[str], Batches], folder: Path
) -> None:
    """Do a job of 3 epochs in 2 processes, and compare what each of them used."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    torch.multiprocessing.spawn(run_rank, args=(port, job, str(folder)), nprocs=2)
    run = make_run(2)
    for rank in range(2):
        text = (folder / f"rank{rank}.json").read_text(encoding="utf-8")
        assert json.loads(text) == expected(run, 0, 24, rank), f"{rank=}"
