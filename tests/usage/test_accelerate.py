"""Examples for the guide on Accelerate."""

import pytest

pytest.importorskip("accelerate")

# --8<-- [start:imports]
import torch
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, TensorDataset

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

# --8<-- [end:imports]


def test_train_with_accelerate() -> None:
    dataset = TensorDataset(torch.arange(1000))
    received = []

    # --8<-- [start:accelerate]
    accelerator = Accelerator(cpu=True)
    run = TrainingRun(
        n=len(dataset), seed=42, batch_size=50, world_size=accelerator.num_processes
    )
    sampler = LineageBatchSampler(run, rank=accelerator.process_index)
    loader = prepare_data_loader(
        DataLoader(dataset, batch_sampler=sampler),
        accelerator.device,
        num_processes=1,  # The run already divides the batches over the processes.
        process_index=0,
        put_on_device=True,
    )
    # --8<-- [end:accelerate]

    for _epoch in range(2):
        received += [tuple(items.tolist()) for (items,) in loader]
    assert received == [run.batch(step, rank=0) for step in range(40)]
