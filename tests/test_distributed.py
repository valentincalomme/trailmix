"""Training in several processes that talk to each other, on the CPU."""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from trailmix import TrainingRun

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from trailmix.torch import LineageBatchSampler  # noqa: E402

if not (dist.is_available() and dist.is_gloo_available()):
    pytest.skip("needs the gloo backend", allow_module_level=True)

N = 101
Log = list[list[list[int]]]


def train(
    rank: int, world_size: int, steps: int, options: dict[str, Any], folder: str
) -> None:
    """Train one rank for some steps, from the last checkpoint if there is one."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/group", rank=rank, world_size=world_size
    )
    items = torch.arange(N)
    dataset = TensorDataset(items, items.unsqueeze(1) / N)
    run = TrainingRun(N, seed=7, world_size=world_size, **options)
    sampler = LineageBatchSampler(run, rank)
    checkpoint = Path(folder, "checkpoint.json")
    if checkpoint.exists():
        sampler.load_state_dict(json.loads(checkpoint.read_text()))
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=1)

    model = DistributedDataParallel(torch.nn.Linear(1, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    step, last = sampler.step, sampler.step + steps
    log: Log = []
    while step < last:
        for used, x in loader:
            optimizer.zero_grad()
            (model(x) - 3 * x).square().mean().backward()
            optimizer.step()
            step += 1
            everyone: list[Any] = [None] * world_size
            dist.all_gather_object(everyone, used.tolist())
            log.append(everyone)
            if step == last:
                break

    weights: list[Any] = [None] * world_size
    dist.all_gather_object(weights, model.module.weight.tolist())
    assert weights == weights[:1] * world_size
    if rank == 0:
        Path(folder, "log.json").write_text(json.dumps(log))
        checkpoint.write_text(json.dumps(sampler.run.state_dict(step)))
    dist.barrier()
    # Don't destroy the process group, now or when Python exits. PyTorch 2.1 then waits
    # for a thread, and that thread can be waiting for the lock of the interpreter that
    # this one holds. Everything is written, so there is nothing left to clean up.
    os._exit(0)


def launch(folder: Path, world_size: int, steps: int, **options: Any) -> Log:
    (folder / "group").unlink(missing_ok=True)
    torch.multiprocessing.spawn(
        train, args=(world_size, steps, options, str(folder)), nprocs=world_size
    )
    log: Log = json.loads((folder / "log.json").read_text())
    assert len(log) == steps
    return log


@pytest.mark.parametrize("remainder", ["pad", "drop"])
def test_lineage_matches_what_all_processes_used(
    tmp_path: Path, remainder: str
) -> None:
    # An epoch has 7 steps with 2 processes. The run stops in the second epoch,
    # and continues with 3 processes and another batch size into the third.
    log = launch(tmp_path, 2, 10, batch_size=8, remainder=remainder)
    log += launch(tmp_path, 3, 8, batch_size=5, remainder=remainder)

    state = json.loads((tmp_path / "checkpoint.json").read_text())
    run = TrainingRun.from_state_dict(state)
    assert [segment.start_step for segment in run.segments] == [0, 10]
    assert run.epoch_of(len(log) - 1) == 2
    for step, batches in enumerate(log):
        assert run.locate(step).batches == tuple(map(tuple, batches))

    used = Counter(item for batches in log for batch in batches for item in batch)
    for item in range(N):
        assert len(run.uses(item, before_step=len(log))) == used[item]

    second_epoch = Counter(
        item
        for step in range(run.end_of_epoch(0), run.end_of_epoch(10))
        for batch in log[step]
        for item in batch
    )
    extra = second_epoch.total() - N
    if remainder == "pad":
        assert set(second_epoch) == set(range(N))
        assert 0 <= extra < 3
    else:
        assert max(second_epoch.values()) == 1
        assert -3 < extra <= 0
