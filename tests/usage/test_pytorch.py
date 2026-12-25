"""Examples for the guide on PyTorch."""

from pathlib import Path

import pytest

pytest.importorskip("torch")

# --8<-- [start:imports]
import torch
from torch.utils.data import DataLoader, TensorDataset

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

# --8<-- [end:imports]


def make_dataset() -> TensorDataset:
    x = torch.linspace(-1, 1, 1000).unsqueeze(1)
    return TensorDataset(x, 3 * x)


def test_train_with_a_data_loader() -> None:
    dataset = make_dataset()
    torch.manual_seed(0)

    # --8<-- [start:train]
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    run = TrainingRun(n=len(dataset), seed=42, batch_size=50)
    loader = DataLoader(dataset, batch_sampler=LineageBatchSampler(run), num_workers=2)

    step = 0
    for _epoch in range(5):
        for x, y in loader:
            loss = torch.nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

    assert step == 100
    assert loss < 0.1
    # --8<-- [end:train]


def test_find_the_examples_behind_a_loss_spike() -> None:
    dataset = make_dataset()
    dataset.tensors[1][613] = 1000.0

    # --8<-- [start:spike]
    run = TrainingRun(n=len(dataset), seed=42, batch_size=50)
    loader = DataLoader(dataset, batch_sampler=LineageBatchSampler(run), num_workers=2)

    largest = [y.abs().max().item() for _, y in loader]
    spike = largest.index(max(largest))

    suspects = run.batch(step=spike, rank=0)
    assert 613 in suspects
    # --8<-- [end:spike]


def test_save_and_resume_within_an_epoch(tmp_path: Path) -> None:
    dataset = make_dataset()

    # --8<-- [start:save]
    sampler = LineageBatchSampler(TrainingRun(len(dataset), seed=42, batch_size=50))
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=2)

    step = 0
    for _x, _y in loader:
        step += 1
        if step == 8:
            torch.save({"data": sampler.run.state_dict(step)}, tmp_path / "last.pt")
            break
    # --8<-- [end:save]

    # --8<-- [start:resume]
    sampler = LineageBatchSampler(TrainingRun(len(dataset), seed=42, batch_size=50))
    sampler.load_state_dict(torch.load(tmp_path / "last.pt")["data"])
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=2)

    assert sampler.step == 8
    assert len(loader) == 12  # The rest of the epoch, which has 20 steps.
    # --8<-- [end:resume]

    x, _ = next(iter(loader))
    assert torch.equal(x, dataset.tensors[0][list(sampler.run.batch(8, rank=0))])


def test_train_on_several_ranks() -> None:
    dataset = make_dataset()
    received = []
    for rank, world_size in [(0, 2), (1, 2)]:
        # --8<-- [start:ranks]
        # rank = torch.distributed.get_rank()
        # world_size = torch.distributed.get_world_size()
        run = TrainingRun(len(dataset), seed=42, batch_size=25, world_size=world_size)
        sampler = LineageBatchSampler(run, rank=rank)
        loader = DataLoader(dataset, batch_sampler=sampler)
        # --8<-- [end:ranks]
        received.append([x for x, _ in loader])

    items = torch.cat([torch.cat(batches) for batches in received])
    assert torch.equal(items.sort(dim=0).values, dataset.tensors[0])


def test_leave_an_epoch_early() -> None:
    dataset = make_dataset()

    # --8<-- [start:stop_early]
    run = TrainingRun(len(dataset), seed=42, batch_size=50)
    sampler = LineageBatchSampler(run)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=2)

    step = 0
    for _x, _y in loader:
        step += 1
        if step == 5:
            break  # For example, to evaluate the model.

    sampler.start_from(step)
    for _x, _y in loader:
        step += 1

    assert step == 20
    # --8<-- [end:stop_early]


@pytest.mark.filterwarnings("ignore:'set_vital' is deprecated")
def test_a_loader_that_saves_its_own_state() -> None:
    pytest.importorskip("torchdata")
    dataset = make_dataset()

    # --8<-- [start:stateful]
    from torchdata.stateful_dataloader import StatefulDataLoader

    def make_loader() -> StatefulDataLoader:
        run = TrainingRun(len(dataset), seed=42, batch_size=50)
        return StatefulDataLoader(
            dataset, batch_sampler=LineageBatchSampler(run), num_workers=2
        )

    loader = make_loader()
    batches = iter(loader)
    for _ in range(8):
        next(batches)
    state = loader.state_dict()

    resumed = make_loader()
    resumed.load_state_dict(state)

    assert len(list(resumed)) == 12
    # --8<-- [end:stateful]
