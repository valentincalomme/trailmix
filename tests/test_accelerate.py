"""The sampler with Accelerate, and with the Trainer of Hugging Face."""

import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from trailmix import TrainingRun

pytest.importorskip("torch")
if not pytest.importorskip("transformers").utils.is_torch_available():
    pytest.skip("transformers needs a later PyTorch", allow_module_level=True)

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments

from trailmix.torch import LineageBatchSampler

if not (dist.is_available() and dist.is_gloo_available()):
    pytest.skip("needs the gloo backend", allow_module_level=True)

N = 61
"""With batches of 4, the last batch is not full on 1 or 2 processes."""

Batches = list[list[int]]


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


class Model(torch.nn.Module):
    """Writes down every batch that it is trained on."""

    def __init__(self) -> None:
        """Start without any batches."""
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.seen: Batches = []

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return a loss, as the Trainer expects."""
        self.seen.append([int(item) for item in x[:, 0]])
        return {"loss": self.layer(x / N).square().mean()}


class LineageTrainer(Trainer):
    """A Trainer that gets its batches from a run."""

    def get_train_dataloader(self) -> DataLoader[Any]:
        """Return the loader of the run instead of its own."""
        return make_loader(self.accelerator)


class StopAt(TrainerCallback):
    """Saves a checkpoint after some updates, and stops as if the process crashed."""

    def __init__(self, update: int) -> None:
        """Stop after this many updates."""
        self.update = update

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        """Ask the Trainer to save and stop."""
        del args
        if state.global_step == self.update:
            control.should_save = control.should_training_stop = True


def train(folder: str, *, stop: int | None = None, updates_every: int = 1) -> Batches:
    """Train for 3 epochs or until an update, from a checkpoint if there is one."""
    arguments = TrainingArguments(
        output_dir=folder,
        num_train_epochs=3,
        gradient_accumulation_steps=updates_every,
        save_strategy="no",
        logging_strategy="no",
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
    )
    model = Model()
    callbacks: list[TrainerCallback] = [] if stop is None else [StopAt(stop)]
    trainer = LineageTrainer(model, arguments, callbacks=callbacks)
    resume = any(Path(folder).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    return model.seen


def expected(run: TrainingRun, start: int, stop: int, rank: int = 0) -> Batches:
    """Return the batches that lineage reports for these steps."""
    return [list(run.batch(step, rank)) for step in range(start, stop)]


class TestTheTrainer:
    """Lineage knows what it trained on, also after a restart."""

    @pytest.mark.parametrize("stop", [5, 16, 20, 40])
    def test_resumes_where_it_stopped(self, tmp_path: Path, stop: int) -> None:
        """It tells a new sampler only the epoch. An epoch has 16 steps."""
        run = make_run(1)
        assert train(str(tmp_path), stop=stop) == expected(run, 0, stop)
        assert train(str(tmp_path)) == expected(run, stop, 48)

    def test_resumes_with_several_batches_per_update(self, tmp_path: Path) -> None:
        """It counts updates, and a run counts batches."""
        run = make_run(1)
        train(str(tmp_path), stop=10, updates_every=2)
        assert train(str(tmp_path), updates_every=2) == expected(run, 20, 48)


def accelerate_passes(folder: str) -> Batches:
    """Return what one process gets in 3 epochs."""
    del folder
    loader = make_loader(Accelerator(cpu=True))
    return [
        [int(item) for item in batch["x"][:, 0]] for _ in range(3) for batch in loader
    ]


def trainer_with_a_restart(folder: str) -> Batches:
    """Return what the Trainer used in 3 epochs, with a restart in the second."""
    before = train(folder, stop=10)
    dist.barrier()
    return before + train(folder)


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


@pytest.mark.parametrize("job", [accelerate_passes, trainer_with_a_restart])
def test_two_processes_get_their_own_batches(
    tmp_path: Path, job: Callable[[str], Batches]
) -> None:
    """Accelerate doesn't divide them again, and the last batch stays as it is."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    torch.multiprocessing.spawn(run_rank, args=(port, job, str(tmp_path)), nprocs=2)
    run = make_run(2)
    for rank in range(2):
        text = (tmp_path / f"rank{rank}.json").read_text(encoding="utf-8")
        assert json.loads(text) == expected(run, 0, 24, rank), f"{rank=}"


def test_dividing_the_batches_twice_is_refused() -> None:
    """`prepare` does this with several processes, and most data would be lost."""
    sampler = LineageBatchSampler(make_run(2), rank=0)
    loader = DataLoader(Numbers(), batch_sampler=sampler)
    with pytest.raises(RuntimeError, match="num_processes=1"):
        prepare_data_loader(loader, num_processes=2, process_index=0)
