"""The sampler with the Trainer of Hugging Face, which builds on Accelerate."""

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
if not pytest.importorskip("transformers").utils.is_torch_available():
    pytest.skip("transformers needs a later PyTorch", allow_module_level=True)

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import Trainer, TrainerCallback, TrainingArguments

from tests.distributed import (
    Batches,
    N,
    assert_two_processes_follow_the_run,
    expected,
    make_loader,
    make_run,
    needs_processes_on_the_cpu,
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


def trainer_with_a_restart(folder: str) -> Batches:
    """Return what the Trainer used in 3 epochs, with a restart in the second."""
    before = train(folder, stop=10)
    dist.barrier()
    return before + train(folder)


@needs_processes_on_the_cpu
def test_two_processes_resume_with_their_own_batches(tmp_path: Path) -> None:
    """Each process continues with its own part of the next step."""
    assert_two_processes_follow_the_run(trainer_with_a_restart, tmp_path)
