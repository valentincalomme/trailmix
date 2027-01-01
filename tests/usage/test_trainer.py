"""Examples for the guide on Accelerate and the Trainer of Hugging Face."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
if not pytest.importorskip("transformers").utils.is_torch_available():
    pytest.skip("transformers needs a later PyTorch", allow_module_level=True)

# --8<-- [start:imports]
import torch
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, Dataset, TensorDataset

# --8<-- [end:imports]
# --8<-- [start:trainer_imports]
from transformers import Trainer, TrainingArguments

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

# --8<-- [end:trainer_imports]


class Records(Dataset[dict[str, torch.Tensor]]):
    """Examples with names, which the Trainer passes to the model."""

    def __init__(self, columns: dict[str, torch.Tensor]) -> None:
        """Hold the columns."""
        self.columns = columns

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one example."""
        return {name: column[index] for name, column in self.columns.items()}

    def __len__(self) -> int:
        """Return the number of examples."""
        return len(self.columns["x"])


class Line(torch.nn.Module):
    """A model that gives its loss, as the Trainer expects."""

    def __init__(self) -> None:
        """Start with random weights."""
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"loss": (self.layer(x) - labels).square().mean()}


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


def test_train_with_the_trainer(tmp_path: Path) -> None:
    x = torch.linspace(0, 1, 100).unsqueeze(1)
    dataset = Records({"x": x, "labels": 2 * x})

    # --8<-- [start:trainer]
    class LineageTrainer(Trainer):
        def get_train_dataloader(self) -> DataLoader:
            run = TrainingRun(
                n=len(dataset),
                seed=42,
                batch_size=self.args.per_device_train_batch_size,
                world_size=self.args.world_size,
            )
            sampler = LineageBatchSampler(run, rank=self.args.process_index)
            return prepare_data_loader(
                DataLoader(
                    dataset, batch_sampler=sampler, collate_fn=self.data_collator
                ),
                self.accelerator.device,
                num_processes=1,
                process_index=0,
                put_on_device=True,
            )

    # --8<-- [end:trainer]

    def make_trainer(epochs: int) -> Trainer:
        arguments = TrainingArguments(
            output_dir=str(tmp_path),
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            save_strategy="epoch",
            use_cpu=True,
            report_to=[],
        )
        return LineageTrainer(Line(), arguments, train_dataset=dataset)

    trainer = make_trainer(epochs=1)
    trainer.train()
    assert trainer.state.global_step == 13

    trainer = make_trainer(epochs=2)
    # --8<-- [start:resume]
    trainer.train(resume_from_checkpoint=True)
    # --8<-- [end:resume]
    assert trainer.state.global_step == 26
