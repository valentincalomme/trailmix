"""Examples for the guide on Hugging Face datasets."""

import pytest

pytest.importorskip("datasets")
pytest.importorskip("torch")

# --8<-- [start:imports]
from datasets import Dataset
from torch.utils.data import DataLoader

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

# --8<-- [end:imports]


def test_train_on_a_dataset_without_shuffling_it() -> None:
    # --8<-- [start:loader]
    articles = Dataset.from_dict({"text": [f"Article {i}" for i in range(1000)]})
    run = TrainingRun(n=len(articles), seed=42, batch_size=8)
    loader = DataLoader(articles, batch_sampler=LineageBatchSampler(run))

    texts = [text for batch in loader for text in batch["text"]]

    assert len(set(texts)) == 1000
    # --8<-- [end:loader]


def test_show_the_articles_of_one_step() -> None:
    articles = Dataset.from_dict({"text": [f"Article {i}" for i in range(1000)]})

    # --8<-- [start:step]
    run = TrainingRun(n=len(articles), seed=42, batch_size=3)

    used = articles[list(run.batch(step=48_213, rank=0))]

    assert used["text"] == [f"Article {i}" for i in run.batch(48_213, rank=0)]
    # --8<-- [end:step]
