"""The errors that the page about problems explains."""

import re
import sys
from pathlib import Path

import pytest

from trailmix import SeekablePermutation, TrainingRun

OUTPUT = Path(__file__).parent / "output"


def shown(name: str) -> str:
    """Return a pattern for exactly the error that the page shows."""
    text = (OUTPUT / f"{name}.txt").read_text(encoding="utf-8").strip()
    return f"^{re.escape(text)}$"


def test_too_few_items_for_a_step() -> None:
    with pytest.raises(ValueError, match=shown("too_few_items")):
        # --8<-- [start:too_few_items]
        TrainingRun(n=10, seed=42, batch_size=8, world_size=2, drop_last=True)
        # --8<-- [end:too_few_items]


def test_a_stream_that_starts_before_the_current_layout() -> None:
    run = TrainingRun(n=1000, seed=42, batch_size=4).resume(100, batch_size=8)

    with pytest.raises(ValueError, match=shown("before_layout")):
        run.stream(start_step=40)

    # --8<-- [start:go_back]
    earlier = run.resume(40, batch_size=4)
    stream = earlier.stream(start_step=40)
    # --8<-- [end:go_back]
    assert next(stream) == run.batch(40, rank=0)


def test_many_lookups_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "trailmix._arrays", raising=False)

    with pytest.raises(ImportError, match=shown("no_numpy")):
        SeekablePermutation(n=1000, seed=42).at_batch([1, 2, 3])


def test_a_sampler_without_a_rank() -> None:
    pytest.importorskip("torch")
    from trailmix.torch import LineageBatchSampler

    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    with pytest.raises(ValueError, match=shown("rank_required")):
        LineageBatchSampler(run)


def test_a_pass_that_stopped_early() -> None:
    pytest.importorskip("torch")
    from trailmix.torch import LineageBatchSampler

    sampler = LineageBatchSampler(TrainingRun(n=1000, seed=42, batch_size=4))
    next(iter(sampler))

    with pytest.raises(RuntimeError, match=shown("stopped_early")):
        next(iter(sampler))


def test_a_loader_that_is_divided_again() -> None:
    pytest.importorskip("accelerate")
    from accelerate.data_loader import prepare_data_loader
    from torch import arange
    from torch.utils.data import DataLoader, TensorDataset

    from trailmix.torch import LineageBatchSampler

    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)
    sampler = LineageBatchSampler(run, rank=0)
    loader = DataLoader(TensorDataset(arange(1000)), batch_sampler=sampler)

    with pytest.raises(RuntimeError, match=shown("divided_again")):
        prepare_data_loader(loader, num_processes=2, process_index=0)
