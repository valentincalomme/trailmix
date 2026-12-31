"""The errors that the page about problems explains."""

import sys
from pathlib import Path

import pytest

from trailmix import SeekablePermutation, TrainingRun

OUTPUT = Path(__file__).parent / "output"


def shown(name: str) -> str:
    """Return an error as the page shows it."""
    return (OUTPUT / f"{name}.txt").read_text("utf-8").strip()


def test_too_few_items_for_a_step() -> None:
    with pytest.raises(ValueError) as error:
        # --8<-- [start:too_few_items]
        TrainingRun(n=10, seed=42, batch_size=8, world_size=2, drop_last=True)
        # --8<-- [end:too_few_items]
    assert str(error.value) == shown("too_few_items")


def test_a_stream_that_starts_before_the_current_layout() -> None:
    run = TrainingRun(n=1000, seed=42, batch_size=4).resume(100, batch_size=8)

    with pytest.raises(ValueError) as error:
        run.stream(start_step=40)
    assert str(error.value) == shown("before_layout")

    # --8<-- [start:go_back]
    earlier = run.resume(40, batch_size=4)
    stream = earlier.stream(start_step=40)
    # --8<-- [end:go_back]
    assert next(stream) == run.batch(40, rank=0)


def test_many_lookups_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "trailmix.arrays", raising=False)

    with pytest.raises(ImportError) as error:
        SeekablePermutation(n=1000, seed=42).at_batch([1, 2, 3])
    assert str(error.value) == shown("no_numpy")


def test_a_sampler_without_a_rank() -> None:
    pytest.importorskip("torch")
    from trailmix.torch import LineageBatchSampler

    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    with pytest.raises(ValueError) as error:
        LineageBatchSampler(run)
    assert str(error.value) == shown("rank_required")


def test_a_pass_that_stopped_early() -> None:
    pytest.importorskip("torch")
    from trailmix.torch import LineageBatchSampler

    sampler = LineageBatchSampler(TrainingRun(n=1000, seed=42, batch_size=4))
    next(iter(sampler))

    with pytest.raises(RuntimeError) as error:
        next(iter(sampler))
    assert str(error.value) == shown("stopped_early")
