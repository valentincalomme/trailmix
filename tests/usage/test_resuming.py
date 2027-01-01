"""Examples for the guide on saving and resuming."""

import json
from pathlib import Path

import pytest

# --8<-- [start:imports]
from trailmix import TrainingRun

# --8<-- [end:imports]

OUTPUT = Path(__file__).parent / "output"


def test_save_and_resume(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sampler.json"

    # --8<-- [start:save]
    run = TrainingRun(n=1000, seed=42, batch_size=4)
    stream = run.stream()
    for _ in range(100):
        next(stream)

    checkpoint.write_text(json.dumps(stream.state_dict()))
    # --8<-- [end:save]

    expected = next(stream)

    # --8<-- [start:resume]
    state = json.loads(checkpoint.read_text())

    run = TrainingRun(n=1000, seed=42, batch_size=4)
    run = run.load_state_dict(state)
    stream = run.stream(start_step=state["step"])

    assert stream.step == 100
    # --8<-- [end:resume]
    assert next(stream) == expected


def test_save_the_step_that_was_trained() -> None:
    # --8<-- [start:read_ahead]
    run = TrainingRun(n=1000, seed=42, batch_size=4)
    stream = run.stream()
    prefetched = [next(stream) for _ in range(10)]
    trained_steps = 3  # The other 7 batches are still waiting.

    state = run.state_dict(step=trained_steps)

    resumed = run.load_state_dict(state).stream(start_step=state["step"])
    assert next(resumed) == prefetched[3]
    # --8<-- [end:read_ahead]


def test_resume_on_other_hardware() -> None:
    # --8<-- [start:other_layout]
    old_run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)
    state = old_run.state_dict(step=100)

    run = TrainingRun(n=1000, seed=42, batch_size=8, world_size=3)
    run = run.load_state_dict(state)
    stream = run.stream(rank=0, start_step=state["step"])

    assert len(next(stream)) == 8
    assert run.locate(step=99) == old_run.locate(step=99)
    assert len(run.locate(step=100).batches) == 3
    # --8<-- [end:other_layout]

    # --8<-- [start:nothing_skipped]
    for item in range(1000):
        uses = [use for use in run.when(item, epoch=0) if not use.padding]
        assert len(uses) == 1
    # --8<-- [end:nothing_skipped]


def test_look_up_lineage_from_a_checkpoint_alone() -> None:
    state = TrainingRun(n=1000, seed=42, batch_size=4).state_dict(step=500)

    # --8<-- [start:from_state]
    run = TrainingRun.from_state_dict(state)

    assert run.locate(step=120).batches == ((409, 170, 998, 841),)
    # --8<-- [end:from_state]


def test_a_state_of_another_dataset_is_refused() -> None:
    state = TrainingRun(n=1000, seed=42, batch_size=4).state_dict(step=500)

    # --8<-- [start:other_dataset]
    grown = TrainingRun(n=1200, seed=42, batch_size=4)

    with pytest.raises(ValueError, match="the state has n=1000") as error:
        grown.load_state_dict(state)
    # --8<-- [end:other_dataset]
    assert str(error.value) == (OUTPUT / "other_dataset.txt").read_text().strip()


def test_a_state_of_a_dataset_with_another_name_is_refused() -> None:
    old = TrainingRun(n=1000, seed=42, batch_size=4, dataset="wiki-2026-11")
    state = old.state_dict(step=500)

    # --8<-- [start:other_name]
    run = TrainingRun(n=1000, seed=42, batch_size=4, dataset="wiki-2026-12")

    with pytest.raises(ValueError, match="wiki-2026-11") as error:
        run.load_state_dict(state)
    # --8<-- [end:other_name]
    assert str(error.value) == (OUTPUT / "other_name.txt").read_text().strip()


def test_a_state_of_another_order_is_refused() -> None:
    state = TrainingRun(n=1000, seed=42, batch_size=4).state_dict(step=500)
    state["algo_version"] = 999

    with pytest.raises(ValueError, match="algo_version 999") as error:
        TrainingRun.from_state_dict(state)
    assert str(error.value) == (OUTPUT / "other_version.txt").read_text().strip()


def test_the_state_format() -> None:
    run = TrainingRun(
        n=1000, seed=42, batch_size=4, world_size=2, dataset="wiki-2026-12"
    )
    run = run.resume(100, batch_size=8, world_size=3)

    saved = json.loads((OUTPUT / "state.json").read_text())
    assert run.state_dict(step=150) == saved
