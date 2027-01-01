"""Whatever the layouts of a run, its lookups agree with a log of what was used."""

import json

from hypothesis import given
from hypothesis import strategies as st

from tests.properties.simulation import Plan, build, plans, simulate
from trailmix import StepItems, TrainingRun

SEEDS = st.integers(0, 2**64 - 1)


@given(case=plans(), seed=SEEDS)
def test_steps_have_the_items_that_were_logged(
    case: tuple[int, Plan], seed: int
) -> None:
    """This is the lookup from a step to its items."""
    n, plan = case
    run = build(n, seed, plan)
    for step, (epoch, batches) in enumerate(simulate(run.permutations, plan)):
        assert run.locate(step) == StepItems(step, epoch, tuple(map(tuple, batches)))


@given(case=plans(), seed=SEEDS)
def test_items_have_the_uses_that_were_logged(
    case: tuple[int, Plan], seed: int
) -> None:
    """This is the lookup from an item to its steps, with nothing extra or missing."""
    n, plan = case
    run = build(n, seed, plan)
    log = simulate(run.permutations, plan)
    logged: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for step, (epoch, batches) in enumerate(log):
        for rank, batch in enumerate(batches):
            for slot, item in enumerate(batch):
                logged.setdefault((item, epoch), []).append((step, rank, slot))

    epochs = range(log[-1][0] + 1 if log else 1)
    for item in range(n):
        for epoch in epochs:
            uses = [use for use in run.when(item, epoch) if use.step < len(log)]
            found = [(use.step, use.rank, use.slot) for use in uses]
            assert found == logged.get((item, epoch), []), f"{item=} {epoch=}"
            assert all(use.epoch == epoch for use in uses), f"{item=} {epoch=}"
            # Only the first use counts. The others fill up the ranks.
            padding = [use.padding for use in uses]
            assert padding == [i > 0 for i in range(len(uses))], f"{item=} {epoch=}"


@given(case=plans(), seed=SEEDS)
def test_a_checkpoint_has_seen_the_uses_before_it(
    case: tuple[int, Plan], seed: int
) -> None:
    """`uses` collects the epochs, and stops at the right step in the last one."""
    n, plan = case
    run = build(n, seed, plan)
    log = simulate(run.permutations, plan)
    epochs = range(log[-1][0] + 1 if log else 1)
    for item in range(n):
        uses = [use for epoch in epochs for use in run.when(item, epoch)]
        for stop in {0, len(log) // 2, len(log)}:
            before = tuple(use for use in uses if use.step < stop)
            assert run.uses(item, stop) == before, f"{item=} {stop=}"


@given(case=plans(), seed=SEEDS)
def test_epochs_start_and_end_as_logged(case: tuple[int, Plan], seed: int) -> None:
    """A layout can change within an epoch, which moves the end of it."""
    n, plan = case
    # Enough extra steps to finish the last epoch.
    plan = [*plan, (plan[-1][0], n)]
    run = build(n, seed, plan)
    epochs = [epoch for epoch, _ in simulate(run.permutations, plan)]
    for step, epoch in enumerate(epochs):
        assert run.epoch_of(step) == epoch, f"{step=}"
        assert run.start_of_epoch(epoch) == epochs.index(epoch), f"{step=}"
        if epoch < epochs[-1]:
            assert run.end_of_epoch(step) == epochs.index(epoch + 1), f"{step=}"


@given(case=plans(), seed=SEEDS)
def test_a_saved_state_restores_the_whole_run(
    case: tuple[int, Plan], seed: int
) -> None:
    """The state goes through JSON, as in a checkpoint."""
    n, plan = case
    run = build(n, seed, plan)
    step = sum(steps for _, steps in plan)
    state = json.loads(json.dumps(run.state_dict(step)))
    assert TrainingRun.from_state_dict(state) == run
