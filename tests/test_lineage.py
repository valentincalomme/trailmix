import json
from collections import Counter
from itertools import islice
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trailmix import (
    BatchLayout,
    ItemUse,
    PermutationStream,
    StepItems,
    TrainingRun,
)

Step = tuple[int, list[list[int]]]


def divide(order: list[int], used: int, layout: BatchLayout) -> list[list[list[int]]]:
    """Build the steps for the rest of an epoch from lists, without arithmetic."""
    ranks, size = layout.world_size, layout.batch_size
    items = order[used:]
    if layout.remainder == "drop":
        while len(items) % ranks:
            items.pop()
    if layout.remainder == "pad":
        extra = 0
        while len(items) % ranks:
            items.append(order[extra % len(order)])
            extra += 1
    per_rank = [items[rank::ranks] for rank in range(ranks)]
    steps: list[list[list[int]]] = []
    while True:
        step = [rank_items[:size] for rank_items in per_rank]
        if layout.drop_last:
            step = [batch if len(batch) == size else [] for batch in step]
        if not any(step):
            return steps
        steps.append(step)
        per_rank = [rank_items[size:] for rank_items in per_rank]


def simulate(
    permutations: PermutationStream, plan: list[tuple[BatchLayout, int]]
) -> list[Step]:
    """Train with each layout for a number of steps, and log what was used."""
    log: list[Step] = []
    epoch, used = 0, 0
    for layout, number_of_steps in plan:
        for _ in range(number_of_steps):
            while True:
                order = [permutations.at(epoch, i) for i in range(permutations.n)]
                steps = divide(order, used, layout)
                if steps:
                    break
                epoch, used = epoch + 1, 0
            log.append((epoch, steps[0]))
            if len(steps) == 1:
                epoch, used = epoch + 1, 0
            else:
                used += sum(map(len, steps[0]))
    return log


def build(n: int, seed: int, plan: list[tuple[BatchLayout, int]]) -> TrainingRun:
    first = plan[0][0]
    run = TrainingRun(n, seed, **as_arguments(first))
    step = 0
    for layout, number_of_steps in plan:
        run = run.resume(step, **as_arguments(layout))
        step += number_of_steps
    return run


def as_arguments(layout: BatchLayout) -> dict[str, Any]:
    return {
        "batch_size": layout.batch_size,
        "world_size": layout.world_size,
        "remainder": layout.remainder,
        "drop_last": layout.drop_last,
    }


@st.composite
def plans(draw: st.DrawFn) -> tuple[int, list[tuple[BatchLayout, int]]]:
    n = draw(st.integers(1, 40))
    layouts = st.builds(
        BatchLayout,
        batch_size=st.integers(1, 6),
        world_size=st.integers(1, 6),
        remainder=st.sampled_from(["pad", "drop", "uneven"]),
        drop_last=st.booleans(),
    ).filter(lambda layout: layout.steps(n) > 0)
    steps = st.integers(0, 12)
    return n, draw(st.lists(st.tuples(layouts, steps), min_size=1, max_size=4))


@given(case=plans(), seed=st.integers(0, 2**64 - 1))
def test_lookups_agree_with_a_logged_run(
    case: tuple[int, list[tuple[BatchLayout, int]]], seed: int
) -> None:
    n, plan = case
    run = build(n, seed, plan)
    log = simulate(run.permutations, plan)

    logged: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for step, (epoch, batches) in enumerate(log):
        assert run.locate(step) == StepItems(step, epoch, tuple(map(tuple, batches)))
        for rank, batch in enumerate(batches):
            for slot, item in enumerate(batch):
                logged.setdefault((item, epoch), []).append((step, rank, slot))

    last_epoch = log[-1][0] if log else 0
    for item in range(n):
        for epoch in range(last_epoch + 1):
            uses = [use for use in run.when(item, epoch) if use.step < len(log)]
            assert all(use.epoch == epoch for use in uses)
            assert [(u.step, u.rank, u.slot) for u in uses] == logged.get(
                (item, epoch), []
            )
            assert [use.padding for use in uses] == [i > 0 for i in range(len(uses))]
        for stop in {0, len(log) // 2, len(log)}:
            assert run.uses(item, stop) == tuple(
                use
                for epoch in range(last_epoch + 1)
                for use in run.when(item, epoch)
                if use.step < stop
            )


@given(case=plans(), seed=st.integers(0, 2**64 - 1))
def test_epochs_end_where_a_logged_run_says(
    case: tuple[int, list[tuple[BatchLayout, int]]], seed: int
) -> None:
    n, plan = case
    # Enough extra steps to finish the last epoch.
    plan = [*plan, (plan[-1][0], n)]
    run = build(n, seed, plan)
    epochs = [epoch for epoch, _ in simulate(run.permutations, plan)]
    for step, epoch in enumerate(epochs):
        assert run.epoch_of(step) == epoch
        if epoch < epochs[-1]:
            assert run.end_of_epoch(step) == epochs.index(epoch + 1)


@given(case=plans(), seed=st.integers(0, 2**64 - 1))
def test_state_restores_every_lookup(
    case: tuple[int, list[tuple[BatchLayout, int]]], seed: int
) -> None:
    n, plan = case
    run = build(n, seed, plan)
    step = sum(steps for _, steps in plan)
    state = json.loads(json.dumps(run.state_dict(step)))
    assert TrainingRun.from_state_dict(state) == run


def test_a_change_within_an_epoch_uses_every_item_once() -> None:
    before = TrainingRun(1000, seed=1, batch_size=8, world_size=4)
    after = before.resume(10, batch_size=5, world_size=2)
    first_epoch = [
        item
        for step in range(10 + (1000 - 320) // 10)
        for batch in after.locate(step).batches
        for item in batch
    ]
    assert sorted(first_epoch) == list(range(1000))
    assert [after.locate(s) for s in range(10)] == [before.locate(s) for s in range(10)]
    assert after.locate(10) != before.locate(10)


def test_the_remainder_policies() -> None:
    def batch_sizes(**options: Any) -> list[list[int]]:
        run = TrainingRun(10, seed=1, batch_size=2, world_size=4, **options)
        epoch = [run.locate(step) for step in range(4)]
        return [[len(b) for b in s.batches] for s in epoch if s.epoch == 0]

    assert batch_sizes(remainder="pad") == [[2, 2, 2, 2], [1, 1, 1, 1]]
    assert batch_sizes(remainder="uneven") == [[2, 2, 2, 2], [1, 1, 0, 0]]
    assert batch_sizes(remainder="drop") == [[2, 2, 2, 2]]
    assert batch_sizes(remainder="pad", drop_last=True) == [[2, 2, 2, 2]]


def test_padded_and_dropped_items() -> None:
    padded = TrainingRun(10, seed=1, batch_size=2, world_size=4)
    counts = Counter(len(padded.when(item, epoch=0)) for item in range(10))
    assert counts == {1: 8, 2: 2}
    repeated = padded.permutations.at(0, 0)
    assert padded.when(repeated, epoch=0) == (
        ItemUse(step=0, epoch=0, rank=0, slot=0, padding=False),
        ItemUse(step=1, epoch=0, rank=2, slot=0, padding=True),
    )

    dropped = TrainingRun(10, seed=1, batch_size=2, world_size=4, remainder="drop")
    assert Counter(len(dropped.when(i, epoch=0)) for i in range(10)) == {1: 8, 0: 2}


def test_going_back_to_an_earlier_step_forgets_later_changes() -> None:
    run = TrainingRun(1000, seed=1, batch_size=8)
    changed = run.resume(10, batch_size=5).resume(20, batch_size=3)
    assert [s.start_step for s in changed.segments] == [0, 10, 20]
    assert changed.resume(15, batch_size=5) == run.resume(10, batch_size=5)
    assert changed.resume(5, batch_size=8) == run
    assert changed.resume(0, batch_size=3) == TrainingRun(1000, 1, batch_size=3)


def test_far_away_steps_and_large_datasets_are_direct() -> None:
    run = TrainingRun(10**12, seed=1, batch_size=32, world_size=8)
    run = run.resume(10**11, world_size=3)
    batches = run.locate(10**13).batches
    use = run.when(batches[2][31], epoch=run.locate(10**13).epoch)
    assert [(u.step, u.rank, u.slot) for u in use] == [(10**13, 2, 31)]


def test_orders_do_not_depend_on_the_number_of_ranks() -> None:
    def order(world_size: int) -> list[int]:
        run = TrainingRun(64, 5, batch_size=8 // world_size, world_size=world_size)
        steps = [run.locate(step) for step in range(8)]
        return [i for s in steps for slot in zip(*s.batches, strict=True) for i in slot]

    assert order(1) == order(2) == order(8)
    assert order(1) == [PermutationStream(64, 5).at(0, i) for i in range(64)]


# Like the values in test_golden.py: a change here needs a new ALGO_VERSION.
def test_division_over_ranks_has_not_changed() -> None:
    run = TrainingRun(10, seed=42, batch_size=2, world_size=2, rounds=8)
    assert run.locate(0).batches == ((3, 6), (0, 7))
    assert run.locate(2).batches == ((8,), (9,))


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": 0},
        {"batch_size": 1, "world_size": 0},
        {"batch_size": 1, "remainder": "wrap"},
        {"batch_size": 11, "drop_last": True},
        {"batch_size": 1, "world_size": 11, "remainder": "drop"},
    ],
)
def test_rejects_unusable_layouts(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TrainingRun(10, seed=1, **options)
    with pytest.raises(ValueError):
        TrainingRun(10, seed=1, batch_size=1).resume(3, **options)


def test_rejects_lookups_outside_the_run() -> None:
    run = TrainingRun(10, seed=1, batch_size=2, world_size=2)
    with pytest.raises(IndexError, match="step"):
        run.locate(-1)
    with pytest.raises(IndexError, match="step"):
        run.resume(-1)
    with pytest.raises(IndexError, match="rank"):
        run.resume(3, world_size=1).batch(3, rank=1)
    with pytest.raises(ValueError, match="item"):
        run.when(10, epoch=0)
    with pytest.raises(ValueError, match="epoch"):
        run.when(1, epoch=-1)


def test_stream_gives_the_batches_of_its_rank() -> None:
    run = TrainingRun(10, seed=1, batch_size=2, world_size=2)
    for rank in range(2):
        batches = list(islice(run.stream(rank), 12))
        assert batches == [run.locate(step).batches[rank] for step in range(12)]
