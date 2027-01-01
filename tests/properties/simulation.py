"""A training run that is carried out with lists, to compare the lookups with.

It has no arithmetic in common with the package, so both can't make the same mistake.
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict

from hypothesis import strategies as st

from trailmix import BatchLayout, EpochPermutations, TrainingRun

Batches = list[list[int]]
"""One batch for each rank."""

Plan = Sequence[tuple[BatchLayout, int]]
"""The layouts of a run, each with its number of steps."""


def divide(order: Sequence[int], used: int, layout: BatchLayout) -> list[Batches]:
    """Return the steps for the rest of an epoch."""
    ranks, size = layout.world_size, layout.batch_size
    items = list(order[used:])
    if layout.remainder == "drop":
        while len(items) % ranks:
            items.pop()
    if layout.remainder == "pad":
        extra = 0
        while len(items) % ranks:
            items.append(order[extra % len(order)])
            extra += 1
    per_rank = [items[rank::ranks] for rank in range(ranks)]
    steps: list[Batches] = []
    while True:
        step = [rank_items[:size] for rank_items in per_rank]
        if layout.drop_last:
            step = [batch if len(batch) == size else [] for batch in step]
        if not any(step):
            return steps
        steps.append(step)
        per_rank = [rank_items[size:] for rank_items in per_rank]


def simulate(permutations: EpochPermutations, plan: Plan) -> list[tuple[int, Batches]]:
    """Train with each layout in turn, and log the epoch and batches of every step."""
    log: list[tuple[int, Batches]] = []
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


def build(n: int, seed: int, plan: Iterable[tuple[BatchLayout, int]]) -> TrainingRun:
    """Return the run that has the same layouts as the plan."""
    run = TrainingRun(n, seed, batch_size=1)
    step = 0
    for layout, number_of_steps in plan:
        run = run.resume(step, **asdict(layout))
        step += number_of_steps
    return run


@st.composite
def plans(draw: st.DrawFn) -> tuple[int, Plan]:
    """Return a number of items, and up to four layouts that can divide them."""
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
