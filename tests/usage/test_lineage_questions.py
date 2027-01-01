"""Examples for the lineage guide."""

# --8<-- [start:imports]
from trailmix import ItemUse, TrainingRun

# --8<-- [end:imports]


def test_the_batches_of_all_ranks() -> None:
    # --8<-- [start:ranks]
    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    used = run.locate(step=120)

    assert used.batches[0] == (582, 599, 900, 873)
    assert used.batches[1] == (795, 804, 668, 544)
    assert run.batch(step=120, rank=1) == used.batches[1]
    # --8<-- [end:ranks]


def test_where_exactly_an_item_was_used() -> None:
    run = TrainingRun(n=1000, seed=42, batch_size=4, world_size=2)

    # --8<-- [start:use]
    assert run.when(item=804, epoch=0) == (
        ItemUse(step=120, epoch=0, rank=1, slot=1, padding=False),
    )
    # --8<-- [end:use]


def test_an_item_can_be_used_twice_as_padding() -> None:
    # --8<-- [start:padding]
    run = TrainingRun(n=10, seed=42, batch_size=2, world_size=4)

    first, second = run.when(item=7, epoch=0)

    assert (first.step, first.rank, first.padding) == (0, 1, False)
    assert (second.step, second.rank, second.padding) == (1, 3, True)
    # --8<-- [end:padding]


def test_an_item_can_be_left_out_of_an_epoch() -> None:
    # --8<-- [start:dropped]
    run = TrainingRun(n=10, seed=42, batch_size=2, world_size=4, remainder="drop")

    assert run.when(item=3, epoch=0) == ()
    # --8<-- [end:dropped]


def test_which_checkpoints_were_exposed_to_removed_records() -> None:
    # --8<-- [start:removal]
    run = TrainingRun(n=1000, seed=42, batch_size=4)
    checkpoints = [50, 100, 150, 200]
    removal_request = [409, 688]

    exposed = {
        item: [step for step in checkpoints if run.uses(item, before_step=step)]
        for item in removal_request
    }

    assert exposed == {409: [150, 200], 688: [200]}
    # --8<-- [end:removal]


def test_whether_evaluation_records_were_trained_on() -> None:
    # --8<-- [start:contamination]
    run = TrainingRun(n=1000, seed=42, batch_size=4)
    copied_from_evaluation_set = range(990, 1000)

    seen = [
        item for item in copied_from_evaluation_set if run.uses(item, before_step=100)
    ]

    assert seen == [991, 992, 995, 999]
    # --8<-- [end:contamination]


def test_the_first_step_at_which_two_runs_differ() -> None:
    # --8<-- [start:compare]
    baseline = TrainingRun(n=1000, seed=42, batch_size=4)
    candidate = baseline.resume(300, batch_size=8)

    differs_at = next(
        step for step in range(1000) if baseline.locate(step) != candidate.locate(step)
    )

    assert differs_at == 300
    # --8<-- [end:compare]
