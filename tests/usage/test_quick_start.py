"""Examples for the quick start page."""

# --8<-- [start:imports]
from trailmix import TrainingRun

# --8<-- [end:imports]


def test_which_items_were_used_at_a_step() -> None:
    # --8<-- [start:locate]
    run = TrainingRun(n=1000, seed=42, batch_size=4)

    used = run.locate(step=120)

    assert used.epoch == 0
    assert used.batches == ((409, 170, 998, 841),)
    # --8<-- [end:locate]


def test_when_an_item_was_used() -> None:
    run = TrainingRun(n=1000, seed=42, batch_size=4)

    # --8<-- [start:when]
    (use,) = run.when(item=11, epoch=0)

    assert use.step == 78
    assert 11 in run.locate(step=78).batches[0]
    # --8<-- [end:when]


def test_whether_a_checkpoint_has_seen_an_item() -> None:
    run = TrainingRun(n=1000, seed=42, batch_size=4)

    # --8<-- [start:uses]
    assert run.uses(item=11, before_step=40) == ()

    steps = [use.step for use in run.uses(item=11, before_step=1000)]
    assert steps == [78, 439, 595, 941]
    # --8<-- [end:uses]


def test_train_with_the_batches_of_a_run() -> None:
    dataset = [f"document {i}" for i in range(1000)]
    trained_on: list[list[str]] = []

    def train(batch: list[str]) -> None:
        trained_on.append(batch)

    # --8<-- [start:train]
    run = TrainingRun(n=len(dataset), seed=42, batch_size=4)
    stream = run.stream()

    while stream.step < 500:
        batch = [dataset[item] for item in next(stream)]
        train(batch)
    # --8<-- [end:train]

    assert trained_on[120] == [dataset[item] for item in (409, 170, 998, 841)]
    first_epoch = [text for batch in trained_on[:250] for text in batch]
    assert sorted(first_epoch) == sorted(dataset)
