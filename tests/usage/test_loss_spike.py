"""The tutorial: find the record behind a loss spike. The steps share one session."""

# --8<-- [start:imports]
from trailmix import TrainingRun

# --8<-- [end:imports]


def test_find_the_record_behind_a_loss_spike() -> None:
    # --8<-- [start:dataset]
    readings = [(x / 100, 2 * x / 100) for x in range(200)]
    readings[137] = (1.37, 50.0)  # Should have been (1.37, 2.74).
    # --8<-- [end:dataset]

    # --8<-- [start:train]
    run = TrainingRun(n=len(readings), seed=42, batch_size=4)
    stream = run.stream()
    weight = 0.0
    losses = []

    while stream.step < 150:
        batch = [readings[item] for item in next(stream)]
        errors = [weight * x - y for x, y in batch]
        losses.append(sum(error**2 for error in errors) / len(batch))
        gradient = sum(error * x for error, (x, _) in zip(errors, batch, strict=True))
        weight -= 0.05 * gradient / len(batch)
    # --8<-- [end:train]

    # --8<-- [start:spike]
    spike = losses.index(max(losses))

    assert spike == 20
    assert round(losses[19], 2) == 0.37
    assert round(losses[20], 2) == 576.36
    # --8<-- [end:spike]

    # --8<-- [start:locate]
    used = run.locate(step=spike)

    assert used.batches == ((98, 97, 195, 137),)
    # --8<-- [end:locate]

    # --8<-- [start:inspect]
    records = {item: readings[item] for item in used.batches[0]}

    assert records == {
        98: (0.98, 1.96),
        97: (0.97, 1.94),
        195: (1.95, 3.9),
        137: (1.37, 50.0),
    }
    # --8<-- [end:inspect]

    # --8<-- [start:uses]
    uses = run.uses(item=137, before_step=150)

    assert [use.step for use in uses] == [20, 85, 108]
    assert all(losses[use.step] > 500 for use in uses)
    # --8<-- [end:uses]

    # --8<-- [start:checkpoints]
    checkpoints = [15, 30, 45, 60, 75]
    first_use = uses[0].step

    clean = [step for step in checkpoints if step <= first_use]
    assert clean == [15]
    # --8<-- [end:checkpoints]
    assert clean == [step for step in checkpoints if not run.uses(137, step)]
