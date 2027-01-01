# Save and resume

All examples on this page start with:

```python
import json

--8<-- "tests/usage/test_resuming.py:imports"
```

## Save the state with the checkpoint

`state_dict` returns a small dictionary that fits in JSON. It is the same on every rank, so saving it once is enough.

```python
--8<-- "tests/usage/test_resuming.py:save"
```

Here `checkpoint` is a `pathlib.Path`.

## Resume

Describe the run again, load the state, and start the stream at the saved step. The next batch is the one that would have come without the interruption:

```python
--8<-- "tests/usage/test_resuming.py:resume"
```

## Save the right step when batches are read ahead

This applies to the PyTorch `DataLoader` with workers too. See [its own guide](pytorch.md#save-and-resume-within-an-epoch).

A data loader usually reads batches before the model needs them. The stream is then further than the training. Save the number of steps the model was trained on, or the batches in between are skipped after a restart:

```python
--8<-- "tests/usage/test_resuming.py:read_ahead"
```

!!! warning

    `stream.state_dict()` describes the batches that were handed out. Use it only if every batch is trained on before the next one is requested.

## Continue with another batch size or number of ranks

Describe the run as it should be from now on, and load the old state. The run remembers both layouts:

```python
--8<-- "tests/usage/test_resuming.py:other_layout"
```

`load_state_dict` returns a new run and leaves the one you described as it was, so keep using the returned one. Only that one knows the steps before the change.

The rest of the epoch is divided in the new way. No item is skipped or repeated because of the change, so each item still has exactly one use in this epoch that is not padding:

```python
--8<-- "tests/usage/test_resuming.py:nothing_skipped"
```

## Go back to an earlier checkpoint

Load the state of the earlier checkpoint. Changes that were made after it are forgotten. Lineage then describes the run that continues, not the abandoned steps. Keep the state of the abandoned run if you still have questions about it.

## Look up lineage from a checkpoint alone

An audit often happens long after training. `from_state_dict` rebuilds the run without the original training code:

```python
--8<-- "tests/usage/test_resuming.py:from_state"
```

## When a state is refused

Loading a state into a run with a different order would silently change the data the model sees. The package raises a `ValueError` instead.

For example, the dataset has grown since the state was saved:

```python
--8<-- "tests/usage/test_resuming.py:other_dataset"
```

```text title="Error"
--8<-- "tests/usage/output/other_dataset.txt"
```

A changed dataset has another order, so this run cannot continue on it. Start a new `TrainingRun` for the new dataset, and keep the old state for questions about the old steps.

### Give the dataset a name

A dataset can also change and keep its size. A state then looks like it fits, but lineage points to other records. Give each version of the dataset a name, and a state of another version is refused:

```python
--8<-- "tests/usage/test_resuming.py:other_name"
```

```text title="Error"
--8<-- "tests/usage/output/other_name.txt"
```

The package does not look at the data itself, so change the name when the data changes. If only the state or only the run has a name, the state is accepted and the name is kept.

### Use the version that saved the state

A state saved with another version of the order gives:

```text title="Error"
--8<-- "tests/usage/output/other_version.txt"
```

Install the version of trailmix that saved the state. [Guarantees and limits](../reference/guarantees.md#the-order-across-versions) explains the version number. The table at the top of the [changelog](https://github.com/valentincalomme/trailmix/blob/main/CHANGELOG.md) lists the versions of the package for each order.
