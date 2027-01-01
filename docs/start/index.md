# Quick start

You describe a training run, train with its batches, and can then ask what happened at any step.

## Install

!!! note "Not on PyPI yet"

    Until version 0.1.0 is there, use `uv add git+https://github.com/valentincalomme/trailmix`.

=== "uv"

    ```sh
    uv add trailmix
    ```

=== "pip"

    ```sh
    pip install trailmix
    ```

The package needs Python 3.11 or newer. The core has no dependencies. Two extras add more:

| Extra | Adds |
|---|---|
| `trailmix[numpy]` | [Fast lookups of many items](../guides/numpy.md) and [look-ahead](../guides/look-ahead.md) |
| `trailmix[torch]` | The same, and [a batch sampler for PyTorch](../guides/pytorch.md) |

## Describe the run

A `TrainingRun` needs the number of items in the dataset, a seed and a batch size. Creating one is instant, whatever the size of the dataset.

`locate` returns the items used at a step:

```python
--8<-- "tests/usage/test_quick_start.py:imports"
--8<-- "tests/usage/test_quick_start.py:locate"
```

An item is a number from 0 to `n - 1`, the index of a record in your dataset. Steps and epochs count from 0. `batches` holds one batch per rank, so a run on one device has one batch.

## Ask when an item was used

```python
--8<-- "tests/usage/test_quick_start.py:when"
```

`when` returns a tuple, because an item can be used [more than once or not at all](../guides/ranks.md#when-the-items-do-not-divide-equally) in an epoch if the items do not divide equally over the ranks.

## Ask what a checkpoint has seen

`uses` returns every use before a given step. A checkpoint saved after 40 steps has not seen item 11:

```python
--8<-- "tests/usage/test_quick_start.py:uses"
```

## Train with it

The answers are only true if training used the same batches. `stream` gives them in order, epoch after epoch, without end:

```python
--8<-- "tests/usage/test_quick_start.py:train"
```

The dataset must be able to return a record by its index, as a list, an Arrow table or a memory-mapped array can.

## Next

- [Tutorial](tutorial.md): the same steps on a small model with a faulty record.
- [Save and resume](../guides/resuming.md): continue after a restart without changing the order.
- [Use it with PyTorch](../guides/pytorch.md): connect a run to a `DataLoader`.
- [Train on several ranks](../guides/ranks.md): distributed training.
