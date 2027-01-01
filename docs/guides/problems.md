# Solve problems

## Errors

### The previous pass stopped early

```text
--8<-- "tests/usage/output/stopped_early.txt"
```

You left the loop over a `DataLoader` before the epoch ended. The loader may have asked for more batches than you trained on, so only you know where to continue. [Tell the sampler](pytorch.md#leave-an-epoch-early) with `start_from`.

### The rank is required

```text
--8<-- "tests/usage/output/rank_required.txt"
```

`LineageBatchSampler` gives the batches of one rank. In a run with several ranks, [each process says which one it is](pytorch.md#train-on-several-ranks).

### Something divides the batches again

```text
--8<-- "tests/usage/output/divided_again.txt"
```

You passed the loader to `accelerator.prepare` in a training with several processes, or used the `Trainer` in that way. [Prepare the loader](accelerate.md#train-with-accelerate) without dividing it.

### There are too few items for one step

```python
--8<-- "tests/usage/test_problems.py:too_few_items"
```

```text
--8<-- "tests/usage/output/too_few_items.txt"
```

No rank can fill a batch, and `drop_last` leaves out the ones that are not full, so the epoch would be empty. Choose a smaller batch, or keep the last batch with `drop_last=False`.

### The step is before the current layout

```text
--8<-- "tests/usage/output/before_layout.txt"
```

The batch size or the number of ranks changed at step 100, and the stream should start before that. Say with which layout the run continues there:

```python
--8<-- "tests/usage/test_problems.py:go_back"
```

### NumPy is missing

```text
--8<-- "tests/usage/output/no_numpy.txt"
```

`schedule`, `at_batch` and the other lookups of many items need an extra. [Install it](numpy.md).

### The state is refused

A state belongs to one dataset size, seed and version of the order. [When a state is refused](resuming.md#when-a-state-is-refused) shows the errors, and what to do.

## No error, but something is off

### Lineage gives other items than the model saw

Lookups are computed from the parameters, and not recorded. Check these in order:

1. The batches came from this package, and nothing else shuffled the dataset. For example, a Hugging Face dataset was not shuffled first.
2. The step counts batches over all epochs, and not optimizer updates or steps within an epoch.
3. You ask the run that was trained. After loading a state, that is the run that `load_state_dict` returned, or `sampler.run` with PyTorch. The run that you described again doesn't know the steps before the change.
4. The dataset still has its records in the same order.
5. The loader doesn't use `in_order=False`.

### Batches are skipped after a restart

The saved step was that of the stream, which was ahead of the training. [Save the step that was trained](resuming.md#save-the-right-step-when-batches-are-read-ahead).

### An item is used twice in one epoch

By default, a few items are used again when they do not divide equally over the ranks. `when` marks these uses with `padding=True`. [Choose another policy](ranks.md#when-the-items-do-not-divide-equally) if you don't want that.
