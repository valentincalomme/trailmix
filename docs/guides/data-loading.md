# Write your own loader

With PyTorch, use [the batch sampler](pytorch.md) instead. This page is for other frameworks and for loops of your own.

Reading records is often slower than training on them. Because any batch can be computed directly, several workers can read ahead without sharing a queue of indices.

All examples on this page start with:

```python
--8<-- "tests/usage/test_data_loading.py:imports"
```

## What the dataset needs

trailmix returns indices from 0 to `n - 1`. The dataset must be able to return a record by its index: a list, a memory-mapped array, an Arrow table or an indexed database. It does not work for data that can only be read from start to end.

Reading in random order can be slower than reading in sequence, especially from compressed or chunked files. This is true for every full shuffle, not only for this one.

## Read ahead with threads

`batch` can be called for any step from any thread. This loop reads 8 batches at the same time and trains on them in order:

```python
from concurrent.futures import ThreadPoolExecutor

--8<-- "tests/usage/test_data_loading.py:threads"
```

To know the coming items several steps in advance, see [Look ahead](look-ahead.md).

If you save a checkpoint, [save the step that was trained](resuming.md#save-the-right-step-when-batches-are-read-ahead).

## Divide batches over worker processes

`for_worker` gives each loader process its own part. Workers take turns in whole batches:

```python
--8<-- "tests/usage/test_data_loading.py:workers"
```

Take one batch from each worker in turn, and you have the same batches as with a single process. The number of workers therefore has no effect on lineage and is not part of the state.

`for_worker` does not move the stream itself forward. Save the state with `run.state_dict(step)`.

Runs, permutations and streams can be pickled, so they can be sent to a worker process.

## Read single items

If your loader makes its own batches, use the order without the division into batches:

```python
--8<-- "tests/usage/test_data_loading.py:single_items"
```

In this stream a step is one item, not one batch.
