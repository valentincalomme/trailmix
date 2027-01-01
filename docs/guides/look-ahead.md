---
render_macros: true
---

# Look ahead

The order of the whole run is known from the start. You can therefore ask which items will be needed soon, and fetch them before the training loop does. This helps most when the data is on slow or remote storage.

`schedule` gives the batches of the coming steps. It needs the extra `numpy`. All examples on this page start with:

```python
--8<-- "tests/usage/test_look_ahead.py:imports"
```

## Remote or local storage

Where the data is decides whether looking ahead is worth it. In [a simulation](../reference/benchmarks.md#look-ahead) with 50 ms of training per batch of 32 items, training waited this long for each batch:

| Storage | Without look-ahead | With look-ahead | Worth it? |
|---|---|---|---|
| Remote, 50 ms per item | {{ "{:.0f}".format(benchmarks.storage["Remote"].without * 1e3) }} ms | {{ "{:.0f}".format(benchmarks.storage["Remote"].ahead * 1e3) }} ms | Yes |
| Fast local disk, 0.1 ms per item | {{ "{:.0f}".format(benchmarks.storage["Fast local disk"].without * 1e3) }} ms | {{ "{:.0f}".format(benchmarks.storage["Fast local disk"].ahead * 1e3) }} ms | Hardly |
| Remote, with too few connections | {{ "{:.0f}".format(benchmarks.storage["Remote, too few connections"].without * 1e3) }} ms | {{ "{:.0f}".format(benchmarks.storage["Remote, too few connections"].ahead * 1e3) }} ms | Partly |

- **Remote storage**, such as a bucket or a network drive, takes a while to answer, however small the item is. Without look-ahead, training waits for that answer in every step. With look-ahead, the waiting happens while the model trains on earlier batches.
- **A fast local disk** answers almost at once, so there is little waiting to hide. Read the items when you need them, and keep the code simple.
- **Too few connections** is a limit on how much you can read per second. Looking ahead does not change that limit. Read more items at the same time, or store them in a smaller form.

A PyTorch `DataLoader` with workers already reads some batches ahead. Look ahead yourself if you have your own loop, or want to fetch files earlier than the loader does.

## Download files before they are needed

The dataset is stored in files of 100 items each. While the loop is at one step, a thread pool downloads the files for the next few steps. Here `download` is your own function that fetches one file:

```python
from concurrent.futures import Future, ThreadPoolExecutor

--8<-- "tests/usage/test_look_ahead.py:prefetch"
```

This example keeps every file. In a long run, remove the files that are not needed soon.

## Find out what an epoch still needs

`end_of_epoch` returns the first step of the next epoch. `schedule` can then list everything that is left:

```python
--8<-- "tests/usage/test_look_ahead.py:still_needed"
```

## Read each batch in file order

The order within a batch rarely matters to a model. Sorting the items puts items of the same file next to each other, so the file is read once:

```python
--8<-- "tests/usage/test_look_ahead.py:file_order"
```

The batch still contains the same items, so lineage stays correct. Only the `slot` in the answer of `when` no longer matches the place in your sorted batch.

## Look past the end of an epoch

A schedule continues into the next epoch by itself:

```python
--8<-- "tests/usage/test_look_ahead.py:epoch_end"
```
