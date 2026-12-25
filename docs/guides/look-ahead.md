# Look ahead

The order of the whole run is known from the start. You can therefore ask which items will be needed soon, and fetch them before the training loop does. This helps most when the data is on slow or remote storage.

`schedule` gives the batches of the coming steps. It needs the extra `numpy`. All examples on this page start with:

```python
--8<-- "tests/usage/test_look_ahead.py:imports"
```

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
