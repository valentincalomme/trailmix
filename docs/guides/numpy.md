# Look up many items with NumPy

Python works through items one by one. With NumPy, the package computes thousands at once. This needs the extra `numpy`:

=== "uv"

    ```sh
    uv add "trailmix[numpy]"
    ```

=== "pip"

    ```sh
    pip install "trailmix[numpy]"
    ```

All examples on this page start with:

```python
--8<-- "tests/usage/test_numpy_batches.py:imports"
```

| One at a time | Many at once |
|---|---|
| `run.batch(step, rank)` | `run.schedule(step, count, rank)` |
| `permutation.at(position)` | `permutation.at_batch(positions)` |
| `permutation.position_of(item)` | `permutation.position_of_batch(items)` |

## Read batches from a memory-mapped file

`schedule` returns a list with one array of items per step. An array can index another array directly. In this example `tmp_path` is a folder:

```python
--8<-- "tests/usage/test_numpy_batches.py:memory_map"
```

The items are the same as without NumPy:

```python
--8<-- "tests/usage/test_numpy_batches.py:same_items"
```

## Draw a large sample

A sample of 100,000 different visitors out of a billion:

```python
--8<-- "tests/usage/test_numpy_batches.py:sample"
```

## Assign everyone to a group

The lookup from item to position works on arrays too. The group is exactly as large as you ask:

```python
--8<-- "tests/usage/test_numpy_batches.py:assign"
```

## When it is faster

`at_batch` is worth it for more than about 40 items at a time. Below that, `at` is faster. [Benchmarks](../reference/benchmarks.md#speed) has measurements.
