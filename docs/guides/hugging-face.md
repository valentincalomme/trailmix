# Use it with Hugging Face datasets

A Hugging Face `Dataset` returns records by their index, so it works directly. Do not call `Dataset.shuffle` on it: the run already decides the order.

All examples on this page start with these imports, and need `trailmix[torch]` and `datasets`:

```python
--8<-- "tests/usage/test_hugging_face.py:imports"
```

## Train on a dataset

```python
--8<-- "tests/usage/test_hugging_face.py:loader"
```

[Use it with PyTorch](pytorch.md) covers saving, resuming and several ranks.

## Show the records of a step

Index the dataset with the items of a batch to read what the model saw:

```python
--8<-- "tests/usage/test_hugging_face.py:step"
```

This needs no loader and no PyTorch, so you can do it on a laptop that has the dataset and the parameters of the run.

An `IterableDataset` does not work, because it cannot return a record by its index.
