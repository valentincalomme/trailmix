# Train on several ranks

A rank is one training process, usually one GPU. `batch_size` is the batch of one rank, and a step is one batch on every rank. With 2 ranks and batches of 4, a step uses 8 items.

All examples on this page start with:

```python
--8<-- "tests/usage/test_data_loading.py:imports"
```

## Give each rank its own stream

Create the same run on every rank, and ask for the stream of that rank. The processes do not have to exchange anything:

```python
--8<-- "tests/usage/test_data_loading.py:ranks"
```

In real training each process creates only one of these streams, with its own rank.

## Count the steps in an epoch

```python
--8<-- "tests/usage/test_data_loading.py:epoch_length"
```

## When the items do not divide equally

Ten items cannot be divided equally over 4 ranks. `remainder` decides what happens:

| Policy | Effect | Choose it when |
|---|---|---|
| `"pad"` (default) | The first items of the epoch are used again | Every rank must have a batch, and a few repeated items are acceptable |
| `"drop"` | The last items are not used in this epoch | No item may be used twice in an epoch |
| `"uneven"` | Some ranks get one item less, or an empty batch at the last step | Every item must be used exactly once, and the training code can handle empty batches |

```python
--8<-- "tests/usage/test_data_loading.py:remainder"
```

Each epoch has another order, so it is not always the same items that are repeated or left out.

## When the last batch is not full

`drop_last` is a separate setting. It leaves out the last batch of each rank if that batch is not full:

```python
--8<-- "tests/usage/test_data_loading.py:drop_last"
```

## Differences from PyTorch

[Use it with PyTorch](pytorch.md) shows how to connect a run to a `DataLoader`.

The default divides the positions of an epoch in the same way as PyTorch's `DistributedSampler` followed by a `DataLoader`. The order of the items itself is different, because the package does not use PyTorch's random generator. Switching an existing run to trailmix therefore changes its order.

[Steps, ranks and resuming](../contributing/steps-and-ranks.md) gives the reasons behind this division.
