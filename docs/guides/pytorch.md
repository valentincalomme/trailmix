# Use it with PyTorch

`LineageBatchSampler` gives the batches of a run to a PyTorch `DataLoader`. It needs the extra `torch`:

=== "uv"

    ```sh
    uv add "trailmix[torch]"
    ```

=== "pip"

    ```sh
    pip install "trailmix[torch]"
    ```

All examples on this page start with these imports. `dataset` is any dataset that returns a record by its index, here one of 1,000 records.

```python
--8<-- "tests/usage/test_pytorch.py:imports"
```

## Train

Pass the sampler as `batch_sampler`. The batch size and the shuffling belong to the run, so do not set `batch_size` or `shuffle` on the loader:

```python
--8<-- "tests/usage/test_pytorch.py:train"
```

Each pass over the loader is one epoch, and the next pass continues with the next epoch. You don't have to call `set_epoch`.

Count the steps yourself, over all epochs, as `step` does here. This number is what lineage lookups and saved states need.

## Find the examples behind a loss spike

The position of a batch in the training loop is its step. This example looks for an unusually large target. With a list of losses it works in the same way:

```python
--8<-- "tests/usage/test_pytorch.py:spike"
```

## Save and resume within an epoch

Loader workers read ahead, so the sampler does not know how many batches were trained on. Save the state with your own step count:

```python
--8<-- "tests/usage/test_pytorch.py:save"
```

Load it into a new sampler. The first pass gives the rest of the epoch:

```python
--8<-- "tests/usage/test_pytorch.py:resume"
```

The new sampler may have another batch size or number of ranks. [Save and resume](resuming.md#continue-with-another-batch-size-or-number-of-ranks) explains what happens then.

## Let the loader save its own state

`StatefulDataLoader` from [torchdata](https://github.com/meta-pytorch/data) counts the delivered batches itself. Its own state includes that of the sampler:

```python
--8<-- "tests/usage/test_pytorch.py:stateful"
```

## Train on several ranks

Give each process its own rank. The commented lines are what you write in real distributed training:

```python
--8<-- "tests/usage/test_pytorch.py:ranks"
```

Do not add a `DistributedSampler`, because the run already divides the items. Accelerate and the Hugging Face `Trainer` [need one setting for that](accelerate.md). [Train on several ranks](ranks.md) describes the choices for datasets that do not divide equally.

## Leave an epoch early

If you leave the loop before the epoch ends, tell the sampler how many steps were finished:

```python
--8<-- "tests/usage/test_pytorch.py:stop_early"
```

!!! warning "Do not forget `start_from`"

    Without it, the next pass usually raises an error. If the loader had already asked for the last batch of the epoch, there is no error, and the next pass silently starts the next epoch.

## What to avoid

- **`in_order=False` in the loader.** Batches can then arrive in another order, and a step no longer matches its batch.
- **`remainder="uneven"` with the default collate function.** A rank can get an empty batch at the end of an epoch, and PyTorch's default collate function does not accept one.
- **Counting optimizer updates.** With gradient accumulation, a step is still one batch. `global_step` in Hugging Face's `Trainer` and in Lightning counts updates. With 4 batches per update and epochs that divide evenly, update 100 (counted from 0) used steps 400 to 403.
