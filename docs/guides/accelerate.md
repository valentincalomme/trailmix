# Use it with Accelerate and the Trainer

Accelerate and the `Trainer` of Hugging Face divide the batches over the processes. A run does that too, so Accelerate has to leave them as they are. You need `trailmix[torch]`, `accelerate` and, for the `Trainer`, `transformers`.

All examples on this page start with:

```python
--8<-- "tests/usage/test_trainer.py:imports"
```

## Train with Accelerate

Call `prepare_data_loader` for the loader, and `accelerator.prepare` only for the model and the optimizer:

```python
--8<-- "tests/usage/test_trainer.py:accelerate"
```

`num_processes=1` says that there is nothing left to divide. The loader still moves the batches to the right device.

With several processes, `accelerator.prepare(loader)` would divide the batches a second time, and half of the data or more would never be used. The sampler [refuses that](problems.md#something-divides-the-batches-again).

## Train with the Trainer

Give the `Trainer` the same loader, in a class of your own:

```python
--8<-- "tests/usage/test_trainer.py:trainer_imports"


--8<-- "tests/usage/test_trainer.py:trainer"
```

The batch size comes from `per_device_train_batch_size`. The seed of the order is that of the run, not that of the `Trainer`.

## Resume the Trainer

Resume from a checkpoint in the way you are used to:

```python
--8<-- "tests/usage/test_trainer.py:resume"
```

The `Trainer` continues with the next batch, also in a later epoch. Do not load a state into the sampler as well, because the `Trainer` would then skip batches twice. Keep the batch size and the number of processes the same. The `Trainer` skips by counting batches, so a change would skip the wrong ones.

## Look up what the model saw

`global_step` counts updates of the optimizer, and a run counts batches. Without gradient accumulation they are the same. Otherwise, [convert it first](pytorch.md#what-to-avoid).
