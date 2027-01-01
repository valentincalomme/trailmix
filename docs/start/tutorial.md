# Tutorial: find the record behind a loss spike

In this tutorial you train a very small model on data with one faulty record. The loss jumps, and you use trailmix to find out which record caused it and which checkpoints it reached. No indices are logged at any point.

It takes about ten minutes. The only package you need is `trailmix`.

## 1. Make a dataset with a fault

The dataset has 200 readings, each with an input and a measured output. The output is always twice the input, except in one record, where somebody made a typing error:

```python
--8<-- "tests/usage/test_loss_spike.py:dataset"
```

In real life you would not know that this record exists.

## 2. Train

The model has a single weight and should learn the value 2. The loop keeps the loss of every step and nothing else:

```python
--8<-- "tests/usage/test_loss_spike.py:imports"
--8<-- "tests/usage/test_loss_spike.py:train"
```

With 200 readings and batches of 4, an epoch has 50 steps. The loop trains for 3 epochs.

## 3. Find the spike

```python
--8<-- "tests/usage/test_loss_spike.py:spike"
```

The loss was mostly going down until step 18.

## 4. Ask which items were used

```python
--8<-- "tests/usage/test_loss_spike.py:locate"
```

This is a calculation, not a replay. Step 48,213 of a run over a billion items is looked up in the same way.

## 5. Look at the records

```python
--8<-- "tests/usage/test_loss_spike.py:inspect"
```

Three outputs are twice their input. Record 137 is not.

## 6. Ask where else the record was used

One suspicious batch is a hint. The other uses of the same record are the evidence:

```python
--8<-- "tests/usage/test_loss_spike.py:uses"
```

The record was used once in each epoch, and the loss spiked every time.

## 7. Find the clean checkpoints

Suppose a checkpoint was saved every 15 steps. A checkpoint saved after 15 steps contains steps 0 to 14, so it is clean if the first use came at step 15 or later:

```python
--8<-- "tests/usage/test_loss_spike.py:checkpoints"
```

You can correct the record and continue from the checkpoint at step 15.

## What you learned

- `locate` goes from a step to its items.
- `uses` goes from an item to its steps.
- Neither needs a log, because both are computed from the parameters of the run.

Continue with [Answer lineage questions](../guides/lineage.md), or read [how it works](../guides/how-it-works.md).
