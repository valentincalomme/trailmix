# Answer lineage questions

All examples on this page start with:

```python
--8<-- "tests/usage/test_lineage_questions.py:imports"
```

| Question | Call |
|---|---|
| Which items were used at a step? | `run.locate(step)` |
| Which items did one rank use at a step? | `run.batch(step, rank)` |
| When was an item used in an epoch? | `run.when(item, epoch)` |
| Has a checkpoint seen an item? | `run.uses(item, before_step)` |

!!! note "Computed, not recorded"

    The answers describe what a run with these parameters uses. They match your training if the batches came from this package. If the training code skips a batch, for example after an out-of-memory error, lineage still lists it.

## From a step to its items

`locate` returns the batches of all ranks. `batch` returns one of them, which is cheaper in a run with many ranks:

```python
--8<-- "tests/usage/test_lineage_questions.py:ranks"
```

## From an item to its steps

`when` returns the exact place of an item in an epoch: the step, the rank and the slot within the batch of that rank.

```python
--8<-- "tests/usage/test_lineage_questions.py:use"
```

An item can be used twice in an epoch, as padding, to give every rank the same number of items:

```python
--8<-- "tests/usage/test_lineage_questions.py:padding"
```

It can also be left out, if the run drops the remainder:

```python
--8<-- "tests/usage/test_lineage_questions.py:dropped"
```

[Train on several ranks](ranks.md) explains when this happens.

## Find the checkpoints that were exposed to a record

Someone asks for their records to be removed. `before_step` is the number of steps that were finished when the checkpoint was saved:

```python
--8<-- "tests/usage/test_lineage_questions.py:removal"
```

The checkpoints at steps 50 and 100 have seen neither record.

This says whether a record was used in training. It does not say how much the model remembers of it.

## Check for evaluation data in the training set

You discover that some records of the training set also occur in the evaluation set. A checkpoint is only affected if it has already used them:

```python
--8<-- "tests/usage/test_lineage_questions.py:contamination"
```

Four of the ten records were used before step 100.

## Compare two runs

Two runs with the same parameters use the same items at every step, so a difference in results has another cause. Compare runs with `==`, or look for the first step at which they differ:

```python
--8<-- "tests/usage/test_lineage_questions.py:compare"
```

## What to keep

Store `run.state_dict(step)` with every checkpoint. It contains everything needed to answer these questions later, including [changes of batch size](resuming.md#continue-with-another-batch-size-or-number-of-ranks) along the way. Keep the dataset in the same order too: the package knows items by their index, not by their content. [Give the dataset a name](resuming.md#give-the-dataset-a-name) to notice when it was replaced.
