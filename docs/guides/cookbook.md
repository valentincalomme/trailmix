# Use the order on its own

Under a training run lies a general tool: a random order that can be looked up in both directions and is never stored. These recipes use it on its own, mostly outside machine learning.

All recipes start with:

```python
--8<-- "tests/usage/test_other_uses.py:imports"
```

A `SeekablePermutation` is one fixed order of the numbers 0 to `n - 1`:

```python
--8<-- "tests/usage/test_other_uses.py:both_directions"
```

!!! danger "Not for security"

    Someone who studies the output may be able to predict the rest of it. Do not use these recipes for lotteries, access tokens or anything else that people gain from predicting.

For many items at a time, use [the NumPy versions](numpy.md) of these lookups.

## Draw a sample you can defend later

The first `k` positions are a sample of `k` different records. A larger sample with the same seed contains the smaller one:

```python
--8<-- "tests/usage/test_other_uses.py:sample"
```

Afterwards you can show for any single record whether it was selected, from the seed alone:

```python
--8<-- "tests/usage/test_other_uses.py:was_selected"
```

## Turn serial numbers into scattered ticket numbers

Ticket numbers 1, 2 and 3 show customers how few tickets there are. This gives each serial number a unique number elsewhere in the range, and can be reversed:

```python
--8<-- "tests/usage/test_other_uses.py:ticket_numbers"
```

`n` cannot change later, because another `n` gives another order. Choose it large enough at the start. This hides the count from a casual reader, not from an attacker.

## Divide work without a queue

Every worker computes its own jobs. Together they do each job once, in random order:

```python
--8<-- "tests/usage/test_other_uses.py:work"
```

## Assign cross-validation folds

A record always belongs to the same fold, and the folds are equal in size. There is no table to store:

```python
--8<-- "tests/usage/test_other_uses.py:folds"
```

## Use a new order in every round

`EpochPermutations` has a separate order for each epoch:

```python
--8<-- "tests/usage/test_other_uses.py:epochs"
```

## Start in the middle of a very large order

Jumping three billion items ahead takes as long as reading the first one:

```python
--8<-- "tests/usage/test_other_uses.py:huge"
```
