# Specification of the order

This page describes the order exactly, for `ALGO_VERSION` 1. You don't need it to use trailmix. It lets you check an answer about an old run without the package, or rebuild the order in another language.

The code on this page is complete, and uses only the standard library. A test compares it with the package. It is written to be read, so it is slow.

```python
--8<-- "tests/usage/test_specification.py:imports"
```

## Random words

Everything random comes from SHAKE-256. The input is the text `trailmix` in ASCII, followed by five integers of 8 bytes each, with the lowest byte first: the version of the order, `n - 1`, the seed, the epoch and the number of rounds. The output is read as 64-bit integers, also with the lowest byte first.

```python
--8<-- "tests/usage/test_specification.py:words"
```

## Up to 1,024 items

The order is a Fisher-Yates shuffle of the numbers 0 to `n - 1`, with one word for each item. Word 0 is not used.

```python
--8<-- "tests/usage/test_specification.py:small"
```

## More than 1,024 items

A position goes through a Feistel network, with one word as the key of each round. The network works on as many bits as `n - 1` needs. The right half gets half of them, rounded down, and the left half gets the rest. Rounds change the left and the right half in turn, and the left one is first. `% 2**64` keeps the lowest 64 bits.

If the result is not below `n`, it goes through the network again, until it is.

```python
--8<-- "tests/usage/test_specification.py:large"
```

## From a step to its positions

Take a run that never changed its layout, with `R` ranks and batches of `B` items. Rank `r` gets the positions `r`, `r + R`, `r + 2R` and so on. How many it gets depends on `remainder`:

| `remainder` | Positions of each rank |
|---|---|
| `"pad"` | `n / R`, rounded up. Position `n` and higher mean position 0 and higher again |
| `"drop"` | `n / R`, rounded down |
| `"uneven"` | The positions below `n` |

With `drop_last`, a rank then leaves out its last batch if that is not full. An epoch has as many steps as rank 0 has batches.

```python
--8<-- "tests/usage/test_specification.py:batch"
```

## After a change of layout

The [saved state](state.md) lists the steps at which the layout changed. If a change comes after `k` steps of an epoch, then the first `k * B * R` positions of that epoch are used, with the layout from before the change. The new layout divides the remaining positions by the same rules, as if the epoch started there. Padding still repeats the first items of the whole epoch. The next epochs start at position 0.

If the new layout has no step for what remains, the next epoch starts at once.
