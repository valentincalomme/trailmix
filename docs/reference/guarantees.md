---
render_macros: true
---

# Guarantees and limits

## Overview

| Property | Holds? |
|---|---|
| Every epoch contains each item exactly once | Yes, for the order itself. In a run, padding can repeat items and dropping can leave items out |
| Lineage matches what was trained | Yes, if the batches came from this package and the saved step is the number of steps trained |
| The same parameters give the same order in every process and on every platform | By design. Tested on Linux, macOS and Windows with CPython |
| The same order in future versions | Only within one `ALGO_VERSION`. See [below](#the-order-across-versions) |
| A uniform draw from all `n!` orderings | No. See [below](#randomness) |
| Cryptographically secure | No. Do not use it for lotteries or security tokens |

## Ranges

| Parameter | Allowed values |
|---|---|
| `n` | 1 to 2^64 |
| `seed`, `epoch` | 0 to 2^64 - 1 |
| `rounds` | Even, at least 4. The default is 8 |
| `batch_size`, `world_size` | At least 1 |

Every epoch must contain at least one step. With `drop_last` or `remainder="drop"`, a dataset that is too small for one step is refused.

## The order across versions

`ALGO_VERSION` identifies the mapping from parameters to batches. It is stored in every state, and a state with another version is refused.

The current version is 1. Any change of the order gets a new number, so a newer package can refuse an old state, but it cannot silently use another order. A set of fixed outputs in the tests guards this.

- **Before 1.0**, the order may still change. To read a state from before such a change, install the version of trailmix that saved it.
- **From 1.0 on**, every version will also read the states of 1.0 and later, whatever their order.

## Randomness

The order is pseudorandom: each seed and epoch gives one fixed order.

- **Up to 1,024 items**, the order is a Fisher-Yates shuffle in memory.
- **Above 1,024 items**, it comes from a Feistel network. With the default of 8 rounds, [tests](benchmarks.md#randomness) found patterns in such a network at 128 items and none from 200 items up, so the limit leaves a margin. Fewer rounds are faster and less random.

If `n` is a power of two above 1,024, only half of all orderings can occur. [Odd bit widths](../contributing/odd-widths.md#known-limit) explains why.

## Speed

- **One item takes a few microseconds** in pure Python. In arrays of 65,536 items, NumPy brings that below 0.2 microseconds.
- **A full epoch takes longer than a shuffled list.** For 10 million items it took about {{ "{:.1f}".format(benchmarks.epoch_ratio) }} times as long as NumPy needs to shuffle a stored array.
- **There is almost no wait and almost no memory.** At 100 million items, `LineageBatchSampler` used about 1 MB and gave its first batch after {{ "{:.0f}".format(benchmarks.computed.first_batch * 1e3) }} milliseconds. PyTorch's `RandomSampler` used {{ "{:.1f}".format(benchmarks.stored.bytes / 1e9) }} GB and needed {{ "{:.1f}".format(benchmarks.stored.first_batch) }} seconds.
- **Lineage lookups are fast.** Finding all uses of one item over 100 epochs took {{ "{:.1f}".format(benchmarks.speed.operations["`run.uses`, over 100 epochs"] * 1e3) }} milliseconds.

[Benchmarks](benchmarks.md) has all results and the machine they were measured on.

## What lineage does not cover

- **Loaders that change the order.** An example is `in_order=False` in a PyTorch `DataLoader`.
- **Gradient accumulation.** A step is one batch, not one update of the optimizer. Some libraries log updates: see [Use it with PyTorch](../guides/pytorch.md#what-to-avoid).
- **Batches of varying size.** Batches based on token count or sequence length are not supported.
- **Skipped batches.** Lookups are computed. If the training code skips a batch, lineage still lists it.
- **Changes in the dataset.** Items are index numbers. If records move to another index, old lookups point to the wrong records.
