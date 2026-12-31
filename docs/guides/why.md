# Why compute the order?

There are two usual ways to choose the next training record. Both have a cost.

## Draw a random index every time

This needs no memory, but it samples with replacement. After `n` draws from `n` records:

- about 63% of the records were used at least once,
- about 37% were not used at all,
- about 26% were used more than once.

Seeing every record takes about `n * (ln n + 0.58)` draws on average:

| Records | Draws needed | Compared to `n` |
|---|---|---|
| 1,000 | 7,500 | 7.5 times |
| 1,000,000 | 14.4 million | 14.4 times |
| 1,000,000,000 | 21.3 billion | 21.3 times |

On average every record is still used equally often. In a single epoch it is not, and that matters most for rare classes and for runs of only a few epochs.

## Shuffle a list once per epoch

This uses every record exactly once per epoch, and is what most frameworks do. The list has to be stored: 8 GB for a billion 64-bit indices, in every process that keeps its own copy.

The list also answers questions badly. To find out when a record was used, you must search it or store a second list, for each epoch.

## Compute the order

A keyed permutation is a function that gives every position a different item. It needs no list, and it can be run backwards:

| | Every item once | Memory | From step to items | From item to step |
|---|---|---|---|---|
| Random index | No | Constant | Only with a log | Only with a log |
| Shuffled list | Yes | Grows with `n` | Yes, while the list is kept | By searching, or with a second list |
| **Computed order** | **Yes** | **Constant** | **Yes** | **Yes** |

The history of a run follows from its parameters. That makes three things simple:

- **Debugging.** Look up the records behind a loss spike.
- **Audits.** Find out which checkpoints have seen a record.
- **Restarts.** Continue with exactly the order the run would have had.

## The price

Each lookup takes a few microseconds in pure Python, where reading a list takes a fraction of one. [Benchmarks](../reference/benchmarks.md#speed) gives measurements. For most training loops this is small compared to a step, and [NumPy](numpy.md) makes it many times smaller.

If your dataset is small, and you never need lineage, shuffling a list is the simpler choice.
