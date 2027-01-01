# How it works

You do not need this page to use trailmix. It explains why a lookup needs no list, and why it works in both directions.

## A cipher that mixes numbers

A Feistel network is a construction from cryptography. It splits a number into two halves of bits, and changes one half by XOR with a scrambled version of the other half. It then does the same the other way around, for 8 rounds.

Each round can be undone, because applying the same XOR twice changes nothing. So two different numbers can never give the same result, and running the rounds in reverse gives the original number back. That is the lookup in the other direction.

The scrambling is a short series of multiplications and XORs with a key, using the constants of the SplitMix64 random generator. The keys come from SHAKE-256, a hash function from the Python standard library. It hashes `n`, the seed, the epoch and the number of rounds. Another epoch has other keys, and therefore another order.

## Fitting any dataset size

The network works on whole bits, so its range is a power of two. With 1,500 items it uses 11 bits and permutes the numbers 0 to 2,047. Results from 1,500 to 2,047 are not valid items.

The solution is called cycle-walking: if the result is too large, put it through the network again until it is not.

With `n=1500` and `seed=42`:

| Position | Path through the network | Item |
|---|---|---|
| 0 | 1206 | 1206 |
| 1 | 196 | 196 |
| 2 | 1570, 1733, 1690, 1576, 1085 | 1085 |
| 5 | 1962, 280 | 280 |

Every position still ends at a different item, because no two paths can meet. The range is less than twice as large as `n`, so a lookup needs fewer than two passes on average.

## Small datasets

For very few items a Feistel network is not random enough. Up to 1,024 items, the package therefore shuffles a list in memory, with the Fisher-Yates method and random numbers from the same hash function. This list takes at most 16 KB per epoch. Everything else works in the same way.

## From order to lineage

The permutation gives the item at a position. A training run adds the arithmetic between a step and its positions:

1. The step gives the epoch and the step within that epoch.
2. The batch size, the number of ranks and the rank give the positions.
3. The permutation of that epoch gives the items.

`when` follows the same path backwards. [Steps, ranks and resuming](../contributing/steps-and-ranks.md) describes the arithmetic, and [Odd bit widths](../contributing/odd-widths.md) one detail of the network.

## Sources

- Black and Rogaway, [Ciphers with Arbitrary Finite Domains](https://web.cs.ucdavis.edu/~rogaway/papers/subset.pdf) (2002), describe Feistel networks with cycle-walking for any range.
- [Related work](related-work.md) lists the other packages that use the technique.
