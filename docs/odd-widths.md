# Decision: odd bit widths

**Decision:** use the exact bit width. When it is odd, one half is one bit wider than the other, and rounds alternate between changing the left and the right half, each with its own mask. This is the approach of [`dchest/perm`](https://github.com/dchest/perm).

## The problem

This decision matters for more than 1,024 items. Smaller datasets are [shuffled in memory](how-it-works.md#small-datasets) and do not use the network.

A Feistel network splits a block into two halves. If `n - 1` needs an odd number of bits, the halves cannot be equal.

## Options

| | Round the width up to even (TensorFlow, Grain) | Alternating masks (Go `perm`) |
|---|---|---|
| Halves | Equal | Differ by one bit |
| Domain size compared to `n` | Up to 4 times | Less than 2 times |
| Average network calls for `n = 2^20 + 1` | 4.00 | 2.02 |
| Longest walk seen in that test | 42 | 15 |

The measurements use 8 rounds, 20 seeds and about 500 positions per seed.

## Reasons

- **It costs half as much in the worst case.** All the time goes into network calls, and odd widths cover half of all size ranges.
- **It is correct by construction.** Each round XORs one half with a function of the other half. That step undoes itself, so any sequence of rounds is a bijection. Because no halves are swapped, no output can leave the domain.
- **It gives each half its full mask.** The round function returns 32 bits and each half takes as many as it needs, so the wider half is not mixed less.

The usual argument for even widths is simplicity. Without the swap, the code has no special case for odd widths.

## Rounds stay even

In this layout an odd number of rounds would still give a bijection. It would change one half more often than the other, so `rounds` must be even and at least 4.

In a layout that swaps the halves, odd rounds break odd widths. A reconstruction of the prototype from its description failed for widths 3, 5, 7 and 9 with 5 and 7 rounds, and was a bijection for widths 2 to 10 with 4, 6 and 8 rounds.

## Known limit

When `n` is a power of two above 1,024, only half of all orderings can occur: those that an even number of swaps can produce. This holds for any Feistel network that covers exactly `n` values and whose halves have at least two bits. Rounding the width up would avoid it for odd powers of two only, at the cost of a domain twice the size of `n`.
