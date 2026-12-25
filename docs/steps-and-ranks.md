# Decision: steps, ranks and resuming

**Decision:** a step is one batch on every rank. Ranks take turns through the positions of the epoch, and a run remembers every batch size and number of ranks it was trained with.

## Division over ranks

Rank `r` of `R` takes positions `r`, `r + R`, `r + 2R` and so on, and cuts them into batches of `B`. With 3 ranks and batches of 2:

| | Rank 0 | Rank 1 | Rank 2 |
|---|---|---|---|
| Step 0 | 0, 3 | 1, 4 | 2, 5 |
| Step 1 | 6, 9 | 7, 10 | 8, 11 |

- **It matches PyTorch.** `DistributedSampler` followed by `DataLoader` divides positions in this way. The result was equal to that of PyTorch's own sampler code for 7,098 combinations of dataset size, ranks, batch size and policies.
- **It makes resuming simple.** After `k` full steps, exactly the first `k * B * R` positions are used. The rest of the epoch can be divided in any other way without skipping or repeating an item.

## Remainder policies

`remainder` decides what happens when the items do not divide equally over the ranks:

| Policy | Effect | In PyTorch |
|---|---|---|
| `"pad"` (default) | The first items of the epoch are used again. `when` marks these uses with `padding=True` | `DistributedSampler(drop_last=False)` |
| `"drop"` | The last items are not used in this epoch. `when` returns nothing for them | `DistributedSampler(drop_last=True)` |
| `"uneven"` | Some ranks get one item less, and can get an empty batch at the last step. Training code that waits for all ranks must handle that | None |

`drop_last` is separate. It leaves out the last batch of a rank if it is not full, like the `DataLoader` option of the same name.

## Resuming with another layout

A run is a list of segments, each with a first step and a layout. A lookup uses the segment that the step belongs to, so a later change cannot affect an earlier step.

- **The state holds all segments.** One set of current values would give wrong answers for the steps before a change.
- **Going back works.** Resuming from an earlier step forgets the changes after it. Lineage then describes the run that continues, not the abandoned steps.
- **The items cannot change.** A state with another `n`, seed, number of rounds or algorithm version is refused.

## Loader workers

Workers take turns in whole batches, so worker `i` of `W` prepares steps `i`, `i + W` and so on, counted from the first step after a restart. The number of workers does not affect which items are in a batch, so it is not part of the state.

## Known limits

- With gradient accumulation, a step is one batch, not one optimizer update.
- Batches must have a fixed number of items. Batches based on token count or length are not covered.
- Lookups are computed, not recorded. If training code skips a batch, lineage still lists it.
