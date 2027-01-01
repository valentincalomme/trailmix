# Saved state

`TrainingRun.state_dict` and `BatchStream.state_dict` return the same format. This run changed its batch size and number of ranks at step 100, and was saved after 150 steps:

```json
--8<-- "tests/usage/output/state.json"
```

| Key | Meaning |
|---|---|
| `algo_version` | Version of the order. A state with another version is refused |
| `n` | Number of items in the dataset |
| `seed` | Seed of the run |
| `rounds` | Number of rounds of the Feistel network |
| `step` | Number of finished steps, which is also the next step |
| `segments` | The layouts used so far, oldest first |

Each segment has the first step it applies to, and the four settings of a [`BatchLayout`](lineage.md#trailmix.BatchLayout).

The state does not contain a rank, the number of loader workers, or anything about the content of the dataset. Its size depends on the number of layout changes, not on `n`.

`IndexStream.state_dict` has no `segments`, and its `step` counts single items.

A state with missing or unknown keys is refused, and so is one with a value of another type. This also goes for the keys and values of each segment.
