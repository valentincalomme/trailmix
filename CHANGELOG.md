# Changelog

What changed in each release, for people who use trailmix. The changes for the next release are in [changes](https://github.com/valentincalomme/trailmix/tree/main/changes).

A saved state only works with the order that it was saved with. Its `algo_version` says which one that is. If trailmix refuses a state, install a version from this table:

| Version of trailmix | `algo_version` |
| --- | --- |
| 0.1.0 and later | 1 |

<!-- towncrier release notes start -->

## 0.1.0 (2027-01-02)

### Added

- Add instructions for coding agents, as an Agent Skill in the package. `uvx library-skills` gives them to your agent. ([#33](https://github.com/valentincalomme/trailmix/pull/33))
- Add a readable text for `BatchStream`, `ItemStream` and `LineageBatchSampler` when they are printed, with the order, the rank and the place in it. ([#29](https://github.com/valentincalomme/trailmix/pull/29))
- Add `Remainder`, the type of the setting `remainder`, for code that passes it on. ([#30](https://github.com/valentincalomme/trailmix/pull/30))


## 0.1.0rc0 (2027-01-01)

### Added

- Add `TrainingRun`, which tells you which items every rank used at any training step, and at which steps an item was used, without a log.
- Add saving and resuming of a training run as a small dictionary, also with another batch size or number of ranks. A damaged dictionary is refused, and so is one of a dataset with another name.
- Add `LineageBatchSampler`, a batch sampler for the `DataLoader` of PyTorch, with `trailmix[torch]`. It also works with Accelerate and the `Trainer` of Hugging Face.
- Add `schedule`, which gives the items or batches of the next steps, so that a loader can fetch them early.
- Add support for NumPy arrays, to look up many items at once, with `trailmix[numpy]`.
- Add `SeekablePermutation`, a random order of up to 2^64 items that can be read from any position, and searched for an item, without storing a list.
- Add `EpochPermutations` and `ItemStream`, which give items epoch after epoch, each in a new order, and `BatchStream`, which gives the batches of one rank.
