# Reference

Everything is imported from `trailmix`, except the PyTorch sampler.

| Name | Purpose |
|---|---|
| [`TrainingRun`](lineage.md#trailmix.TrainingRun) | Lineage lookups, streams and state of a training run |
| [`BatchStream`](lineage.md#trailmix.BatchStream) | The batches of one rank, in order |
| [`BatchLayout`](lineage.md#trailmix.BatchLayout) | How an epoch is divided over steps and ranks |
| [`Segment`](lineage.md#trailmix.Segment) | A part of a run with one layout |
| [`StepItems`](lineage.md#trailmix.StepItems) | The answer of `locate` |
| [`ItemUse`](lineage.md#trailmix.ItemUse) | One element of the answer of `when` and `uses` |
| [`SeekablePermutation`](permutations.md#trailmix.SeekablePermutation) | One fixed order, with lookup in both directions |
| [`EpochPermutations`](permutations.md#trailmix.EpochPermutations) | A separate order for every epoch |
| [`ItemStream`](permutations.md#trailmix.ItemStream) | Single items, in order |
| [`ALGO_VERSION`](permutations.md#trailmix.ALGO_VERSION) | Version of the order |
| [`trailmix.torch.LineageBatchSampler`](torch.md#trailmix.torch.LineageBatchSampler) | The batches of a run for a PyTorch `DataLoader` |

See also [Saved state](state.md) for the format of a state, [Specification of the order](specification.md) to rebuild the order without the package, and [Guarantees and limits](guarantees.md) for what is promised. The [changelog](changelog.md) says what changed in each version.
