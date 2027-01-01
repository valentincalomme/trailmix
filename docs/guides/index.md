# Guides

Each guide answers one question. If trailmix is new to you, [get started](../start/index.md) first.

## Ask about a run

<div class="grid cards" markdown>

- :lucide-search:{ .lg .middle } **[Answer lineage questions](lineage.md)**

    Which items were used at a step, when an item was used, and which checkpoints have seen it.

- :lucide-save:{ .lg .middle } **[Save and resume](resuming.md)**

    Continue in the middle of an epoch, also with another batch size or number of ranks.

</div>

## Train with it

<div class="grid cards" markdown>

- :lucide-flame:{ .lg .middle } **[Use it with PyTorch](pytorch.md)**

    Give the batches of a run to a `DataLoader`.

- :lucide-database:{ .lg .middle } **[Use it with Hugging Face](hugging-face.md)**

    Train on a `Dataset`, and read the records of any step.

- :lucide-rocket:{ .lg .middle } **[Use it with Accelerate and the Trainer](accelerate.md)**

    Leave the division over processes to the run, and resume in any epoch.

- :lucide-network:{ .lg .middle } **[Train on several ranks](ranks.md)**

    Divide the items over processes, and choose what happens to the rest.

- :lucide-wrench:{ .lg .middle } **[Write your own loader](data-loading.md)**

    Read ahead with threads or processes, in any framework.

- :lucide-bot:{ .lg .middle } **[Work with coding agents](agents.md)**

    Give your agent the instructions that come with the package.

- :lucide-circle-help:{ .lg .middle } **[Solve problems](problems.md)**

    What an error means, and what to do about it.

</div>

## Work with many items

<div class="grid cards" markdown>

- :lucide-layers:{ .lg .middle } **[Look up many items with NumPy](numpy.md)**

    Compute thousands of lookups at once.

- :lucide-telescope:{ .lg .middle } **[Look ahead](look-ahead.md)**

    Fetch data before the training loop needs it.

- :lucide-shuffle:{ .lg .middle } **[Use the order on its own](cookbook.md)**

    Samples, ticket numbers, work division and folds, without a training run.

</div>

## Understand it

<div class="grid cards" markdown>

- :lucide-scale:{ .lg .middle } **[Why compute the order?](why.md)**

    What a random index and a shuffled list cost, and what this costs.

- :lucide-cog:{ .lg .middle } **[How it works](how-it-works.md)**

    Why a lookup needs no list, and why it works in both directions.

- :lucide-library:{ .lg .middle } **[Related work](related-work.md)**

    Other packages with the same technique, and how they differ.

</div>
