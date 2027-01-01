---
name: trailmix
description: Shuffle training data so that any step can be traced back to its items, with the Python package trailmix. Use when working with TrainingRun or LineageBatchSampler, or when someone wants to know which records a model saw at a training step, which checkpoints were trained on a record, or how to resume in the middle of an epoch.
---

# trailmix

The package computes the order of the training data from a few integers, instead of storing it. So any step and any item can be looked up, without a log.

This describes the version that it came with. The full documentation is at <https://valentincalomme.github.io/trailmix/>.

## The words

- An **item** is the index of a record in the dataset, from 0 to `n - 1`.
- A **step** is one batch on every rank. Steps count from 0 and go on over all epochs. With gradient accumulation, a step is not an update of the optimizer.
- A **rank** is one process of the training. `batch_size` is per rank.

## Describe the run and look things up

```pycon
>>> from trailmix import TrainingRun
>>> run = TrainingRun(n=10, seed=42, batch_size=2, world_size=2)
>>> run.batch(step=1, rank=0)
(4, 2)
>>> run.locate(step=1)
StepItems(step=1, epoch=0, batches=((4, 2), (9, 8)))
>>> run.when(item=7, epoch=0)
(ItemUse(step=0, epoch=0, rank=1, slot=0, padding=False),)
>>> len(run.uses(item=7, before_step=4))
2

```

`run.uses(item, before_step)` answers whether a checkpoint was trained on an item. Give it the number of steps that were finished when the checkpoint was saved.

## Train

Without PyTorch, `run.stream(rank)` gives the batches of a rank, epoch after epoch. With PyTorch, which needs `trailmix[torch]`, give the sampler to the loader:

```python
from torch.utils.data import DataLoader

from trailmix import TrainingRun
from trailmix.torch import LineageBatchSampler

run = TrainingRun(n=len(dataset), seed=42, batch_size=32)
sampler = LineageBatchSampler(run, rank=0)
loader = DataLoader(dataset, batch_sampler=sampler)

step = 0
for epoch in range(2):
    for batch in loader:
        ...  # train on the batch
        step += 1
```

- Don't set `batch_size` or `shuffle` on the loader, don't add a `DistributedSampler`, and don't shuffle the dataset in another way. The run does all of that.
- Count the steps in the training loop, as above. Loaders read ahead, so the sampler doesn't know which batches were trained on.
- If the loop leaves an epoch early, call `sampler.start_from(step)` before the next one.
- With Accelerate or the Hugging Face `Trainer`, read [their guide](https://valentincalomme.github.io/trailmix/guides/accelerate/) first. `accelerator.prepare(loader)` would divide the batches a second time.

## Save and resume

```pycon
>>> state = run.state_dict(step=3)
>>> run = TrainingRun(n=10, seed=42, batch_size=4)
>>> run = run.load_state_dict(state)
>>> stream = run.stream(start_step=state["step"])

```

- The state fits in JSON. Save it with the checkpoint, with the number of steps that were trained.
- `load_state_dict` returns a new run. Keep that one, because only it knows the steps before a change of layout.
- The batch size and the number of ranks may change, as here. The dataset, the seed and the number of rounds may not.
- With PyTorch, save `sampler.run.state_dict(step)`, and load it with `sampler.load_state_dict(state)`.

## When someone asks about an old run

Use its saved state: `TrainingRun.from_state_dict(state)` needs nothing else. Without a state, describe the run with exactly the same parameters. A wrong parameter gives a wrong answer without an error, so ask for them instead of guessing.

## Ask before you

- Change `n`, `seed` or `rounds` of a run that was already trained, because the order is then another one.
- Get around an error that refuses a state. It prevents wrong answers. [When a state is refused](https://valentincalomme.github.io/trailmix/guides/resuming/#when-a-state-is-refused) says what to do.
- Use the order for something that must be secret or fair, such as a lottery. It is not secure.

## More

- [Answer lineage questions](https://valentincalomme.github.io/trailmix/guides/lineage/)
- [Train on several ranks](https://valentincalomme.github.io/trailmix/guides/ranks/)
- [Look ahead](https://valentincalomme.github.io/trailmix/guides/look-ahead/), to fetch files before they are needed
- [Solve problems](https://valentincalomme.github.io/trailmix/guides/problems/), with every error that the package explains
