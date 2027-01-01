# trailmix

<img src="https://valentincalomme.github.io/trailmix/dev/assets/logo.png" alt="Logo of trailmix: a machine that mixes shapes and packs them in boxes" width="180">

[![Version](https://img.shields.io/github/v/release/valentincalomme/trailmix?include_prereleases&label=version)](https://pypi.org/project/trailmix/#history)
[![Python versions](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fvalentincalomme%2Ftrailmix%2Fmain%2Fpyproject.toml)](https://github.com/valentincalomme/trailmix/blob/main/pyproject.toml)
[![Status](https://img.shields.io/pypi/status/trailmix)](https://pypi.org/project/trailmix/)
[![Downloads per month](https://img.shields.io/pypi/dm/trailmix)](https://pypistats.org/packages/trailmix)
[![Used by](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpackages.ecosyste.ms%2Fapi%2Fv1%2Fregistries%2Fpypi.org%2Fpackages%2Ftrailmix&query=%24.dependent_repos_count&suffix=%20repositories&label=used%20by&color=blue)](https://github.com/valentincalomme/trailmix/network/dependents)
[![License: MIT](https://img.shields.io/github/license/valentincalomme/trailmix)](https://github.com/valentincalomme/trailmix/blob/main/LICENSE)
[![Slimify](https://img.shields.io/endpoint?url=https%3A%2F%2Fvalentincalomme.github.io%2Ftrailmix%2Fbadge.json)](https://github.com/valentincalomme/slimify)

[![CI](https://github.com/valentincalomme/trailmix/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/valentincalomme/trailmix/actions/workflows/ci.yml)
[![Test coverage](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fvalentincalomme%2Ftrailmix%2Fmain%2F.config%2Fcoverage.toml&query=%24.report.fail_under&suffix=%25&label=coverage&color=brightgreen)](https://github.com/valentincalomme/trailmix/blob/main/.config/coverage.toml)
[![ty](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fastral-sh%2Fty%2Fmain%2Fassets%2Fbadge%2Fv0.json)](https://github.com/astral-sh/ty)
[![Ruff](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fastral-sh%2Fruff%2Fmain%2Fassets%2Fbadge%2Fv2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fastral-sh%2Fuv%2Fmain%2Fassets%2Fbadge%2Fv0.json)](https://github.com/astral-sh/uv)
[![Docs: Zensical](https://img.shields.io/badge/docs-Zensical-FFA656?logo=zensical)](https://valentincalomme.github.io/trailmix/)

Know which items your model saw at any training step, and at which steps it saw a given item.

The loss jumps at step 48,213. Which records were in that batch? Someone asks for their data to be removed. Which checkpoints were trained on it? With an ordinary shuffle, you can only answer if you logged every index, or replay the whole sampler. trailmix computes the order of the data from a few integers, so any step and any item can be looked up directly.

The technique is not new. It is a Feistel network with cycle-walking, which already ships in [TensorFlow](https://www.tensorflow.org/api_docs/python/tf/random/experimental/index_shuffle), in Google's [Grain](https://github.com/google/grain), in [dchest/perm](https://github.com/dchest/perm) for Go, and in the Python packages [pygfc](https://github.com/maxmouchet/gfc), [feistpy](https://github.com/jnordberg/feistpy) and [GuideLoom](https://github.com/guidelabs/guideloom). This package adds the lineage. [Related work](https://valentincalomme.github.io/trailmix/guides/related-work/) compares them.

## Install

You need Python 3.11 or later. There are no required dependencies.

```sh
uv add trailmix
```

`trailmix[numpy]` adds fast lookups of many items, and `trailmix[torch]` a batch sampler for PyTorch.

## Quick start

Describe the run once. `batch_size` is per rank, and a step is one batch on every rank:

```pycon
>>> from trailmix import TrainingRun
>>> run = TrainingRun(n=10, seed=42, batch_size=2, world_size=2)
```

Train with its batches. They continue epoch after epoch:

```pycon
>>> stream = run.stream(rank=1)
>>> next(stream), next(stream)
((7, 6), (9, 8))
```

Which items were used at step 1, on each rank?

```pycon
>>> run.locate(step=1)
StepItems(step=1, epoch=0, batches=((4, 2), (9, 8)))
```

When was item 7 used in epoch 0?

```pycon
>>> run.when(item=7, epoch=0)
(ItemUse(step=0, epoch=0, rank=1, slot=0, padding=False),)
```

Had a checkpoint saved after 4 steps seen item 7, and how often?

```pycon
>>> len(run.uses(item=7, before_step=4))
2
```

The [quick start](https://valentincalomme.github.io/trailmix/start/) goes on from here, and the [tutorial](https://valentincalomme.github.io/trailmix/start/tutorial/) finds the record behind a loss spike.

## Features

- **[Lineage in both directions](https://valentincalomme.github.io/trailmix/guides/lineage/)**, from a step to its items and from an item to its steps, for every epoch and rank.
- **[Exact resuming](https://valentincalomme.github.io/trailmix/guides/resuming/)** in the middle of an epoch, from a small state that fits in JSON. The batch size and the number of ranks may change, and earlier steps keep their lineage.
- **[A batch sampler for PyTorch](https://valentincalomme.github.io/trailmix/guides/pytorch/)**, which also works with [Hugging Face datasets](https://valentincalomme.github.io/trailmix/guides/hugging-face/) and with [Accelerate and the Hugging Face Trainer](https://valentincalomme.github.io/trailmix/guides/accelerate/).
- **[Several ranks](https://valentincalomme.github.io/trailmix/guides/ranks/)**, divided in the same way as PyTorch's `DistributedSampler` does, without any communication.
- **[Look-ahead](https://valentincalomme.github.io/trailmix/guides/look-ahead/)**: get the batches of the coming steps, and fetch their files before they are needed.
- **[The order on its own](https://valentincalomme.github.io/trailmix/guides/cookbook/)**, for samples, ticket numbers and folds, with lookup in both directions.
- **[Instructions for coding agents](https://valentincalomme.github.io/trailmix/guides/agents/)**, which come with the package.

## What to expect

- **Little memory, more computing.** For 100 million items, PyTorch's `RandomSampler` used 4.8 GB and the sampler of this package about 1 MB. A full epoch takes about 3.6 times as long as NumPy needs to shuffle a stored array. [The benchmarks](https://valentincalomme.github.io/trailmix/reference/benchmarks/) have the details.
- **Computed, not recorded.** Lineage is right if the batches came from this package. If your training code skips a batch, lineage still lists it.
- **Pseudorandom, not secure.** Every epoch has each item exactly once, in an order that follows from the seed. Do not use it for lotteries or access tokens.
- **The same order later.** An order has a version, which is saved with a run. A version of the package that would give another order refuses the state.
- **Items need an index.** It does not work for data that can only be read from start to end.

[Guarantees and limits](https://valentincalomme.github.io/trailmix/reference/guarantees/) lists what is promised and what is not.

## Documentation

- [Get started](https://valentincalomme.github.io/trailmix/start/): a quick start, and a tutorial.
- [Guides](https://valentincalomme.github.io/trailmix/guides/): each answers one question, such as how to use PyTorch or several ranks.
- [Reference](https://valentincalomme.github.io/trailmix/reference/): every class, the saved state, and the guarantees.

Every example in it is run by the tests. It describes the last release. What is new on `main` is in the [documentation of the version in development](https://valentincalomme.github.io/trailmix/dev/).

## Contributing

[How to help](https://valentincalomme.github.io/trailmix/dev/contributing/) explains how to report a problem or change something.

## License

[MIT](https://github.com/valentincalomme/trailmix/blob/main/LICENSE)
