# trailmix

A Python package that tells you which items your model saw at any training step, and when it saw a given item. The answers are computed from a few integers, without a log and without a stored list of indices.

## Prior art

The technique is not new. It is a Feistel network with cycle-walking, which comes from the format-preserving encryption literature (Black and Rogaway, "Ciphers with Arbitrary Finite Domains", 2002). It already ships in:

- TensorFlow, as [`tf.random.experimental.index_shuffle`](https://www.tensorflow.org/api_docs/python/tf/random/experimental/index_shuffle)
- [Grain](https://github.com/google/grain), Google's data loading library for JAX
- [`dchest/perm`](https://github.com/dchest/perm) for Go
- [pygfc](https://github.com/maxmouchet/gfc) for Python, with forward and inverse lookup
- [feistpy](https://github.com/jnordberg/feistpy), a PyTorch sampler built on pygfc
- [GuideLoom](https://github.com/guidelabs/guideloom), a resumable PyTorch data loader

This package is that technique with a focus on lineage: which items were used at a given step, and when a given item was used. See [related work](docs/related-work.md) for a comparison.

## Documentation

- [Quick start](docs/quick-start.md)
- [Tutorial: find the record behind a loss spike](docs/tutorial.md)
- Guides: [lineage questions](docs/guides/lineage.md), [save and resume](docs/guides/resuming.md), [several ranks](docs/guides/ranks.md), [PyTorch](docs/guides/pytorch.md), [Hugging Face](docs/guides/hugging-face.md), [NumPy](docs/guides/numpy.md), [look-ahead](docs/guides/look-ahead.md), [your own loader](docs/guides/data-loading.md)
- [Cookbook](docs/cookbook.md): sampling, ticket numbers, work division and folds
- [Guarantees and limits](docs/reference/guarantees.md)
- [Benchmarks](benchmarks/README.md): memory, speed and randomness

The pages are written for the site. On GitHub the examples show as include lines.

## Lineage

Describe the run once. `batch_size` is per rank, and a step is one batch on every rank:

```pycon
>>> from trailmix import TrainingRun
>>> run = TrainingRun(n=10, seed=42, batch_size=2, world_size=2)

```

Which items were used at step 1, on each rank?

```pycon
>>> run.locate(step=1)
StepItems(step=1, epoch=0, batches=((5, 2), (4, 1)))

```

When was item 7 used in epoch 0?

```pycon
>>> run.when(item=7, epoch=0)
(ItemUse(step=0, epoch=0, rank=1, slot=1, padding=False),)

```

Had a checkpoint saved after 4 steps seen item 7, and how often?

```pycon
>>> len(run.uses(item=7, before_step=4))
2

```

## Training and resuming

Each rank iterates over its own batches, epoch after epoch:

```pycon
>>> stream = run.stream(rank=1)
>>> next(stream), next(stream)
((0, 7), (4, 1))
>>> state = stream.state_dict()

```

The state is small, fits in JSON and is the same on every rank. A run can resume with another batch size or number of ranks. The rest of the epoch is divided in the new way, and earlier steps keep their lineage:

```pycon
>>> new_run = TrainingRun(n=10, seed=42, batch_size=1, world_size=1)
>>> stream = new_run.stream().load_state_dict(state)
>>> next(stream), next(stream)
((8,), (9,))
>>> stream.run.locate(step=1)
StepItems(step=1, epoch=0, batches=((5, 2), (4, 1)))

```

If a data loader reads ahead, save `stream.run.state_dict(step)` with the number of steps the model was trained on, because the stream itself is already further.

By default the batches are divided in the same way as with PyTorch's `DistributedSampler` and `DataLoader`. See [steps and ranks](docs/steps-and-ranks.md) for the remainder policies, loader workers and resuming.

With PyTorch, install the extra `torch` and pass `LineageBatchSampler(run)` from `trailmix.torch` to a `DataLoader` as `batch_sampler`. The [PyTorch guide](docs/guides/pytorch.md) shows how to train, resume and use several ranks.

To fetch data before it is needed, `run.schedule(step, count)` returns the batches of the coming steps as NumPy arrays. See [look ahead](docs/guides/look-ahead.md).

## The order itself

The permutations behind a run can be used on their own, with lookup in both directions:

```pycon
>>> from trailmix import SeekablePermutation
>>> permutation = SeekablePermutation(n=10, seed=42)
>>> [permutation.at(position) for position in range(10)]
[3, 0, 6, 7, 5, 4, 2, 1, 8, 9]
>>> permutation.index_of(7)
3

```

`PermutationStream` has a new permutation for every epoch, and an endless stream of single items that can start anywhere. In this stream a step is one item:

```pycon
>>> from trailmix import PermutationStream
>>> permutations = PermutationStream(n=1_000_000_000, seed=1234)
>>> permutations.position_of(epoch=3, item=107446894)
0
>>> items = permutations.stream(start_step=3_000_000_000)
>>> next(items), next(items)
(107446894, 258903297)

```

## Guarantees

| Property | Holds? |
|---|---|
| Every epoch contains each item exactly once | Yes |
| Lineage matches what was trained | Yes, if the batches came from this package and the saved step is the number of steps trained |
| The same parameters give the same order in every process and on every platform | By design. Tested on Linux, macOS and Windows with CPython |
| The same order in future versions | Only within one `ALGO_VERSION`. A state from another version is refused |
| A uniform draw from all `n!` orderings | No. Each seed and epoch gives one pseudorandom order |
| Cryptographically secure | No. Do not use it for lotteries or security tokens |

`n` can be at most 2^64. Seeds and epochs are unsigned 64-bit integers.

## Development

You need [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and [prek](https://prek.j178.dev/). If you use [mise](https://mise.jdx.dev/), `mise install` installs all three.

```shell
just hooks  # Installs the git hooks, which run the lint and type checks.
just check  # Runs the lint and type checks and the tests.
```

`just` lists all commands. The first `just check` downloads PyTorch.

The code in `docs/` comes from `tests/usage`, so every example on the site is tested. Build or preview the site with:

```shell
just docs
just serve-docs
```

Design decisions: [steps and ranks](docs/steps-and-ranks.md), [odd bit widths](docs/odd-widths.md).

## License

[MIT](LICENSE)
