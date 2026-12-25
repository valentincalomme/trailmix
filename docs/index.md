# trailmix

trailmix is a Python package for the order of training data. **Ask which items your model saw at any training step, and when it saw a given item.** The answers are computed from a few integers, without a log and without a stored list of indices.

## The problem

The loss jumps at step 48,213. Which records were in that batch?

A customer asks for their data to be removed. Which checkpoints were trained on it?

With an ordinary shuffle you can only answer these questions if you logged every index, or if you replay the whole sampler. This package computes the order of the data instead of storing it. Any step can be looked up directly, and so can any item.

## The shortest example

```python
--8<-- "tests/usage/test_quick_start.py:imports"
--8<-- "tests/usage/test_quick_start.py:locate"
```

The same run also answers the opposite question:

```python
--8<-- "tests/usage/test_quick_start.py:when"
```

## What you get

- **Lineage in both directions.** From a step to its items, and from an item to its steps, for every epoch and rank.
- **Every item once per epoch.** Each epoch has its own order and contains each item exactly once.
- **Exact resuming.** The state is a small dictionary that fits in JSON. A run can continue with another batch size or number of ranks, and earlier steps keep their lineage.
- **Memory that does not grow with the dataset.** For 100 million items, PyTorch's `RandomSampler` used 4.8 GB and the sampler of this package about 1 MB, in [our benchmark](benchmarks.md#memory). The package keeps only a few integers. Datasets of up to 1,024 items are an exception: those are shuffled in memory.
- **Adapters where you need them.** A batch sampler for PyTorch, which also works with Hugging Face datasets, and fast lookups with NumPy. The core has no required dependencies.

## Where to go next

| You want to | Read |
|---|---|
| Try it in five minutes | [Quick start](quick-start.md) |
| See it solve a real problem, step by step | [Tutorial: find the record behind a loss spike](tutorial.md) |
| Look up batches, items and checkpoints | [Answer lineage questions](guides/lineage.md) |
| Continue a run after a restart | [Save and resume](guides/resuming.md) |
| Train with PyTorch | [Use it with PyTorch](guides/pytorch.md) |
| Fetch data before it is needed | [Look ahead](guides/look-ahead.md) |
| Use it outside machine learning | [Cookbook](cookbook.md) |
| Know what is promised and what is not | [Guarantees and limits](reference/guarantees.md) |

## Prior art

The technique is not new. It is a Feistel network with cycle-walking, which comes from the format-preserving encryption literature. It already ships in TensorFlow, in Google's [Grain](https://github.com/google/grain), in [dchest/perm](https://github.com/dchest/perm) for Go, and in the Python packages [pygfc](https://github.com/maxmouchet/gfc), [feistpy](https://github.com/jnordberg/feistpy) and [GuideLoom](https://github.com/guidelabs/guideloom). This package is that technique with a focus on lineage. [Related work](related-work.md) compares them.

!!! note "Not released yet"

    The package is not on PyPI yet. The order has a version number, so a later version cannot change it unnoticed. See [Guarantees and limits](reference/guarantees.md#the-order-across-versions).
