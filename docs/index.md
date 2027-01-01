---
render_macros: true
title: trailmix
hide:
  - navigation
  - toc
  - path
---

<div class="hero" markdown>

![Logo of trailmix: a machine that mixes shapes and packs them in boxes](assets/logo.png)

# trailmix

**Know what your model saw, and when.** Ask which items were used at any training step, and at which steps an item was used. The answers are computed, without a log.

[Get started](start/index.md){ .md-button .md-button--primary }
[Guides](guides/index.md){ .md-button }

</div>

<div class="demo">
<img src="assets/demo.gif" width="840" height="992" alt="A Python session that trains for 120 steps, saves its state and stops. A new session loads the state and continues with the batch of step 120. It then looks up which items step 120 used, and that item 998 is used at steps 120, 434, 690 and 960.">
</div>

The loss jumps at step 48,213. Which records were in that batch? Someone asks for their data to be removed. Which checkpoints were trained on it?

With an ordinary shuffle, you can only answer if you logged every index, or replay the whole sampler. trailmix computes the order of the data instead of storing it, so any step can be looked up directly:

```python
--8<-- "tests/usage/test_quick_start.py:imports"
--8<-- "tests/usage/test_quick_start.py:locate"
```

And so can any item:

```python
--8<-- "tests/usage/test_quick_start.py:when"
```

## What it does

<div class="grid cards" markdown>

- :lucide-arrow-left-right:{ .lg .middle } **Looks up both ways**

    ---

    From a step to its items, and from an item to its steps, for every epoch and rank.

    [Answer lineage questions](guides/lineage.md)

- :lucide-save:{ .lg .middle } **Resumes exactly**

    ---

    The state is a small dictionary that fits in JSON. A run can continue with another batch size or number of ranks, and earlier steps keep their lineage.

    [Save and resume](guides/resuming.md)

- :lucide-memory-stick:{ .lg .middle } **Stores no list**

    ---

    For 100 million items, PyTorch's `RandomSampler` used {{ "{:.1f}".format(benchmarks.stored.bytes / 1e9) }} GB in our benchmark, and the sampler of this package about 1 MB.

    [See the benchmarks](reference/benchmarks.md#memory)

- :lucide-flame:{ .lg .middle } **Works with PyTorch**

    ---

    A batch sampler gives the batches of a run to a `DataLoader`, on one device or on many. Hugging Face datasets work too.

    [Use it with PyTorch](guides/pytorch.md)

- :lucide-telescope:{ .lg .middle } **Knows what comes next**

    ---

    Fetch files before the training loop needs them, because the order of the whole run is known from the start.

    [Look ahead](guides/look-ahead.md)

- :lucide-package:{ .lg .middle } **Needs nothing else**

    ---

    The core has no dependencies. NumPy and PyTorch are extras.

    [Install it](start/index.md#install)

</div>

## Where to start

- **New here?** The [quick start](start/index.md) takes a few minutes. The [tutorial](start/tutorial.md) finds one faulty record in a training run.
- **Something to do?** Each [guide](guides/index.md) answers one question.
- **Looking something up?** The [reference](reference/index.md) has every class, and says [what is promised and what is not](reference/guarantees.md).
- **Want to help?** [Contributing](contributing/index.md) explains how to report a problem or change something.

## A known technique

The order comes from a Feistel network with cycle-walking, a technique from the literature on format-preserving encryption. It already ships in TensorFlow, in Google's [Grain](https://github.com/google/grain), in [dchest/perm](https://github.com/dchest/perm) for Go, and in the Python packages [pygfc](https://github.com/maxmouchet/gfc), [feistpy](https://github.com/jnordberg/feistpy) and [GuideLoom](https://github.com/guidelabs/guideloom). trailmix is that technique with a focus on lineage. [Related work](guides/related-work.md) compares them.

## Every example runs

The code on this site is kept in `tests/usage`, and included when the site is built. The test suite runs it, so an example that stops working fails a test.
