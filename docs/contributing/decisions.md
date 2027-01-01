---
render_macros: true
---

# Design decisions

These are the choices that shape trailmix, with their reasons and their price. If you disagree with one, open an issue and say what has changed since. Each has a status:

- **Decided** by the maintainer. Changing it needs their agreement first.
- **Working choice**, made while building. A better idea is welcome.

## What it is

### Lineage comes first

*Decided.* Other packages already compute a shuffled order without storing it, and some look it up in both directions. When this was checked, none of them could say which items were used at a step, or at which steps an item was used. So that is what the package is about, and the order is the means. The documentation says that the technique is known, and names [who else uses it](../guides/related-work.md).

### The cipher is our own code

*Decided.* [pygfc](https://github.com/maxmouchet/gfc) offers the same kind of lookup, as a compiled extension. With our own code, no dependency can change the answers about an old run. The price is that we have to show ourselves that the order is random enough, which [the benchmarks](../reference/benchmarks.md#randomness) do.

### The core has no dependencies

*Working choice.* An audit can then run anywhere, long after the training. NumPy and PyTorch are extras. The price is that everything has to work with plain Python integers as well as with arrays. One definition of the cipher serves both, so they can't differ.

### Instructions for agents come with the package

*Working choice*, as in slimify. The text is a file in the package, so it describes the version that someone has. The format is that of [Agent Skills](https://agentskills.io), and the place that of [Library Skills](https://library-skills.io). slimify also has a command that copies its text, but trailmix is a dependency of the project that uses it, so tools can find it there. The price is a few kilobytes in every install, and a text that repeats part of the documentation. So `tests/usage/test_skill.py` runs what it shows.

## The order

### The order has a version

*Working choice.* `ALGO_VERSION` is saved in every state, and a state with another version is refused. Without it, an update could silently change the data that a model sees. The price is that the order can't improve without a new version that refuses old states.

### The promise for old states starts at 1.0

*Decided.* From 1.0 on, every version can read the states of 1.0 and later, also after the order changed. Before 1.0, a version with another order refuses older states. That leaves room to improve the order while few people depend on it. The price is that answers about an early run can need the version that saved its state. After 1.0, the price is that every released order stays in the code.

### The order is described outside the code

*Working choice.* [The specification](../reference/specification.md) is enough to rebuild the order without the package, so an old answer can still be checked when no version of it installs any more. A test follows the same description and compares the results. The price is that a new version of the order needs a new description.

### Eight rounds, and a stored list up to 1,024 items

*Working choice.* With fewer rounds the order shows patterns, and for very few items it does even with eight. The price is speed: a full epoch costs {{ "{:.1f}".format(benchmarks.epoch_ratio) }} times as much as shuffling an array with NumPy. [Guarantees and limits](../reference/guarantees.md#randomness) has the details.

### The exact bit width

*Working choice.* If the number of bits is odd, the two halves differ by one bit, instead of rounding up to an even number. That halves the work in the worst case. [Odd bit widths](odd-widths.md) compares both.

### Up to 2^64 items

*Working choice.* The seed and the epoch have 64 bits too. This fits in the integers of NumPy, and is more than any dataset has. The price is that larger ranges are refused.

## Steps and ranks

[Steps, ranks and resuming](steps-and-ranks.md) describes these in full.

### A step is one batch on every rank

*Decided.* That is what a data loader gives, and what a loss belongs to. The price is that with gradient accumulation, a step is not an update of the optimizer, while some training libraries log updates. [Counting those](../guides/problems.md#lineage-gives-other-items-than-the-model-saw) gives wrong answers without an error.

### Positions are divided as PyTorch does

*Working choice.* The ranks take turns, and by default the first items of an epoch are used again to give every rank as many. People who switch then get the batches they expect. The price is that a few items can repeat in an epoch. `remainder` changes that, and `drop_last` is a separate setting, as in PyTorch.

### A run remembers its earlier layouts

*Working choice.* A run can continue with another batch size or number of ranks. The rest of the epoch is then divided again, and the steps before it keep their lineage. The price is that the state keeps every earlier layout.

### A state only fits its own dataset

*Working choice.* A state is refused for another number of items, seed, number of rounds or name of the dataset, and when it has keys that the package doesn't know. A wrong answer about lineage is worse than an error. The price is that a dataset that grew needs a new run. The name is optional, and a name on one side only is accepted, so that people can start to use it in the middle of a run.

### A state is loaded into the run

*Decided.* `run.load_state_dict` returns the run with its whole history, and the streams come from that run. In an earlier trial version the stream loaded the state. The run that it was made from then gave wrong answers about the steps before a change of layout, without an error. The price is that you have to keep the returned run, and start the stream at the saved step yourself. The PyTorch sampler still loads a state itself, because `StatefulDataLoader` needs that.

### You count the trained steps

*Working choice.* Loaders read ahead, so only the training loop knows which batches were used. This is why a state takes a step, and why the PyTorch sampler has no `set_epoch`. The price is that you have to call `start_from` after leaving an epoch early.

## Names

### One word for one thing

*Decided.* The lookup from an item to its position is `position_of` everywhere. A step is always a batch on every rank, so the stream of single items counts in items: `start_item` and `items_done`. `EpochPermutations` holds an order for each epoch, and only what you iterate over is called a stream.

## How we work

### Existing tools with settings

*Decided* for prek, ty and just. A tool that others maintain is better than a script of our own.

### The documentation describes the last release

*Working choice*, as in slimify, where it was decided that people don't read about features that they can't install yet. The last release has the main address, and `main` is next to it in [`dev`](releasing.md#what-the-site-shows). Until 0.1.0, the last release is a trial version, because that is what `pip install trailmix` gives. The price is that a correction in the text waits for the next release.

### Every example runs

*Decided.* The documentation shows files from `tests/usage`, so its code always works. The price is that the pages can't be read in full on GitHub, which doesn't include files.
