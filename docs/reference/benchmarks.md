---
render_macros: true
---

# Benchmarks

Each part says when and where it was measured. Expect other times on other machines. The memory and randomness results should be about the same. All of them are in [results.json](https://github.com/valentincalomme/trailmix/blob/main/benchmarks/results.json).

## Memory

Measured on {{ benchmarks.memory.measured }} with {{ benchmarks.memory.environment }}. To repeat it:

```shell
just benchmark memory
```

| Items | Sampler | Extra memory | Time to first batch |
|---|---|---|---|
{% for row in benchmarks.memory.rows -%}
| {{ "{:,}".format(row.n) }} | {{ row.sampler }} | {{ "{:,.1f}".format(row.bytes / 1e6) }} MB | {{ "{:,.1f}".format(row.first_batch * 1e3) }} ms |
{% endfor %}

The number is the peak physical memory of a new process while the sampler gives its first 1,000 batches of 32, minus the memory in use before. The result for `LineageBatchSampler` varies between runs: a second run in another container gave 0.3 to 1.2 MB, so read it as about 1 MB, whatever the number of items. The other two samplers gave the same results again.

The number is for one process. In distributed training, every rank on a machine has its own sampler.

The samplers give the order only. The memory for the data itself comes on top, and is the same for all of them.

## Speed

Measured on {{ benchmarks.speed.measured }} with {{ benchmarks.speed.environment }}. To repeat it:

```shell
just benchmark speed
```

Time per item, in nanoseconds:

| n | One at a time | Array of 32 | Array of 256 | Array of 4,096 | 65,536 |
|---|---|---|---|---|---|
{% for row in benchmarks.speed.lookups -%}
| {{ "{:,}".format(row.n) }} |{% for time in row.seconds %} {{ "{:,.0f}".format(time * 1e9) }} |{% endfor %}
{% endfor %}

Other operations, for 10 million items unless stated otherwise:

| Operation | Time |
|---|---|
{% for name, time in benchmarks.speed.operations.items() -%}
| {{ name }} | {{ "{:,.3f}".format(time * 1e3) }} ms |
{% endfor %}

- Computing an order costs more time than shuffling a stored list: here {{ "{:.1f}".format(benchmarks.epoch_ratio) }} times as much as NumPy for a full epoch of 10 million items. What it saves is memory and the wait before the first batch.
- Just above a power of two, such as 1,048,577, lookups take 2 to 6 times as long, because about half of the results fall outside the range and are computed again.
- Up to 1,024 items are shuffled in memory, which is why lookups are faster there.

## Look-ahead

Measured on {{ benchmarks.look_ahead.measured }}, in {{ benchmarks.look_ahead.environment }}. To repeat it:

```shell
just benchmark look_ahead
```

Average time per step that training waits for its batch. **The storage and the training are simulated.** Reading an item is a pause, and so is the 50 ms of training on each batch of 32 items.

| Storage | One item | Connections | Without look-ahead | With look-ahead |
|---|---|---|---|---|
{% for row in benchmarks.look_ahead.rows -%}
| {{ row.storage }} | {{ "{:g}".format(row.delay * 1e3) }} ms | {{ row.connections }} | {{ "{:.1f}".format(row.without * 1e3) }} ms | {{ "{:.1f}".format(row.ahead * 1e3) }} ms |
{% endfor %}

Both ways read the items of a batch at the same time. With look-ahead, they start 4 steps before the batch is needed.

- Look-ahead hides the delay of the storage. Without it, training waits for that delay in every step.
- On a fast local disk there is almost nothing to gain.
- It does not make the storage faster. With 8 connections, reading a batch takes 200 ms and training 50 ms, so training waits for the other 150 ms in any case.
- A PyTorch `DataLoader` with workers reads ahead too. `schedule` is for loops without one, and for fetching files further ahead than the loader does.

## Randomness

Measured on {{ benchmarks.quality.measured }} with {{ benchmarks.quality.environment }}. To repeat it:

```shell
just benchmark quality
```

Each number says how many standard deviations the worst of three checks lies from what random orders would give. Random orders themselves reach up to about 4. The checks are described in `quality.py`.

{% set methods = benchmarks.quality.rows[-1].deviations -%}
| n | Orders |{% for name in methods %} {{ name }} |{% endfor %}
|---|---|{% for name in methods %}---|{% endfor %}
{% for row in benchmarks.quality.rows -%}
| {{ "{:,}".format(row.n) }} | {{ "{:,}".format(row.orders) }} |{% for name in methods %} {{ "{:,}".format(row.deviations[name]) if name in row.deviations else "" }} |{% endfor %}
{% endfor %}

- The default is 8 rounds. With 8 rounds, a Feistel network still has patterns at 128 items, and none were found from 200 items up. The package therefore shuffles up to 1,024 items in memory, which leaves a margin.
- With 4 rounds, patterns are clear at every size tested.
- Grain 0.2.19 uses 4 rounds of another cipher on blocks of at least 16 bits. No clear pattern was found, but it was tested with 50 times fewer orders, and only from 512 items up.
- "None found" depends on the number of orders. More orders, or other checks, can find weaker patterns. For a power of two above 1,024, only half of all orderings can occur, which these checks do not show.
