# Benchmarks

Measured on 25 December 2026 in a cloud container with 4 cores of an Intel Xeon at 2.60 GHz, with Python 3.13.18, NumPy 2.5.5 and PyTorch 2.16.0. Expect other times on other machines. The memory and randomness results should be about the same.

## Memory

```shell
uv run --group integrations python benchmarks/memory.py
```

| Items | Sampler | Extra memory | Time to first batch |
|---|---|---|---|
| 1,000,000 | RandomSampler | 48.7 MB | 33.8 ms |
| 1,000,000 | DistributedSampler, 8 ranks | 47.9 MB | 37.9 ms |
| 1,000,000 | LineageBatchSampler | 0.5 MB | 1.5 ms |
| 10,000,000 | RandomSampler | 481.8 MB | 420.3 ms |
| 10,000,000 | DistributedSampler, 8 ranks | 481.2 MB | 506.0 ms |
| 10,000,000 | LineageBatchSampler | 0.6 MB | 2.2 ms |
| 100,000,000 | RandomSampler | 4,813.4 MB | 4,845.2 ms |
| 100,000,000 | DistributedSampler, 8 ranks | 4,812.6 MB | 5,613.2 ms |
| 100,000,000 | LineageBatchSampler | 0.5 MB | 1.7 ms |

The number is the peak physical memory of a new process while the sampler gives its first 1,000 batches of 32, minus the memory in use before. The result for `LineageBatchSampler` varies between runs: a second run in another container gave 0.3 to 1.2 MB, so read it as about 1 MB, whatever the number of items. The other two samplers gave the same results again.

The number is for one process. In distributed training, every rank on a machine has its own sampler.

The samplers give the order only. The memory for the data itself comes on top, and is the same for all of them.

## Speed

```shell
uv run python benchmarks/speed.py
```

Time per item, in nanoseconds:

| n | One at a time | Array of 32 | Array of 256 | Array of 4,096 | 65,536 |
|---|---|---|---|---|---|
| 1,000 | 189 | 283 | 40 | 6 | 4 |
| 1,048,576 | 3,373 | 2,868 | 400 | 49 | 34 |
| 1,048,577 | 6,818 | 6,838 | 2,038 | 278 | 123 |
| 1,000,000,000 | 3,627 | 3,077 | 531 | 102 | 51 |

Other operations, for 10 million items unless stated otherwise:

| Operation | Time |
|---|---|
| `run.batch`, 256 items | 1.317 ms |
| `run.schedule`, 100 batches of 256 | 3.379 ms |
| `run.locate`, 8 ranks of 256 | 11.300 ms |
| `run.when` | 0.005 ms |
| `run.uses`, over 100 epochs | 1.452 ms |
| First lookup in a new epoch, 1,024 items | 0.339 ms |
| A full epoch with `schedule` | 1,047.055 ms |
| NumPy: shuffle a stored array | 292.768 ms |

- Computing an order costs more time than shuffling a stored list: here 3.6 times as much as NumPy for a full epoch of 10 million items. What it saves is memory and the wait before the first batch.
- Just above a power of two, such as 1,048,577, lookups take 2 to 6 times as long, because about half of the results fall outside the range and are computed again.
- Up to 1,024 items are shuffled in memory, which is why lookups are faster there.

## Look-ahead

```shell
uv run python benchmarks/look_ahead.py
```

Average time per step that training waits for its batch. **The storage and the training are simulated.** Reading an item is a pause, and so is the 50 ms of training on each batch of 32 items. Measured on 1 January 2027, in a similar container.

| Storage | One item | Connections | Without look-ahead | With look-ahead |
|---|---|---|---|---|
| Remote | 50 ms | 32 | 59.9 ms | 2.3 ms |
| Remote, slower than training | 100 ms | 64 | 102.7 ms | 4.0 ms |
| Fast local disk | 0.1 ms | 32 | 3.0 ms | 1.0 ms |
| Remote, too few connections | 50 ms | 8 | 202.4 ms | 152.6 ms |

Both ways read the items of a batch at the same time. With look-ahead, they start 4 steps before the batch is needed.

- Look-ahead hides the delay of the storage. Without it, training waits for that delay in every step.
- On a fast local disk there is almost nothing to gain.
- It does not make the storage faster. With 8 connections, reading a batch takes 200 ms and training 50 ms, so training waits for the other 150 ms in any case.
- A PyTorch `DataLoader` with workers reads ahead too. `schedule` is for loops without one, and for fetching files further ahead than the loader does.

## Randomness

```shell
uv run --with grain python benchmarks/quality.py
```

Each number says how many standard deviations the worst of three checks lies from what random orders would give. Random orders themselves reach up to about 4. The checks are described in `quality.py`.

| n | Orders | Random orders | Feistel, 4 rounds | Feistel, 6 rounds | Feistel, 8 rounds | trailmix | Grain |
|---|---|---|---|---|---|---|---|
| 16 | 200,000 | 4 | 24,381 | 1,518 | 89 | 1 |  |
| 64 | 200,000 | 2 | 37,081 | 579 | 10 | 2 |  |
| 128 | 156,250 | 2 | 93,797 | 1,431 | 26 | 2 |  |
| 200 | 100,000 | 1 | 2,988 | 13 | 2 | 2 |  |
| 512 | 39,062 | 1 | 24,611 | 95 | 3 | 2 | 3 |
| 1,024 | 19,531 | 1 | 4,378 | 4 | 1 | 2 | 4 |
| 1,025 | 19,512 | 2 | 1,116 | 2 | 2 | 2 | 3 |
| 2,048 | 9,765 | 2 | 6,552 | 6 | 3 | 3 | 2 |
| 4,096 | 4,882 | 2 | 1,122 | 2 | 2 | 2 | 2 |

- The default is 8 rounds. With 8 rounds, a Feistel network still has patterns at 128 items, and none were found from 200 items up. The package therefore shuffles up to 1,024 items in memory, which leaves a margin.
- With 4 rounds, patterns are clear at every size tested.
- Grain 0.2.19 uses 4 rounds of another cipher on blocks of at least 16 bits. No clear pattern was found, but it was tested with 50 times fewer orders, and only from 512 items up.
- "None found" depends on the number of orders. More orders, or other checks, can find weaker patterns. For a power of two above 1,024, only half of all orderings can occur, which these checks do not show.
