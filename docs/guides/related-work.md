# Related work

Checked on 25 December 2026. "Source" means the code was read. "Docs" means only the published documentation was read. No package was benchmarked.

A seekable permutation computes the item at any position of a shuffled order without storing the order. The technique is a small cipher over a power-of-two range, applied again until the result falls inside `[0, n)` (cycle-walking). It comes from Black and Rogaway, [Ciphers with Arbitrary Finite Domains](https://web.cs.ucdavis.edu/~rogaway/papers/subset.pdf) (2002).

Several Python packages already provide it, some with the inverse lookup and some with a PyTorch sampler.

## Python packages

| Package | Item at position | Position of item | Epochs built in | Saved state | Sharding | PyTorch | Checked |
|---|---|---|---|---|---|---|---|
| [pygfc](https://github.com/maxmouchet/gfc) 1.2.0 | Yes | Yes (`inv`) | No | No | No | No | Source |
| [smallperm](https://pypi.org/project/smallperm/) 0.1.12 | Yes | Yes (`backward`) | No, a recipe | No | No, a recipe | No | Docs |
| [shufflish](https://github.com/jfolz/shufflish) 0.1.0 | Yes | Yes (`invert`) | No | No | By slicing | No | Docs |
| [GuideLoom](https://github.com/guidelabs/guideloom) 1.2.0 | Yes | Yes (`unshuffle`) | Yes | Yes | Yes | Yes, a full data loader | Source |
| [feistpy](https://github.com/jnordberg/feistpy) 1.1.2 | Through its dataset wrapper | No | Yes (`set_epoch`) | No | Yes | Yes, a sampler | Source |
| [Grain](https://github.com/google/grain) 0.2.19 | Yes | No | Yes | Yes | Yes | Experimental, unreleased | Source |
| [Lhotse](https://github.com/lhotse-speech/lhotse) 2.0.1, `LazyShuffledRange` | Yes | No | No | Yes | Yes | Within its speech pipeline | Source |
| [Megatron-Energon](https://github.com/NVIDIA/Megatron-Energon) 8.0.0, `FeistelPermutation` | Yes | No | Through the loader | Through the loader | Through the loader | Yes, a full data loader | Source |
| [TensorFlow](https://www.tensorflow.org/api_docs/python/tf/random/experimental/index_shuffle) `index_shuffle` | Yes | No | No | No | No | No | Source |

None of these was found to offer a function that answers "which items were in batch t?" or "at which training step was item x used?".

Notes on each package:

- **pygfc** has been on PyPI since 2021 and had a release in November 2026. It is a compiled C extension that uses the Speck cipher as its round function.
- **smallperm** is a compiled Rust extension. Its last release was in June 2024.
- **shufflish** uses an affine cipher, `(i * prime + offset) % n`. Its documentation says the result is not as random as a true shuffle, and that updates may change the order.
- **GuideLoom** resumes with a different batch size or number of ranks. It keeps the order stable within a major version, but its checkpoints do not record the package version. It needs Python 3.13 and brings its own storage formats.
- **feistpy** builds on pygfc. It has truncate, pad and uneven policies for uneven shards. Its last release was in November 2023. It uses `seed + epoch` as the key, plus the rank in its default mode.
- **Grain** uses `seed + epoch` as the key, so seed 42 in epoch 1 gives the same order as seed 43 in epoch 0. Its seed is 32-bit.
- **Lhotse** refuses to resume with a different number of shards.
- **Megatron-Energon** uses 8 rounds. Its source reports a measurable bias at small sizes with fewer.
- **TensorFlow** and **Grain** use 4 rounds in their Python shuffles. The headers of both C++ functions recommend 8.

Two further packages describe the same technique in their documentation: [datarax](https://pypi.org/project/datarax/), which uses Grain's shuffle for JAX, and [loaderx](https://pypi.org/project/loaderx/), a single-host loader aimed at JAX.

## Known edge case in Grain

Grain's C++ `index_shuffle` is not a permutation when `n` is one more than an even power of two, from 65,537 upwards. The block size is computed as `ceil(log2(n - 1))`, which is one bit too small for the last index.

Running that function at commit `2aabec9`, with two seeds and 4 rounds:

| n | Items returned twice | Items never returned |
|---|---|---|
| 65,536 | 0 | 0 |
| 65,537 | 1 | 1 |
| 65,538 | 0 | 0 |
| 262,145 | 1 | 1 |
| 1,048,577 | 1 | 1 |

TensorFlow's source has the same block-size line. It was read, not run.

## Outside Python

- [dchest/perm](https://github.com/dchest/perm) for Go: a 4-round Feistel network with forward and inverse lookup.
- [kpermute](https://github.com/Eignex/kpermute) for Kotlin: shuffles large ranges and obfuscates IDs.
- [Constant time stateless shuffling and grouping](https://careers.ea.com/seed/news/constant-time-stateless-shuffling) by EA SEED (2023): the same idea for graphics, including the inverse.

## Why the PyTorch default uses memory

PyTorch's `RandomSampler` builds `torch.randperm(n).tolist()` for each pass when it samples without replacement ([source](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/sampler.py), copy read from November 2026).
