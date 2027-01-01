# How to help

Read this part in the [documentation of the version in development](https://valentincalomme.github.io/trailmix/dev/contributing/), because that of the last release can be behind `main`.

## Report a problem or suggest something

[Open an issue](https://github.com/valentincalomme/trailmix/issues/new). For a problem, add the parameters of the run, what you expected, and the versions of trailmix and Python. Do the same before you build something new, so that you don't build what doesn't fit. For something that puts people at risk, follow the [security policy](https://github.com/valentincalomme/trailmix/security/policy) instead.

## Set up the project

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems). [mise](https://mise.jdx.dev/getting-started.html) installs both, with the versions that this repository uses:

```sh
mise trust && mise install
just install   # sets up .venv and the git hooks
just check     # runs the linter, type checker and tests
```

`just install` downloads PyTorch, which is large.

`just` lists all commands. The workflows and the git hooks call the same ones. These are the ones you need most:

| Command | What it does |
| --- | --- |
| `just check` | Runs the linter, type checker and tests |
| `just fix` | Fixes what the linter can fix, and formats the code |
| `just test -k lineage` | Runs some of the tests |
| `just test-on 3.12` | Runs the tests on another Python version, without and with NumPy |
| `just test-lowest` | Runs the tests with the oldest dependencies that are allowed |
| `just serve-docs` | Shows this site while you work on it |
| `just record` | Makes the recording on the home page |
| `just links` | Finds dead links, also on other sites. This runs every week, and not on each pull request |
| `just ci` | Runs what the workflows run, except for other systems |

## Find your way

From the inside out:

| Place | What is there |
| --- | --- |
| `_rounds.py`, `_feistel.py`, `_table.py` | The keys, the cipher, and the shuffled list for small datasets |
| `_core.py` | `SeekablePermutation`, one order with lookup in both directions |
| `_epochs.py`, `_stream.py` | An order for each epoch, and the endless stream of items |
| `_layout.py`, `_lineage.py`, `_batches.py` | Steps and ranks, `TrainingRun`, and the stream of batches |
| `_arrays.py`, `torch.py` | What needs NumPy or PyTorch. Nothing else imports them at the start |
| `tests` | A file for each subject |
| `tests/properties` | What is true for any input, tested with made-up examples |
| `tests/usage` | The examples that this site shows |
| `benchmarks` | The scripts behind [the benchmarks](../reference/benchmarks.md), and `results.json` with what they measured |

The Python files are in `src/trailmix`. [How it works](../guides/how-it-works.md) explains the cipher, and [Steps, ranks and resuming](steps-and-ranks.md) the arithmetic.

## Don't change the order by accident

Someone who trained a model a year ago must still get the right answers. So the same parameters always have to give the same order. `TestStability` in `tests/test_orders.py` compares it with fixed outputs. If one of its tests fails, undo the change. If you change the order on purpose, `ALGO_VERSION` has to go up, so that old states are refused instead of misread.

## Write tests and documentation

- Name a test after what the package should do, so that a failure explains itself.
- If you change how people use the package, change [the instructions for coding agents](../guides/agents.md) too. They are in `src/trailmix/.agents`.
- Every example in the documentation comes from `tests/usage`. Put new code there, between `# --8<-- [start:name]` and `# --8<-- [end:name]`, and include it in the page. The same goes for error messages, which are files in `tests/usage/output`.
- The class reference comes from the docstrings. To change a text there, change the docstring.
- Measurements are only in `benchmarks/results.json`. `just benchmark speed` measures one part again and writes it there, and the pages take their numbers from that file. Read them afterwards, to see if their conclusions still hold. A test compares the copies in the README.
- Tests also fail when a public name isn't in the reference, a page isn't in the navigation, no page shows an example, or a link between pages is broken.

The recording on the home page comes from the script `docs/demo.tape`, which [VHS](https://github.com/charmbracelet/vhs) runs. The `deploy-docs` workflow makes it when the documentation is published, so it is not in the repository. To try out a script, run `just record` and open `site/assets/demo.gif`. This needs mise, which then downloads VHS, ffmpeg and the font. A pull request that changes the script gets a preview from the `record` workflow, under "Artifacts" in its run. `tests/test_demo.py` compares what the session prints.

To add a page, put it in `start`, `guides`, `reference` or `contributing`, and add it to `nav` in `zensical.toml` and to the `index.md` of its folder.

## Open a pull request

[Commits and pull requests](pull-requests.md) has the format for titles, commits and the changelog. Read the [design decisions](decisions.md) first if you change how the package behaves.
