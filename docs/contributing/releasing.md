# Release a version

`main` is the only long-lived branch. **A release is a pull request that moves the changes into the changelog, and merging it publishes that version.** Merging any other pull request publishes nothing.

1. On a branch, run `just release 0.2.0`. [bump-my-version](https://callowayproject.github.io/bump-my-version/) sets the version, and towncrier moves the files in `changes` into `CHANGELOG.md`. Read the changelog once more, and put the most important changes first. If the order changed since the last release, the table above the versions needs a row for the new `ALGO_VERSION`, or a test fails.
2. Open a pull request called `chore: release 0.2.0`, with nothing else in it.
3. Merge it when CI is green. A version on PyPI can be hidden, but never replaced.

Before the first release, also remove the notes in `README.md` and `docs/start/index.md` that the package is not on PyPI yet. A test fails until they are gone.

The `release` workflow does the rest. It runs every test, publishes to PyPI, and then makes the tag and the GitHub release. It publishes a version only if the changelog has a part about it and there is no tag for it yet. So a correction in an older part of the changelog publishes nothing.

The wheel on PyPI is a smaller copy without comments, which [slimify](https://github.com/valentincalomme/slimify) makes. `just build` runs the tests with the original wheel and with that copy, so what gets published is what was tested. Only the tests that start several processes are left out, because they are slow. CI does this for every pull request too.

If it fails before PyPI, the version number is still free. Merge a fix, open the [release workflow](https://github.com/valentincalomme/trailmix/actions/workflows/release.yml), and press **Run workflow**. If it fails after PyPI, re-run only the failed job.

Before 1.0, a new middle number (0.2.0) can break things, and a new last number (0.1.1) only fixes them. From 1.0 on, only a new first number breaks things.

To let people try a version first, release `0.2.0rc0` in the same way. `pip install trailmix` ignores it, as long as there is a final version. It gets its own part in the changelog, and the release notes of `0.2.0` on GitHub repeat it.

To see what a release would look like, run `just release 0.2.0`, `just build` and `just notes 0.2.0`, and then `git restore --staged --worktree .` to undo it. Commit your own work first.

## How publishing is set up

PyPI trusts one workflow, `release.yml` in `valentincalomme/trailmix`, with the environment `pypi`. No token is stored anywhere. If the repository or the workflow gets another name, change it in the [publishing settings on PyPI](https://pypi.org/manage/project/trailmix/settings/publishing/).

If the environment has a required reviewer, a release waits for their approval before it goes to PyPI.

## When a new Python comes out

Add it to the classifiers in `pyproject.toml`, and run `just test tests/test_in_sync.py`. The tests fail for each other place that has to change: the `justfile`, `ci.yml` and `full-tests.yml`. The next version is then the upcoming one, which the `upcoming-python` workflow tests early.
