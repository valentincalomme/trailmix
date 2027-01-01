# Release a version

`main` is the only long-lived branch. **A release is a pull request that moves the changes into the changelog, and merging it publishes that version.** Merging any other pull request publishes nothing.

1. On a branch, run `just release 0.2.0`. [bump-my-version](https://callowayproject.github.io/bump-my-version/) sets the version, each entry gets the number of its pull request, and towncrier moves the files in `changes` into `CHANGELOG.md`. Read the changelog once more, and put the most important changes first. If the order changed since the last release, the table above the versions needs a row for the new `ALGO_VERSION`, or a test fails.
2. Open a pull request called `chore: release 0.2.0`, with nothing else in it.
3. Merge it when CI is green. A version on PyPI can be hidden, but never replaced.

Before the first release, also remove the notes in `README.md` and `docs/start/index.md` that the package is not on PyPI yet. A test fails until they are gone.

The `release` workflow does the rest. It runs the same checks as a pull request and every test on every system and version of Python, publishes to PyPI, makes the tag and the GitHub release, and publishes [the documentation of that version](#what-the-site-shows). It publishes a version only if the changelog has a part about it and there is no tag for it yet. So a correction in an older part of the changelog publishes nothing.

The wheel on PyPI is a smaller copy without comments, which [slimify](https://github.com/valentincalomme/slimify) makes. `just build` runs the tests with the original wheel and with that copy, so what gets published is what was tested. Only the tests that start several processes are left out, because they are slow. CI does this for every pull request too.

If it fails before PyPI, the version number is still free. Merge a fix, open the [release workflow](https://github.com/valentincalomme/trailmix/actions/workflows/release.yml), and press **Run workflow**. If it fails after PyPI, re-run only the failed job.

Before 1.0, a new middle number (0.2.0) can break things, and a new last number (0.1.1) only fixes them. From 1.0 on, only a new first number breaks things.

To let people try a version first, release `0.2.0rc0` in the same way. `pip install trailmix` ignores it, as long as there is a final version. It gets its own part in the changelog, and the release notes of `0.2.0` on GitHub repeat it.

To see what a release would look like, run `just release 0.2.0`, `just build` and `just notes 0.2.0`, and then `git restore --staged --worktree .` to undo it. Commit your own work first.

## How publishing is set up

PyPI trusts one workflow, `release.yml` in `valentincalomme/trailmix`, with the environment `pypi`. No token is stored anywhere. If the repository or the workflow gets another name, change it in the [publishing settings on PyPI](https://pypi.org/manage/project/trailmix/settings/publishing/).

If the environment has a required reviewer, a release waits for their approval before it goes to PyPI.

## What the site shows

| Address | Version |
| --- | --- |
| [`/trailmix/`](https://valentincalomme.github.io/trailmix/) | The last release. Trial versions only count until there is a final one |
| [`/trailmix/dev/`](https://valentincalomme.github.io/trailmix/dev/) | `main`, with a banner that says so |

The `deploy-docs` workflow builds both, at each push to `main` and after each release. So a change shows up in `dev` at once, and at the main address when it is released. That also goes for a correction in the text. If one can't wait, release a new version.

A page that is new on `main` already has its later address too, with the same banner. Link to the main address, except in texts for contributors, which need `dev`.

To see the banner, run `MIKE_DOCS_VERSION=dev just docs` and open `site/index.html`. A pull request that changes the workflow also builds the whole site, which you find under "Artifacts" in its run.

## When a new Python comes out

Add it to the classifiers in `pyproject.toml`, and run `just test tests/test_in_sync.py`. The tests fail for each other place that has to change: the `justfile`, `ci.yml` and `full-tests.yml`. The next version is then the upcoming one, which the `upcoming-python` workflow tests early.
