# The only place where commands are written. CI and the git hooks call these too.

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# The oldest and newest supported version, and the one without a final release

oldest := "3.11"
newest := "3.15"
upcoming := "3.16"

# Runs in an environment of its own, and leaves .venv and uv.lock as they are

isolated := "uv run --isolated --no-default-groups --group test"
pytest := "pytest -c .config/pytest.toml --rootdir . --cov-config .config/coverage.toml"

# Without --dir, towncrier looks for the changes in .config

towncrier := "--config .config/towncrier.toml --dir ."

# PyTorch and the real loaders. They are large, so only the recipes that need them ask for them.

loaders := "--group integrations"
code := "src tests benchmarks"

# List the commands
default:
    @just --list

# Set up .venv and the git hooks
[group("setup")]
install:
    uv sync {{ loaders }}
    uv run prek install --prepare-hooks

# Upgrade uv, just, VHS and all dependencies. Needs mise.
[group("setup")]
upgrade:
    mise --env record upgrade --bump
    mise --env record lock
    uv lock --upgrade
    uv sync {{ loaders }}

# Run the linters, type checker and tests
[group("check")]
check: lint typecheck test

# Run what CI runs, except for the other systems and Python versions
[group("check")]
ci: check changes docs build

# Run the linters, and all git hooks that check files
[group("check")]
lint:
    uv run actionlint
    uv run ast-grep scan --rule .config/ast-grep.yml {{ code }}
    just --fmt --check
    uv run deptry src
    uv run ruff check --no-fix {{ code }}
    uv run ruff format --check {{ code }}
    uv run rumdl check .
    uv run ryl check --config-file .config/ryl.toml .
    uv run ryl format --config-file .config/ryl.toml --check .
    uv run tombi lint --offline --error-on-warnings
    uv run tombi format --offline --check
    uv run zizmor --offline --no-progress .
    uv run prek run --all-files --skip lint --skip typecheck

# Run the type checker
[group("check")]
typecheck:
    uv run {{ loaders }} ty check --config-file .config/ty.toml

# Fix what the linters can fix, and format the code
[group("check")]
fix:
    just --fmt
    uv run ruff check --fix {{ code }}
    uv run ruff format {{ code }}
    uv run rumdl fmt .
    uv run ryl format --config-file .config/ryl.toml .
    uv run tombi format --offline

# Check the messages of the commits that are not on main yet
[group("check")]
check-commits base="origin/main":
    uv run cz --config .config/commitizen.toml check --rev-range {{ quote(base + "..HEAD") }}

# Check the title of a pull request, which has the same format as a commit
[group("check")]
check-title title:
    uv run cz --config .config/commitizen.toml check --message={{ quote(title) }}

# Check that a branch adds or changes an entry for the changelog, or is a release
[group("check")]
check-change base="origin/main":
    uv run towncrier check {{ towncrier }} --compare-with {{ quote(base) }}

# Check one commit message. The git hook calls this.
[private]
check-message file:
    @uv run cz --config .config/commitizen.toml check --commit-msg-file {{ quote(file) }}

# Run all tests and check that they cover every line, or run some, such as `just test -k lineage`
[group("test")]
test *args:
    uv run {{ loaders }} {{ pytest }} {{ if args == "" { "--cov" } else { "" } }} {{ args }}

# Run the property tests with thousands of new examples
[group("test")]
explore:
    uv run {{ loaders }} {{ pytest }} --hypothesis-profile=explore tests/properties

# Run a benchmark again, such as `just benchmark speed`, and write down what it measures
[group("test")]
benchmark name:
    uv run {{ loaders }} {{ if name == "quality" { "--with grain" } else { "" } }} python -m benchmarks.{{ name }}

# Run the tests on one Python version, such as 3.14, without and with NumPy
[group("test")]
test-on python *args:
    {{ isolated }} --python {{ python }} {{ pytest }} {{ args }}
    {{ isolated }} --python {{ python }} --extra numpy {{ pytest }} {{ args }}

# Run the tests with the lowest versions that pyproject.toml allows
[group("test")]
test-lowest *args:
    {{ isolated }} --python {{ oldest }} --resolution lowest-direct {{ loaders }} --extra torch {{ pytest }} {{ args }}

# Run the tests with the newest versions that exist, instead of those in uv.lock
[group("test")]
test-highest *args:
    {{ isolated }} --python {{ newest }} --upgrade {{ loaders }} --extra torch {{ pytest }} {{ args }}

# Run the tests on the upcoming Python. Without NumPy, which has no wheels for it yet.
[group("test")]
test-upcoming *args:
    {{ isolated }} --python {{ upcoming }} --upgrade {{ pytest }} {{ args }}

# Run the tests on every supported version, and with the lowest and highest dependencies
[group("test")]
test-all: (test-on "3.11") (test-on "3.12") (test-on "3.13") (test-on "3.14") (test-on "3.15") test-lowest test-highest

# Test the examples that the docs and the README show
[group("test")]
test-examples: (test "tests/usage tests/test_docs.py tests/test_readme.py")

# Build the documentation in site/, failing on any warning
[group("docs")]
docs:
    uv run python -m zensical build --clean --strict
    @# The badge of slimify in the README reads site/badge.json, which is published with the site
    uv build --wheel --clear --out-dir built
    uv run --group release slimify badge --config .config/slimify.toml built/*.whl --format json -o site/badge.json

# Show the documentation while you work on it
[group("docs")]
serve-docs:
    uv run python -m zensical serve

# Record the Python session on the home page, to look at in site/assets/demo.gif. Needs mise, which gets the rest.
[group("docs")]
record:
    @# The newest Python, because it has colours and indents by itself, which the script counts on
    mise --env record exec -- uv run --isolated --no-default-groups --python {{ newest }} vhs docs/demo.tape

# Find dead links in the documentation and the README, on the internet too
[group("docs")]
links: docs
    uv run lychee --config .config/lychee.toml --remap "^https://valentincalomme.github.io/trailmix(/dev)? file://{{ justfile_directory() }}/site" site README.md CONTRIBUTING.md .github/SECURITY.md

# Build the package, slim the wheel, test what gets published, and check how PyPI will show it
[group("release")]
build:
    @# The wheel is made from the source distribution, so this fails if a file is missing there
    uv build --clear --out-dir built
    uv build --sdist --clear
    uv run --group release slimify slim --config .config/slimify.toml built/*.whl -o dist
    @# Imports every module of both wheels, and runs the tests with each instead of with src.
    @# Those that start several processes are slow, so only `just test` has them. slimify keeps
    @# Python from saving bytecode, and then every loader worker would compile PyTorch again.
    uv run --compile-bytecode {{ loaders }} --group release slimify verify built/*.whl dist/*.whl --command "python -m {{ pytest }} -k 'not processes'"
    @# This fails if the wheel in dist was not slimmed
    uv run --group release slimify check dist/*.whl --forbid-comments all
    @# Only the wheel can give it the package, and nothing else is installed
    uv run --isolated --no-project --with "{{ justfile_directory() }}/dist/trailmix-$(uv version --short)-py3-none-any.whl" python -I -c "from trailmix import TrainingRun; print(TrainingRun(n=10, seed=42, batch_size=2).batch(step=1, rank=0))"
    uv run --group release twine check --strict dist/*

# Describe a change for the changelog, such as `just change added`
[group("release")]
change type:
    uv run towncrier create {{ towncrier }} +.{{ type }}.md

# Show what the changelog will say about the next release
[group("release")]
changes:
    uv run towncrier build {{ towncrier }} --draft --version next

# Set the version and date the changelog, such as `just release 0.1.0`. Publishes nothing.
[group("release")]
release version: number-changes
    uv run --group release bump-my-version bump --config-file .config/bumpversion.toml --current-version "$(uv version --short)" --new-version {{ version }}
    uv lock
    uv run towncrier build {{ towncrier }} --yes --version "$(uv version --short)"

# Name each entry after its pull request, so that the changelog links to it. Nobody knows that
# number while writing the entry, but the squashed commit that added it ends with it.
[private]
number-changes:
    #!/usr/bin/env bash
    set -euo pipefail
    shopt -s nullglob
    for entry in changes/+*.md; do
        title="$(git log --max-count=1 --diff-filter=A --format=%s -- "$entry")"
        if ! [[ "$title" =~ \(#([0-9]+)\)$ ]]; then
            echo "$entry gets no link, because no merged pull request added it"
            continue
        fi
        kind="${entry#*.}"
        new="changes/${BASH_REMATCH[1]}.$kind"
        # One pull request can have several entries of a kind
        for (( n = 1; ; n++ )); do
            if ! [ -e "$new" ]; then break; fi
            new="changes/${BASH_REMATCH[1]}.${kind%.md}.$n.md"
        done
        git mv "$entry" "$new"
    done

# Print what the changelog says about a version. A final one includes its trial versions.
[group("release")]
notes version:
    @awk '/^## / { found = index($2 "rc", "{{ version }}rc") == 1; if (found && $2 != "{{ version }}") print; next } found { print; lines++ } END { exit !lines }' CHANGELOG.md
