# All commands of this repository. Run `just` to list them.
# The git hooks and the workflows call these recipes too.

isolated := "uv run --isolated --no-default-groups --group test"

_default:
    @just --list

# Run the checks to pass before every commit: lint, types and tests
check: lint typecheck test

# Run everything that the workflows run
ci: lint typecheck loaders test test-all docs

# Check the formatting and lint the code
lint:
    uv run ruff format --check
    uv run ruff check

# Format the code and fix what ruff can fix
fix:
    uv run ruff check --fix
    uv run ruff format

# Check the types with ty
typecheck:
    uv run --group integrations ty check

# Run the tests with NumPy, PyTorch and the real loaders: just test -k lineage
test *args:
    uv run --group integrations pytest {{ args }}

# Fail if a real loader is missing, where the tests would only be skipped
loaders:
    uv run --group integrations python -c "import datasets, torch, torchdata"

# Run the tests on one Python version, without and with NumPy: just test-on 3.12
test-on python:
    {{ isolated }} --python {{ python }} pytest
    {{ isolated }} --python {{ python }} --extra numpy pytest

# Run the tests with the oldest versions that pyproject.toml allows
test-lowest:
    uv run --isolated --no-project --python 3.10 --with . --with pytest --with hypothesis --with "numpy==1.24.*" --with "torch==2.1.*" --with "torchdata==0.8.*" pytest

# Run the tests on every supported Python version, and with the oldest dependencies
test-all: (test-on "3.10") (test-on "3.11") (test-on "3.12") (test-on "3.13") (test-on "3.14") test-lowest

# Test the examples that the docs and the README show
test-examples:
    uv run pytest tests/usage tests/test_docs.py tests/test_readme.py

# Build the site into site/
docs:
    uv run --group docs zensical build --clean --strict

# Preview the site while you write
serve-docs:
    uv run --group docs zensical serve

# Install the git hooks
hooks:
    prek install --prepare-hooks
