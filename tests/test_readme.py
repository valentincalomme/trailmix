"""GitHub and PyPI can't include files, so the README holds its own examples."""

import doctest
from pathlib import Path


def test_readme_examples_run() -> None:
    readme = Path(__file__).parent.parent / "README.md"
    result = doctest.testfile(str(readme), module_relative=False)
    assert result.attempted > 0
    assert result.failed == 0
