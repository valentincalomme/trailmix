"""GitHub and PyPI can't include files, so the README holds its own examples."""

import doctest
import re
from pathlib import Path

from benchmarks.results import read_results

README = (Path(__file__).parent.parent / "README.md").read_text("utf-8")


def test_the_examples_run() -> None:
    sessions = "\n".join(re.findall(r"```pycon\n(.*?)```", README, re.DOTALL))
    test = doctest.DocTestParser().get_doctest(sessions, {}, "README", None, None)
    result = doctest.DocTestRunner().run(test)
    assert result.attempted > 0
    assert result.failed == 0


def test_every_link_is_complete() -> None:
    """Relative links work on GitHub, and break on PyPI."""
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert [link for link in links if not link.startswith("https://")] == []


def test_the_measurements_are_those_of_the_benchmarks() -> None:
    """The documentation takes them from the file with results, and the README can't."""
    results = read_results()
    stored, computed = (results[name]["bytes"] for name in ("stored", "computed"))
    assert f"used {stored / 1e9:.1f} GB" in README
    assert f"about {results['epoch_ratio']:.1f} times as long" in README
    # This one varies between runs, so the texts round it
    assert "about 1 MB" in README
    assert 0.3e6 <= computed < 1.5e6, "the texts say about 1 MB"
