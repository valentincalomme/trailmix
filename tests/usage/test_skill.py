"""The instructions for coding agents, which come with the package.

An agent follows them without checking, so a mistake there costs more than in a page
that a person reads.
"""

import doctest
import re
from pathlib import Path

import pytest

import trailmix

DOCS = Path(__file__).parents[2] / "docs"
SKILL = Path(trailmix.__file__).parent / ".agents/skills/trailmix/SKILL.md"
"""Where tools look in an installed package, see https://library-skills.io/create/."""

TEXT = SKILL.read_text(encoding="utf-8")


def test_the_format_is_right() -> None:
    """Tools skip a skill that breaks the rules of https://agentskills.io/specification."""
    _, header, _ = TEXT.split("---\n", maxsplit=2)
    fields = dict(line.split(": ", maxsplit=1) for line in header.splitlines())
    assert fields.keys() == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert len(fields["description"]) <= 1024, "the description is too long"
    # In YAML, these would start something else than text
    assert not re.search(r": | #", fields["description"])


def test_the_lookups_give_what_it_says() -> None:
    sessions = "\n".join(re.findall(r"```pycon\n(.*?)```", TEXT, re.DOTALL))
    test = doctest.DocTestParser().get_doctest(sessions, {}, "SKILL", None, None)
    result = doctest.DocTestRunner().run(test)
    assert result.attempted > 0
    assert result.failed == 0


def test_the_training_loop_follows_the_run() -> None:
    pytest.importorskip("torch")
    [example] = re.findall(r"```python\n(.*?)```", TEXT, re.DOTALL)
    used: list[list[int]] = []
    example = example.replace("...  # train on", "used.append(batch.tolist())  #")
    names = {"dataset": range(100), "used": used}
    exec(example, names)
    run = trailmix.TrainingRun(n=100, seed=42, batch_size=32)
    assert used == [list(run.batch(step, rank=0)) for step in range(8)]


def test_the_links_go_to_pages() -> None:
    site = "https://valentincalomme.github.io/trailmix/"
    pages = re.findall(rf"\({re.escape(site)}([^)#]+)/[^)]*\)", TEXT)
    assert pages, "there are no links"
    assert [page for page in pages if not (DOCS / f"{page}.md").is_file()] == []
