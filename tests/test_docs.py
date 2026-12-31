"""Checks that the documentation and the code stay in step."""

import re
from pathlib import Path

import trailmix

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
PAGES = {path: path.read_text("utf-8") for path in DOCS.rglob("*.md")}
USAGE = ROOT / "tests" / "usage"

INCLUDE = re.compile(r'^\s*--8<-- "([^":]+)(?::([\w-]+))?"$', re.MULTILINE)
SECTION = re.compile(r"# --8<-- \[start:([\w-]+)\]")

Include = tuple[str, str]


def includes() -> set[Include]:
    return {match for text in PAGES.values() for match in INCLUDE.findall(text)}


def sections() -> set[Include]:
    return {
        (path.relative_to(ROOT).as_posix(), name)
        for path in USAGE.rglob("*.py")
        for name in SECTION.findall(path.read_text("utf-8"))
    }


def test_every_public_name_is_in_the_reference() -> None:
    documented = {
        name
        for text in PAGES.values()
        for name in re.findall(r"^::: trailmix\.(\w+)$", text, re.MULTILINE)
    }
    assert documented == set(trailmix.__all__)


def test_every_include_exists() -> None:
    files = {(path, name) for path, name in includes() if not name}
    assert all((ROOT / path).is_file() for path, _ in files)
    assert includes() - files <= sections()


def test_every_example_is_shown_in_the_docs() -> None:
    assert sections() - includes() == set()


def test_python_code_in_the_docs_comes_from_tests() -> None:
    # Only imports from the standard library may be written in a page itself.
    allowed = re.compile(
        r'(--8<-- ".*"|import \w+|from concurrent\.futures import .*)?'
    )
    for path, text in PAGES.items():
        for block in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
            for line in block.splitlines():
                assert allowed.fullmatch(line), f"{path}: {line}"


def test_every_output_is_shown_in_the_docs() -> None:
    outputs = {path.relative_to(ROOT).as_posix() for path in USAGE.glob("output/*")}
    assert outputs - {path for path, _ in includes()} == set()


def test_every_include_is_spelled_right() -> None:
    # Zensical shows a line with an extra space as text, without a warning.
    for path, text in PAGES.items():
        lines = [line for line in text.splitlines() if "--8<--" in line]
        wrong = [ln for ln in lines if not INCLUDE.match(ln) and "`# --8<--" not in ln]
        assert wrong == [], path


def test_every_page_is_in_the_navigation() -> None:
    # Python 3.10 has no TOML parser, so this looks at the text.
    navigation = (ROOT / "zensical.toml").read_text("utf-8")
    listed = re.findall(r'"([\w/-]+\.md)"', navigation)
    assert sorted(listed) == sorted(p.relative_to(DOCS).as_posix() for p in PAGES)


def test_every_guide_is_on_the_overview() -> None:
    overview = PAGES[DOCS / "guides" / "index.md"]
    guides = {path.name for path in PAGES if path.parent.name == "guides"}
    assert {name for name in guides if f"]({name})" not in overview} == {"index.md"}


def test_every_link_between_pages_works() -> None:
    for path, text in PAGES.items():
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text):
            assert (path.parent / target).is_file(), f"{path}: {target}"


def test_every_command_in_the_docs_is_in_the_justfile() -> None:
    recipes = re.findall(
        r"^([\w-]+)[^\n]*:(?!=)", (ROOT / "justfile").read_text(), re.M
    )
    pages = [*PAGES.values(), (ROOT / "CONTRIBUTING.md").read_text("utf-8")]
    used = {
        name for text in pages for name in re.findall(r"(?m)(?:^|`)just ([\w-]+)", text)
    }
    assert used, "no page names a command"
    assert used <= set(recipes)
