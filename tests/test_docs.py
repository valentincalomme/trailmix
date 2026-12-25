"""Checks that the documentation and the code stay in step."""

import re
from pathlib import Path

import trailmix

ROOT = Path(__file__).parent.parent
PAGES = {path: path.read_text("utf-8") for path in (ROOT / "docs").rglob("*.md")}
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
