"""Facts that are written in more than one file.

Nobody should have to remember the other places. If a fact changes in one file, the
test fails and names the file that still has to follow.
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from trailmix import ALGO_VERSION

ROOT = Path(__file__).parents[1]


def read(path: str) -> str:
    """The text of a file in the repository."""
    return (ROOT / path).read_text(encoding="utf-8")


def jobs(workflow: str) -> dict[str, Any]:
    """The jobs of a workflow."""
    return yaml.safe_load(read(f".github/workflows/{workflow}.yml"))["jobs"]


PROJECT = tomllib.loads(read("pyproject.toml"))["project"]


class TestPythonVersions:
    """The classifiers in pyproject.toml say which versions of Python are supported."""

    supported = re.findall(r"Python :: (3\.\d+)", "\n".join(PROJECT["classifiers"]))
    oldest, newest = supported[0], supported[-1]

    def test_installers_accept_them(self) -> None:
        assert PROJECT["requires-python"] == f">={self.oldest}"

    def test_the_justfile_has_them(self) -> None:
        text = read("justfile")
        assert f'oldest := "{self.oldest}"' in text
        assert f'newest := "{self.newest}"' in text
        minor = int(self.newest.removeprefix("3."))
        assert f'upcoming := "3.{minor + 1}"' in text
        assert re.findall(r'\(test-on "([^"]+)"\)', text) == self.supported

    @pytest.mark.parametrize("workflow", ["ci", "full-tests"])
    def test_the_workflows_test_them(self, workflow: str) -> None:
        matrix = jobs(workflow)["test"]["strategy"]["matrix"]
        assert matrix["python"] == self.supported

    def test_other_systems_test_the_oldest_and_newest(self) -> None:
        assert jobs("ci")["test"]["strategy"]["matrix"]["include"] == [
            {"os": system, "python": version}
            for system in ("macos", "windows")
            for version in (self.oldest, self.newest)
        ]


def test_every_job_has_to_pass() -> None:
    """The rules of main require only the last job, so it has to wait for the others."""
    names = set(jobs("ci"))
    assert set(jobs("ci")["passed"]["needs"]) == names - {"passed"}


def test_the_numpy_extra_is_part_of_the_torch_extra() -> None:
    extras = PROJECT["optional-dependencies"]
    assert set(extras["numpy"]) <= set(extras["torch"])


def test_the_changelog_names_the_version_of_the_order() -> None:
    """People look there when trailmix refuses a saved state."""
    rows = re.findall(r"^\| \d.* \| (\d+) \|$", read("CHANGELOG.md"), re.MULTILINE)
    assert int(rows[-1]) == ALGO_VERSION, "add a row to the table in CHANGELOG.md"


@pytest.mark.parametrize("page", ["README.md", "docs/start/index.md"])
def test_the_pages_say_whether_the_package_is_on_pypi(page: str) -> None:
    """The release that adds the first version to the changelog removes the note."""
    released = re.search(r"^## \d", read("CHANGELOG.md"), re.MULTILINE) is not None
    assert ("git+https://" in read(page)) is not released, f"the note in {page}"
