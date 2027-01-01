"""Runs the Python session that the recording on the home page shows."""

import re
from code import InteractiveConsole
from collections.abc import Iterator
from pathlib import Path

import pytest

TAPE = Path(__file__).parents[1] / "docs" / "demo.tape"


def typed_lines() -> Iterator[str]:
    """What the script types, up to each time that it presses Enter."""
    line = ""
    for command in TAPE.read_text("utf-8").splitlines():
        if typed := re.fullmatch(r'Type "(.*)"', command):
            line += typed[1]
        elif command == "Enter":
            yield line
            line = ""


def sessions() -> list[list[str]]:
    """The lines of each Python session, without the commands to start and leave it."""
    found: list[list[str]] = []
    python = False
    for line in typed_lines():
        if line == "python -q":
            python = True
            found.append([])
        elif line == "exit()":
            python = False
        elif python:
            # The recorded Python indents by itself. A console in a test doesn't.
            after_colon = bool(found[-1]) and found[-1][-1].endswith(":")
            found[-1].append(f"    {line}" if after_colon else line)
    return found


def test_the_recording_shows_what_python_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second session only has the file that the first one saved."""
    monkeypatch.chdir(tmp_path)
    first, second = sessions()

    for lines in (first, second):
        console = InteractiveConsole()
        for line in lines:
            console.push(line)

    printed = capsys.readouterr()
    assert printed.err == ""
    assert printed.out.splitlines() == [
        "(409, 170, 998, 841)",
        "((409, 170, 998, 841),)",
        "[120, 434, 690, 960]",
    ]
