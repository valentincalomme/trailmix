"""The results of the benchmarks: writes them, and gives them to the pages.

Everything measured is in ``results.json``. The documentation takes its tables and
numbers from there. Only the README has copies, which ``tests/test_readme.py`` compares.
"""

from __future__ import annotations

import json
import os
import platform
import re
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from zensical.extensions.macros import MacroEnv

RESULTS = Path(__file__).with_suffix(".json")
MOST_ITEMS = 100_000_000
"""The texts compare the samplers at this number of items."""


def save(name: str, packages: tuple[str, ...], **data: object) -> None:
    """Replace the results of one benchmark, and keep the others."""
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    results[name] = {
        "measured": datetime.now(UTC).date().isoformat(),
        "environment": describe_environment(packages),
        **data,
    }
    text = json.dumps(results, indent=1, ensure_ascii=False)
    RESULTS.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote the results of {name} to {RESULTS}")


def describe_environment(packages: tuple[str, ...]) -> str:
    """Return the versions and the processor, as the pages show them."""
    python = f"Python {platform.python_version()}"
    versions = ", ".join([python, *(f"{name} {version(name)}" for name in packages)])
    processor = platform.processor() or platform.machine()
    if (information := Path("/proc/cpuinfo")).exists():
        names = re.findall(r"model name\s*: (.+)", information.read_text("utf-8"))
        processor = names[0] if names else processor
    return f"{versions} on {os.cpu_count()} cores of {processor}"


def read_results() -> dict[str, Any]:
    """Return all results, with the numbers that the texts need."""
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    operations = results["speed"]["operations"]
    samplers = {
        row["sampler"]: row
        for row in results["memory"]["rows"]
        if row["n"] == MOST_ITEMS
    }
    return results | {
        "epoch_ratio": operations["A full epoch with `schedule`"]
        / operations["NumPy: shuffle a stored array"],
        "stored": samplers["RandomSampler"],
        "computed": samplers["LineageBatchSampler"],
        "storage": {row["storage"]: row for row in results["look_ahead"]["rows"]},
    }


def define_env(env: MacroEnv) -> None:
    """Give the results to the pages. Zensical calls this for a page with macros."""
    env.variables["benchmarks"] = read_results()
