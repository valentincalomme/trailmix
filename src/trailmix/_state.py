"""Checks shared by everything that can be restored from a saved state."""

from collections.abc import Iterable, Mapping
from typing import Any

from trailmix._version import ALGO_VERSION


def check_state(state: Mapping[str, Any], keys: Iterable[str]) -> None:
    """Raise unless ``state`` has this algorithm version and exactly these keys.

    Raises `ValueError` if the state cannot be used. Continuing would silently give a
    different order.
    """
    version = state.get("algo_version")
    if version != ALGO_VERSION:
        msg = (
            f"the state was saved with algo_version {version}, but this version of "
            f"trailmix uses {ALGO_VERSION}, which gives a different order"
        )
        raise ValueError(msg)
    if set(state) != set(keys):
        msg = f"the state must have the keys {sorted(keys)}, got {sorted(state)}"
        raise ValueError(msg)


def check_same(state: Mapping[str, Any], expected: Mapping[str, int]) -> None:
    """Raise if a parameter that decides the order differs from the saved one.

    Raises `ValueError` if a value differs.
    """
    for name, value in expected.items():
        if state[name] != value:
            msg = f"the state has {name}={state[name]}, expected {value}"
            raise ValueError(msg)
