"""Checks shared by everything that can be restored from a saved state."""

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from trailmix._version import ALGO_VERSION


def check_state(state: Mapping[str, Any], keys: Iterable[str]) -> None:
    """Refuse a state from another algorithm, or one that is damaged.

    Everything in a state is an integer, except for the name of the dataset of a run,
    and its segments, which `check_segments` looks at.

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
    _check_keys("the state", state, keys)
    _check_integers("the state", state, set(state) - {"dataset", "segments"})
    if not isinstance(state.get("dataset"), str | None):
        msg = f"the state must have text or null as dataset, got {state['dataset']!r}"
        raise ValueError(msg)


def check_segments(segments: object, layout_keys: Collection[str]) -> None:
    """Refuse segments that do not describe a layout completely.

    A missing policy must not get its default value. Lineage could then be wrong for
    the steps of that segment, and nobody would notice.

    Raises `ValueError` if a segment is damaged.
    """
    if not isinstance(segments, Sequence):
        msg = f"the segments of the state must be a list, got {segments!r}"
        raise ValueError(msg)
    for segment in segments:
        if not isinstance(segment, Mapping):
            msg = f"a segment of the state must be a dictionary, got {segment!r}"
            raise ValueError(msg)
        _check_keys("a segment of the state", segment, {"start_step", *layout_keys})
        numbers = ("start_step", "batch_size", "world_size")
        _check_integers("a segment of the state", segment, numbers)
        if not isinstance(segment["drop_last"], bool):
            msg = (
                "a segment of the state must have true or false as drop_last, "
                f"got {segment['drop_last']!r}"
            )
            raise ValueError(msg)


def _check_keys(owner: str, values: Mapping[str, Any], keys: Iterable[str]) -> None:
    expected = set(keys)
    if set(values) != expected:
        msg = f"{owner} must have the keys {sorted(expected)}, got {sorted(values)}"
        raise ValueError(msg)


def _check_integers(
    owner: str, values: Mapping[str, Any], names: Iterable[str]
) -> None:
    for name in names:
        value = values[name]
        # True is an integer to Python, but not as a number of steps
        if not isinstance(value, int) or isinstance(value, bool):
            msg = f"{owner} must have an integer as {name}, got {value!r}"
            raise ValueError(msg)


def check_same(state: Mapping[str, Any], expected: Mapping[str, int]) -> None:
    """Raise if a parameter that decides the order differs from the saved one.

    Raises `ValueError` if a value differs.
    """
    for name, value in expected.items():
        if state[name] != value:
            msg = f"the state has {name}={state[name]}, expected {value}"
            raise ValueError(msg)
