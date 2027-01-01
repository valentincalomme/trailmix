"""Which items a model saw at any training step, and when it saw a given item.

Built on a seekable, invertible pseudorandom permutation of ``0..n-1``.
"""

from trailmix._batches import BatchStream
from trailmix._core import SeekablePermutation
from trailmix._epochs import EpochPermutations
from trailmix._layout import BatchLayout, Remainder
from trailmix._lineage import ItemUse, Segment, StepItems, TrainingRun
from trailmix._stream import ItemStream
from trailmix._version import ALGO_VERSION

__all__ = [
    "ALGO_VERSION",
    "BatchLayout",
    "BatchStream",
    "EpochPermutations",
    "ItemStream",
    "ItemUse",
    "Remainder",
    "SeekablePermutation",
    "Segment",
    "StepItems",
    "TrainingRun",
]
