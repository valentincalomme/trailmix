"""Which items a model saw at any training step, and when it saw a given item.

Built on a seekable, invertible pseudorandom permutation of ``0..n-1``.
"""

from trailmix._batches import BatchStream
from trailmix._core import SeekablePermutation
from trailmix._epochs import PermutationStream
from trailmix._layout import BatchLayout
from trailmix._lineage import ItemUse, Segment, StepItems, TrainingRun
from trailmix._stream import IndexStream
from trailmix._version import ALGO_VERSION

__all__ = [
    "ALGO_VERSION",
    "BatchLayout",
    "BatchStream",
    "IndexStream",
    "ItemUse",
    "PermutationStream",
    "SeekablePermutation",
    "Segment",
    "StepItems",
    "TrainingRun",
]
