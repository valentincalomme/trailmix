"""How the positions of an epoch are divided over steps and ranks."""

from dataclasses import dataclass
from operator import index
from typing import Literal, get_args

Remainder = Literal["pad", "drop", "uneven"]
"""What to do when the items cannot be divided equally over the ranks."""


@dataclass(frozen=True, slots=True)
class BatchLayout:
    """The division of positions over steps and ranks.

    Ranks take turns: rank ``r`` of ``R`` gets positions ``r``, ``r + R``,
    ``r + 2R`` and so on, and cuts them into batches. This is the same division
    as PyTorch's ``DistributedSampler`` followed by a ``DataLoader``.

    It also means that the first ``k`` full steps always use exactly the first
    ``k * batch_size * world_size`` positions. Changing the layout between two
    steps therefore never skips or repeats an item.

    Attributes:
        batch_size: Items per batch on one rank.
        world_size: Number of ranks.
        remainder: What to do when the items do not divide equally over the ranks.
            ``"pad"`` repeats the first items of the epoch, ``"drop"`` leaves out
            the last items, and ``"uneven"`` gives some ranks one item less.
        drop_last: Whether each rank leaves out a last batch that is not full.
    """

    batch_size: int
    world_size: int = 1
    remainder: Remainder = "pad"
    drop_last: bool = False

    def __post_init__(self) -> None:
        """Validate the values."""
        for name in ("batch_size", "world_size"):
            value = index(getattr(self, name))
            if value < 1:
                msg = f"{name} must be at least 1, got {value}"
                raise ValueError(msg)
            object.__setattr__(self, name, value)
        if self.remainder not in get_args(Remainder):
            msg = (
                f"remainder must be one of {get_args(Remainder)}, "
                f"got {self.remainder!r}"
            )
            raise ValueError(msg)
        if not isinstance(self.drop_last, bool):
            msg = f"drop_last must be a bool, got {self.drop_last!r}"
            raise TypeError(msg)

    @property
    def items_per_step(self) -> int:
        """Number of items that all ranks together use in a full step."""
        return self.batch_size * self.world_size

    def items_on_rank(self, items: int, rank: int) -> int:
        """Return how many of ``items`` positions ``rank`` uses, padding included."""
        if self.remainder == "drop":
            count = items // self.world_size
        elif self.remainder == "pad":
            count = -(-items // self.world_size)
        else:
            count = -((rank - items) // self.world_size)
        return count - count % self.batch_size if self.drop_last else count

    def steps(self, items: int) -> int:
        """Return the number of steps needed for ``items`` positions."""
        # No rank has more items than rank 0.
        return -(-self.items_on_rank(items, 0) // self.batch_size)
