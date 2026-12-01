"""The measures of a run: how many accesses, and how many PEs use the same cell."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from unipram.display import counted
from unipram.model import Model

__all__ = ["Statistics", "StepStats"]


@dataclass(frozen=True)
class StepStats:
    """What a step did, as the shared memory sees it.

    :ivar readers_of_one_cell: the largest number of readers of a cell.
    :ivar writers_of_one_cell: the largest number of writers of a cell.
    :ivar accesses_of_one_pe: the largest number of accesses by one PE.
    :ivar reads: the sum of the numbers of readers of all the cells.
    :ivar writes: the sum of the numbers of writers of all the cells.
    """

    readers_of_one_cell: int
    writers_of_one_cell: int
    accesses_of_one_pe: int
    reads: int
    writes: int

    @classmethod
    def measure(cls, readers: Collection[int], writers: Collection[int],
                accesses: Collection[int]) -> StepStats:
        """Measure a step.

        :param readers: the number of PEs that read each cell.
        :param writers: the number of PEs that write each cell.
        :param accesses: the number of accesses of each PE.
        """
        return cls(max(readers, default=0), max(writers, default=0),
                   max(accesses, default=0), sum(readers), sum(writers))


class Statistics:
    """The measures of the steps that succeeded; ``str(statistics)`` summarises them.

    :ivar history: one ``StepStats`` per step, in order.
    """

    def __init__(self) -> None:
        self.history: list[StepStats] = []

    @property
    def concurrent_reads(self) -> int:
        """The largest number of PEs that read one cell in one step."""
        return max((stats.readers_of_one_cell for stats in self.history), default=0)

    @property
    def concurrent_writes(self) -> int:
        """The largest number of PEs that wrote one cell in one step."""
        return max((stats.writers_of_one_cell for stats in self.history), default=0)

    @property
    def accesses_per_step(self) -> int:
        """The largest number of memory accesses by one PE in one step."""
        return max((stats.accesses_of_one_pe for stats in self.history), default=0)

    def weakest_model(self) -> Model:
        """The weakest model that is enough for all the steps so far."""
        return next(model for model in (Model.EREW, Model.CREW, Model.CRCW)
                    if model.allows(self.concurrent_reads, self.concurrent_writes))

    def __str__(self) -> str:
        return (f"at most {counted(self.concurrent_reads, 'reader')} and "
                f"{counted(self.concurrent_writes, 'writer')} of one cell: "
                f"{self.weakest_model().name} is enough")
