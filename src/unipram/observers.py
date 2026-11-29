"""Observe a run on the simulator, without changing the simulator.

The simulator tells its observers about each event (the observer pattern). Each
observer has one task: measure (``StepStatistics``), record the state of the memory
(``TraceRecorder``) or record the place of an error (``FailureRecorder``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from unipram.accesses import StepLog
from unipram.machine import PramArray
from unipram.model import Model

__all__ = ["Failure", "FailureRecorder", "StepObserver", "StepRecord", "StepStatistics",
           "StepStats", "TraceRecorder"]


@dataclass(frozen=True)
class Failure:
    """The place of an error, and the PEs that caused it."""

    step: int
    instruction: str
    culprits: tuple[int, ...]


class StepObserver:
    """Receives the events of a run; does nothing by default.

    A subclass only redefines the methods it needs.
    """

    def array_created(self, array: PramArray) -> None:
        """An array has just been created."""

    def step_started(self, log: StepLog) -> None:
        """A step starts (``log`` has no access yet)."""

    def step_finished(self, log: StepLog) -> None:
        """The step succeeded, and its writes are done."""

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        """The step failed, and nothing was written."""


# ---- measures --------------------------------------------------------------------------

@dataclass(frozen=True)
class StepStats:
    """What a step did, as the shared memory sees it."""

    readers_of_one_cell: int
    writers_of_one_cell: int
    accesses_of_one_pe: int


class StepStatistics(StepObserver):
    """Measure the concurrency and the accesses of each step."""

    def __init__(self) -> None:
        self.history: list[StepStats] = []

    def step_finished(self, log: StepLog) -> None:
        self.history.append(StepStats(
            max(map(len, log.readers().values()), default=0),
            max(map(len, log.written_values().values()), default=0),
            max(log.accesses_per_pe().values(), default=0),
        ))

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


# ---- trace -------------------------------------------------------------------------------

@dataclass
class StepRecord:
    """A step, with the arrays before and after it (by their name in the trace)."""

    log: StepLog
    labels: Mapping[PramArray, str]
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray] | None = None  # None: the step failed
    culprits: tuple[int, ...] = ()


class TraceRecorder(StepObserver):
    """Keep a copy of the arrays before and after each step, even if it fails."""

    def __init__(self) -> None:
        self.records: list[StepRecord] = []
        self._labels: dict[PramArray, str] = {}

    def array_created(self, array: PramArray) -> None:
        """Two arrays created with the same name stay distinct in the trace."""
        label, number = array.name, 2
        while label in self._labels.values():
            label, number = f"{array.name}#{number}", number + 1
        self._labels[array] = label

    def step_started(self, log: StepLog) -> None:
        self.records.append(StepRecord(log, dict(self._labels), self._snapshot()))

    def step_finished(self, log: StepLog) -> None:
        self.records[-1].after = self._snapshot()

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        self.records[-1].culprits = failure.culprits

    def _snapshot(self) -> dict[str, np.ndarray]:
        return {label: array.machine.read(array) for array, label in self._labels.items()}


# ---- errors --------------------------------------------------------------------------------

class FailureRecorder(StepObserver):
    """Keep the place of the error, if there is one."""

    def __init__(self) -> None:
        self.failure: Failure | None = None

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        self.failure = failure
