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
from unipram.measures import Statistics, StepStats

__all__ = ["Failure", "FailureRecorder", "StepObserver", "StepRecord", "StepStatistics",
           "TraceRecorder"]


@dataclass(frozen=True)
class Failure:
    """The place of an error, and the PEs that caused it.

    :ivar step: the number of the step, from 1.
    :ivar instruction: the name of the instruction.
    :ivar culprits: the PEs that caused the error; empty if the write policy
        itself failed.
    """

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

class StepStatistics(Statistics, StepObserver):
    """Measure the concurrency and the accesses of each step."""

    def step_finished(self, log: StepLog) -> None:
        """Add the statistics of the step."""
        self.history.append(StepStats.measure(
            [*map(len, log.readers().values())],
            [*map(len, log.written_values().values())],
            log.accesses_per_pe().values()))


# ---- trace -------------------------------------------------------------------------------

@dataclass
class StepRecord:
    """A step, with the arrays before and after it.

    :ivar log: the accesses of the step.
    :ivar labels: the name of each array in the trace.
    :ivar before: the content of each array before the step, by name.
    :ivar after: the same after the step; ``None`` if the step failed.
    :ivar culprits: the PEs that caused the error, if there is one.
    """

    log: StepLog
    labels: Mapping[PramArray, str]
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray] | None = None
    culprits: tuple[int, ...] = ()


class TraceRecorder(StepObserver):
    """Keep a copy of the arrays before and after each step, even if it fails.

    :ivar records: one ``StepRecord`` per step, for ``TraceView.show``.
    """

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
        """Record the arrays as they are before the step."""
        self.records.append(StepRecord(log, dict(self._labels), self._snapshot()))

    def step_finished(self, log: StepLog) -> None:
        """Record the arrays as they are after the step."""
        self.records[-1].after = self._snapshot()

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        """Record the PEs that caused the error."""
        self.records[-1].culprits = failure.culprits

    def _snapshot(self) -> dict[str, np.ndarray]:
        """Copy all the labelled arrays."""
        return {label: array.machine.read(array) for array, label in self._labels.items()}


# ---- errors --------------------------------------------------------------------------------

class FailureRecorder(StepObserver):
    """Keep the place of the error, if there is one.

    :ivar failure: the error; ``None`` as long as there is none.
    """

    def __init__(self) -> None:
        self.failure: Failure | None = None

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        """Keep the failure."""
        self.failure = failure
