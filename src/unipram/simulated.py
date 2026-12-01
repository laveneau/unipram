"""PRAM simulator: runs the steps one PE after the other and checks every access.

During a step, the reads and the writes are recorded with their PE. At the end of the
step, a referee checks them against the declared model, and a violation raises
``AccessViolation``: if an algorithm written for EREW reads the same cell from two
PEs, it fails loudly instead of being silently wrong.

Adapted from ``pramsim``, the simulator of the HPC Programming course.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from unipram.accesses import Referee, SharedView, StepLog
from unipram.machine import PRAM, PramArray, Step
from unipram.model import AccessViolation, Model
from unipram.observers import Failure, StepObserver, StepStatistics
from unipram.writes import ArbitraryWrite, WritePolicy

__all__ = ["SimulatedPRAM"]


class SimulatedPRAM(PRAM):
    """A simulated PRAM, which checks the concurrency model at each step.

    ```python
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> t = machine.array([3, 1, 4, 1])
    >>> def read_neighbor(pe, t):
    ...     t[pe] = t[(pe + 1) % t.size]
    >>> machine.parallel_for(4, read_neighbor, t)   # each cell is read once
    >>> machine.read(t).tolist()
    [1, 4, 1, 3]
    >>> def read_zero(pe, t):
    ...     t[pe] = t[0]
    >>> machine.parallel_for(4, read_zero, t)
    Traceback (most recent call last):
    ...
    unipram.model.AccessViolation: EREW violated at step 2: cell t0[0] is read by 4 PEs (0, 1, 2, 3)

    ```

    :param model: the concurrency model to respect.
    :param writes: decides the value when several PEs write to the same cell.
    :param observers: told about each step, like ``TraceRecorder()``.
    :ivar statistics: the measures of the steps (a ``StepStatistics``).
    """

    def __init__(self, model: Model = Model.CREW, writes: WritePolicy | None = None,
                 observers: Iterable[StepObserver] = ()) -> None:
        super().__init__()
        self.statistics = StepStatistics()
        self._referee = Referee(model, writes or ArbitraryWrite())
        self._observers = (self.statistics, *observers)

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        """Copy the data and tell the observers about the new array."""
        array.storage = data.copy()
        for observer in self._observers:
            observer.array_created(array)

    def _read(self, array: PramArray) -> np.ndarray:
        """Return a copy of the array; this costs no step."""
        return np.array(array.storage)

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        """Run the PEs one by one, then check all their accesses and write."""
        log = StepLog(self.steps, getattr(step, "__name__", "instruction"), nb_pe)
        for observer in self._observers:
            observer.step_started(log)
        self._run_processors(step, arguments, log)
        try:
            values = self._referee.settle(log)
        except AccessViolation as violation:
            self._report_failure(log, violation.culprits)
            raise
        except Exception:  # in the write policy: no PE caused it
            self._report_failure(log, ())
            raise
        for cell, value in values.items():
            cell.array.storage[cell.index] = value
        for observer in self._observers:
            observer.step_finished(log)

    def _run_processors(self, step: Step, arguments: tuple[Any, ...], log: StepLog) -> None:
        """Run the PEs one after the other; their writes wait for the end of the step."""
        with np.errstate(divide="raise", invalid="raise"):
            for pe in range(log.processors):
                views = (SharedView(argument, pe, log) if isinstance(argument, PramArray)
                         else argument for argument in arguments)
                try:
                    step(pe, *views)
                except Exception:
                    self._report_failure(log, (pe,))
                    raise

    def _report_failure(self, log: StepLog, culprits: tuple[int, ...]) -> None:
        """Tell the observers which PEs caused the error."""
        failure = Failure(log.number, log.instruction, culprits)
        for observer in self._observers:
            observer.step_failed(log, failure)
