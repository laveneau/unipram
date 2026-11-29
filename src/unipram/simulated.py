"""Simulateur de PRAM : exécute les pas un PE après l'autre et vérifie chaque accès.

Pendant un pas, les lectures et les écritures sont enregistrées avec leur PE. À la fin
du pas, un arbitre les confronte au modèle déclaré, et une violation lève
``AccessViolation`` : un algorithme écrit pour EREW qui lit une
même case depuis deux PE échoue bruyamment, au lieu d'être faux en silence.

Adapté du simulateur ``pramsim`` du cours HPC Programming (en anglais).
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
    """PRAM simulée, qui vérifie le modèle de concurrence à chaque pas.

    ```python
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> t = machine.array([3, 1, 4, 1])
    >>> def lit_voisin(pe, t):
    ...     t[pe] = t[(pe + 1) % t.size]
    >>> machine.parallel_for(4, lit_voisin, t)   # chaque case est lue une fois
    >>> machine.read(t).tolist()
    [1, 4, 1, 3]
    >>> def lit_zero(pe, t):
    ...     t[pe] = t[0]
    >>> machine.parallel_for(4, lit_zero, t)
    Traceback (most recent call last):
    ...
    unipram.model.AccessViolation: EREW violé au pas 2 : la case t0[0] est lue par 4 PE (0, 1, 2, 3)

    ```

    :param model: le modèle de concurrence à respecter.
    :param writes: le choix de la valeur en cas d'écritures concurrentes.
    :param observers: prévenus à chaque pas (voir ``unipram.observers``).

    Les mesures sont dans ``statistics``.
    """

    def __init__(self, model: Model = Model.CREW, writes: WritePolicy | None = None,
                 observers: Iterable[StepObserver] = ()) -> None:
        super().__init__()
        self.statistics = StepStatistics()
        self._referee = Referee(model, writes or ArbitraryWrite())
        self._observers = (self.statistics, *observers)

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        array.storage = data.copy()
        for observer in self._observers:
            observer.array_created(array)

    def _read(self, array: PramArray) -> np.ndarray:
        return np.array(array.storage)

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        log = StepLog(self.steps, getattr(step, "__name__", "instruction"), nb_pe)
        for observer in self._observers:
            observer.step_started(log)
        self._run_processors(step, arguments, log)
        try:
            values = self._referee.settle(log)
        except AccessViolation as violation:
            self._report_failure(log, violation.culprits)
            raise
        except Exception:  # dans la stratégie d'écriture : aucun PE n'est responsable
            self._report_failure(log, ())
            raise
        for cell, value in values.items():
            cell.array.storage[cell.index] = value
        for observer in self._observers:
            observer.step_finished(log)

    def _run_processors(self, step: Step, arguments: tuple[Any, ...], log: StepLog) -> None:
        """Exécute les PE l'un après l'autre ; leurs écritures attendent la fin du pas."""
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
        failure = Failure(log.number, log.instruction, culprits)
        for observer in self._observers:
            observer.step_failed(log, failure)
