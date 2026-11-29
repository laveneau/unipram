"""Observer une exécution sur le simulateur, sans modifier le simulateur.

Le simulateur prévient ses observateurs à chaque événement (patron « observateur »).
Chacun a une seule tâche : mesurer (:class:`StepStatistics`), garder l'état de la
mémoire (:class:`TraceRecorder`) ou l'endroit d'une erreur (:class:`FailureRecorder`).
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
    """L'endroit d'une erreur, et les PE responsables."""

    step: int
    instruction: str
    culprits: tuple[int, ...]


class StepObserver:
    """Reçoit les événements d'une exécution ; par défaut, ne fait rien.

    Une sous-classe ne redéfinit que les méthodes dont elle a besoin.
    """

    def array_created(self, array: PramArray) -> None:
        """Un tableau vient d'être créé."""

    def step_started(self, log: StepLog) -> None:
        """Un pas commence (``log`` n'a encore aucun accès)."""

    def step_finished(self, log: StepLog) -> None:
        """Le pas a réussi, ses écritures sont faites."""

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        """Le pas a échoué, rien n'a été écrit."""


# ---- mesures ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepStats:
    """Ce qu'a fait un pas, vu par la mémoire partagée."""

    readers_of_one_cell: int
    writers_of_one_cell: int
    accesses_of_one_pe: int


class StepStatistics(StepObserver):
    """Mesure la concurrence et les accès de chaque pas."""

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
        """Plus grand nombre de PE ayant lu une même case dans un même pas."""
        return max((stats.readers_of_one_cell for stats in self.history), default=0)

    @property
    def concurrent_writes(self) -> int:
        """Plus grand nombre de PE ayant écrit une même case dans un même pas."""
        return max((stats.writers_of_one_cell for stats in self.history), default=0)

    @property
    def accesses_per_step(self) -> int:
        """Plus grand nombre d'accès à la mémoire d'un même PE dans un pas."""
        return max((stats.accesses_of_one_pe for stats in self.history), default=0)

    def weakest_model(self) -> Model:
        """Le modèle le plus faible qui suffit pour tous les pas exécutés."""
        return next(model for model in (Model.EREW, Model.CREW, Model.CRCW)
                    if model.allows(self.concurrent_reads, self.concurrent_writes))


# ---- trace -------------------------------------------------------------------------------

@dataclass
class StepRecord:
    """Un pas, avec les tableaux avant et après (par leur nom dans la trace)."""

    log: StepLog
    labels: Mapping[PramArray, str]
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray] | None = None  # None : le pas a échoué
    culprits: tuple[int, ...] = ()


class TraceRecorder(StepObserver):
    """Garde une copie des tableaux avant et après chaque pas, même s'il échoue."""

    def __init__(self) -> None:
        self.records: list[StepRecord] = []
        self._labels: dict[PramArray, str] = {}

    def array_created(self, array: PramArray) -> None:
        """Deux tableaux créés avec le même nom restent distincts dans la trace."""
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


# ---- erreurs -------------------------------------------------------------------------------

class FailureRecorder(StepObserver):
    """Garde l'endroit de l'erreur, s'il y en a une."""

    def __init__(self) -> None:
        self.failure: Failure | None = None

    def step_failed(self, log: StepLog, failure: Failure) -> None:
        self.failure = failure
