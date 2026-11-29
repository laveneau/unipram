"""Ce qu'un observateur reçoit à chaque pas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from unipram.language.memory import Cell, PeNumber
from unipram.source import SourceLine

__all__ = ["LanguageObserver", "StepReport"]


@dataclass
class StepReport:
    """Ce qu'a fait un pas.

    Les lectures sont celles de la mémoire partagée. Les écritures sont celles de toute la
    mémoire, même privée.
    """

    number: int
    line: SourceLine
    processors: tuple[PeNumber, ...]
    #: vrai dans une boucle parallèle
    parallel: bool
    #: pour chaque PE, la valeur de chaque case lue, ou écrite
    reads: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    writes: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    #: pour un ``if`` ou un ``while`` : la réponse de chaque PE
    answers: dict[PeNumber, bool] = field(default_factory=dict)
    #: chaque case écrite, avec sa valeur d'avant et d'après
    changes: dict[Cell, tuple[Any, Any]] = field(default_factory=dict)


class LanguageObserver:
    """Reçoit chaque pas ; par défaut, ne fait rien."""

    def step_finished(self, report: StepReport) -> None:
        """Le pas a réussi, ses écritures sont faites."""

    def step_failed(self, report: StepReport, culprits: Sequence[Any]) -> None:
        """Le pas a échoué à cause des PE ``culprits`` ; rien n'a été écrit."""
