"""Suivi pas à pas d'un algorithme PRAM : qui lit et écrit quoi, et l'état des tableaux.

``TraceView`` affiche les pas enregistrés par un
``unipram.observers.TraceRecorder``, éventuellement avec une pause après chacun.
Les grands tableaux et les longues listes de PE sont abrégés avec « ... ».
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from unipram.accesses import Access
from unipram.display import CellTable, shorten, text_of
from unipram.observers import StepRecord

__all__ = ["NoTrace", "TraceView", "Viewer", "wait_for_enter"]


def wait_for_enter() -> bool:
    """Attend la touche Entrée ; retourne ``False`` pour ne plus faire de pause."""
    try:
        return input("\t[Entrée : pas suivant, q : sans pause] ").strip().lower() != "q"
    except EOFError:
        return False


class Viewer(ABC):
    """Montre les pas d'une exécution."""

    @abstractmethod
    def show(self, records: Sequence[StepRecord]) -> None:
        """Montre ces pas, dans l'ordre."""


class NoTrace(Viewer):
    """N'affiche rien (patron « objet nul »)."""

    def show(self, records: Sequence[StepRecord]) -> None:
        pass


class TraceView(Viewer):
    """Affiche des pas en texte ; ``pause`` dit s'il faut continuer à faire des pauses."""

    def __init__(self, say: Callable[[str], None],
                 pause: Callable[[], bool] = lambda: False,
                 max_cells: int = 16, max_pe: int = 8) -> None:
        self.say = say
        self.pause = pause
        self.tables = CellTable(max_cells)
        self.max_pe = max_pe

    def show(self, records: Sequence[StepRecord]) -> None:
        pausing = True
        for number, record in enumerate(records, start=1):
            self._show_step(record)
            if pausing and number < len(records):
                pausing = self.pause()

    def _show_step(self, record: StepRecord) -> None:
        log = record.log
        self.say(f"\tpas {log.number} : {log.instruction}, {log.processors} PE"
                 + ("" if record.after is not None else "  <- ERREUR pendant ce pas"))
        for pe in self._chosen_pe(record):
            self.say("\t    ..." if pe is None else f"\t    {self._describe(record, pe)}")
        used = {record.labels[access.cell.array] for access in log.reads + log.writes}
        for label in (label for label in record.before if label in used):
            for line in self._table(label, record):
                self.say(f"\t    {line}")

    def _chosen_pe(self, record: StepRecord) -> list[int | None]:
        """Les PE à afficher ; ``None`` veut dire « ... »."""
        processors, culprits = record.log.processors, record.culprits
        if culprits:
            return [*culprits[:self.max_pe], *([None] if culprits[self.max_pe:] else [])]
        return shorten(range(processors), self.max_pe)

    def _describe(self, record: StepRecord, pe: int) -> str:
        parts = []
        for verb, accesses in (("lit", record.log.reads), ("écrit", record.log.writes)):
            mine = [_describe_access(record, access) for access in accesses if access.pe == pe]
            if mine:
                more = ", ..." if len(mine) > self.max_pe else ""
                parts.append(f"{verb} {', '.join(mine[:self.max_pe])}{more}")
        return f"PE {pe} : {' ; '.join(parts) or 'aucun accès à la mémoire'}"

    def _table(self, label: str, record: StepRecord) -> list[str]:
        written = {access.cell.index for access in record.log.writes
                   if record.labels[access.cell.array] == label}
        after = None if record.after is None else record.after[label]
        return self.tables.lines(label, record.before[label], after, written)


def _describe_access(record: StepRecord, access: Access) -> str:
    label = record.labels[access.cell.array]
    return f"{label}[{access.cell.index}] = {text_of(access.value)}"
