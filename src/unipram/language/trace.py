"""Suivre un algorithme pas à pas, pendant son exécution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from unipram.display import CellTable, shorten, text_of
from unipram.language.memory import Array, Cell
from unipram.language.runtime import LanguageObserver, PeNumber, StepReport

__all__ = ["StepPrinter"]


class StepPrinter(LanguageObserver):
    """Affiche chaque pas : la ligne exécutée, les accès des PE et les tableaux partagés.

    :param source: le texte de l'algorithme.
    :param say: affiche une ligne.
    :param pause: appelée après chaque pas réussi ; ``False`` : plus de pause.
    """

    def __init__(self, source: str, say: Callable[[str], None] = print,
                 pause: Callable[[], bool] = lambda: False,
                 max_cells: int = 16, max_pe: int = 8) -> None:
        self._lines = source.splitlines()
        self._say = say
        self._pause = pause
        self._pausing = True
        self._tables = CellTable(max_cells)
        self._max_pe = max_pe

    def step_finished(self, report: StepReport) -> None:
        self._show(report, report.processors, "")
        self._pausing = self._pausing and self._pause()

    def step_failed(self, report: StepReport, culprits: Sequence[PeNumber]) -> None:
        self._show(report, culprits, "  <- ERREUR pendant ce pas")

    def _show(self, report: StepReport, processors: Sequence[PeNumber], note: str) -> None:
        who = f"{len(report.processors)} PE" if report.parallel else "séquentiel"
        self._say(f"pas {report.number}, ligne {report.line}, {who} : "
                  f"{self._lines[report.line - 1].strip()}{note}")
        for pe in shorten(processors, self._max_pe):
            self._say("    ..." if pe is None else f"    {self._describe(report, pe)}")
        for array, written in _used_arrays(report).items():
            before = list(array.values)
            for index in written:
                before[index] = report.changes[Cell(array, index)][0]
            for line in self._tables.lines(array.name, before, array.values, written):
                self._say(f"    {line}")

    def _describe(self, report: StepReport, pe: PeNumber) -> str:
        writes = report.writes.get(pe, {})
        parts = [
            _accesses("lit ", report.reads.get(pe, {})),
            _accesses("écrit ", {cell: value for cell, value in writes.items()
                                 if not cell.store.private}),
            _accesses("", {cell: value for cell, value in writes.items()
                           if cell.store.private}),
        ]
        if pe in report.answers:
            parts.append("réponse : " + ("oui" if report.answers[pe] else "non"))
        name = f"PE {pe} : " if report.parallel else ""
        return name + (" ; ".join(filter(None, parts)) or "aucun accès à la mémoire partagée")


def _accesses(verb: str, values: Mapping[Cell, Any]) -> str:
    listed = ", ".join(f"{cell} = {text_of(value)}" for cell, value in values.items())
    return verb + listed if listed else ""


def _used_arrays(report: StepReport) -> dict[Array, list[int]]:
    """Les tableaux partagés lus ou écrits, et leurs cases modifiées."""
    arrays: dict[Array, list[int]] = {}
    for accesses in (*report.reads.values(), *report.writes.values()):
        for cell in accesses:
            if isinstance(cell.store, Array) and not cell.store.private:
                arrays.setdefault(cell.store, [])
    for cell in report.changes:
        if cell.store in arrays:
            arrays[cell.store].append(cell.index)
    return arrays
