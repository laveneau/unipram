"""Follow an algorithm step by step, while it runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from unipram.display import CellTable, counted, shorten, text_of
from unipram.language.memory import Cell, PeNumber, Store
from unipram.language.reports import LanguageObserver, StepReport

__all__ = ["StepPrinter"]


class StepPrinter(LanguageObserver):
    """Show each step: the line, the accesses of the PEs and the shared arrays.

    :param say: shows one line.
    :param pause: called after each successful step, for example ``wait_for_enter``;
        ``False``: no more pauses.
    :param max_cells: the largest number of cells shown for an array.
    :param max_pe: the largest number of PEs shown for a step.
    """

    def __init__(self, say: Callable[[str], None] = print,
                 pause: Callable[[], bool] = lambda: False,
                 max_cells: int = 16, max_pe: int = 8) -> None:
        self._say = say
        self._pause = pause
        self._pausing = True
        self._tables = CellTable(max_cells)
        self._max_pe = max_pe

    def step_finished(self, report: StepReport) -> None:
        """Show the step, then pause if needed."""
        self._show(report, report.processors, "")
        self._pausing = self._pausing and self._pause()

    def step_failed(self, report: StepReport, culprits: Sequence[PeNumber]) -> None:
        """Show the step, with only the PEs that caused the error."""
        self._show(report, culprits, "  <- ERROR during this step")

    def _show(self, report: StepReport, processors: Sequence[PeNumber], note: str) -> None:
        """Show the line, the accesses of some PEs and the arrays used by the step."""
        who = counted(len(report.processors), "PE") if report.parallel else "sequential"
        self._say(f"step {report.number}, {report.line}, {who}: "
                  f"{report.line.text}{note}")
        for pe in shorten(processors, self._max_pe):
            self._say("    ..." if pe is None else f"    {self._describe(report, pe)}")
        for array, written in _used_arrays(report).items():
            after = array.cells.to_list()
            before = list(after)
            for index in written:
                before[index] = report.changes[Cell(array, index)][0]
            for line in self._tables.lines(array.name, before, after, written):
                self._say(f"    {line}")

    def _describe(self, report: StepReport, pe: PeNumber) -> str:
        """Describe what a PE reads and writes."""
        writes = report.writes.get(pe, {})
        parts = [
            _accesses("reads ", report.reads.get(pe, {})),
            _accesses("writes ", {cell: value for cell, value in writes.items()
                                  if not cell.store.private}),
            _accesses("", {cell: value for cell, value in writes.items()
                           if cell.store.private}),
        ]
        if pe in report.answers:
            parts.append("answer: " + ("yes" if report.answers[pe] else "no"))
        name = f"PE {pe}: " if report.parallel else ""
        return name + ("; ".join(filter(None, parts)) or "no access to the shared memory")


def _accesses(verb: str, values: Mapping[Cell, Any]) -> str:
    """List the cells and their values, after the verb; empty if there are none."""
    listed = ", ".join(f"{cell} = {text_of(value)}" for cell, value in values.items())
    return verb + listed if listed else ""


def _used_arrays(report: StepReport) -> dict[Store, list[int]]:
    """The shared arrays that are read or written, and their changed cells."""
    arrays: dict[Store, list[int]] = {}
    for accesses in (*report.reads.values(), *report.writes.values()):
        for cell in accesses:
            if cell.store.in_tables:
                arrays.setdefault(cell.store, [])
    for cell in report.changes:
        if cell.store in arrays:
            arrays[cell.store].append(cell.number)
    return arrays
