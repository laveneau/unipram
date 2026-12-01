"""Follow a PRAM algorithm step by step: who reads and writes what, and the arrays.

``TraceView`` shows the steps recorded by a ``unipram.observers.TraceRecorder``, with an
optional pause after each one. Large arrays and long lists of PEs are shortened
with "...".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from unipram.accesses import Access
from unipram.display import CellTable, counted, shorten, text_of
from unipram.observers import StepRecord

__all__ = ["NoTrace", "TraceView", "Viewer", "wait_for_enter"]


def wait_for_enter() -> bool:
    """Wait for the Enter key; return ``False`` to stop pausing."""
    try:
        return input("\t[Enter: next step, q: no more pauses] ").strip().lower() != "q"
    except EOFError:
        return False


class Viewer(ABC):
    """Shows the steps of a run."""

    @abstractmethod
    def show(self, records: Sequence[StepRecord]) -> None:
        """Show these steps, in order."""


class NoTrace(Viewer):
    """Shows nothing (the null object pattern)."""

    def show(self, records: Sequence[StepRecord]) -> None:
        """Show nothing."""
        pass


class TraceView(Viewer):
    """Show steps as text.

    :param say: shows one line, for example ``print``.
    :param pause: called between two steps, for example ``wait_for_enter``; ``False``:
        no more pauses.
    :param max_cells: the largest number of cells shown for an array.
    :param max_pe: the largest number of PEs shown for a step, and of reads or writes
        shown for a PE.
    """

    def __init__(self, say: Callable[[str], None],
                 pause: Callable[[], bool] = lambda: False,
                 max_cells: int = 16, max_pe: int = 8) -> None:
        self.say = say
        self.pause = pause
        self.tables = CellTable(max_cells)
        self.max_pe = max_pe

    def show(self, records: Sequence[StepRecord]) -> None:
        """Show the steps, with a pause between them until ``pause`` returns ``False``."""
        pausing = True
        for number, record in enumerate(records, start=1):
            self._show_step(record)
            if pausing and number < len(records):
                pausing = self.pause()

    def _show_step(self, record: StepRecord) -> None:
        """Show the accesses of some PEs, then the arrays used by the step."""
        log = record.log
        self.say(f"\tstep {log.number}: {log.instruction}, {counted(log.processors, 'PE')}"
                 + ("" if record.after is not None else "  <- ERROR during this step"))
        for pe in self._chosen_pe(record):
            self.say("\t    ..." if pe is None else f"\t    {self._describe(record, pe)}")
        used = {record.labels[access.cell.array] for access in log.reads + log.writes}
        for label in (label for label in record.before if label in used):
            for line in self._table(label, record):
                self.say(f"\t    {line}")

    def _chosen_pe(self, record: StepRecord) -> list[int | None]:
        """The PEs to show; ``None`` means "..."."""
        processors, culprits = record.log.processors, record.culprits
        if culprits:
            return [*culprits[:self.max_pe], *([None] if culprits[self.max_pe:] else [])]
        return shorten(range(processors), self.max_pe)

    def _describe(self, record: StepRecord, pe: int) -> str:
        """Describe what a PE reads and writes."""
        parts = []
        for verb, accesses in (("reads", record.log.reads), ("writes", record.log.writes)):
            mine = [_describe_access(record, access) for access in accesses if access.pe == pe]
            if mine:
                more = ", ..." if len(mine) > self.max_pe else ""
                parts.append(f"{verb} {', '.join(mine[:self.max_pe])}{more}")
        return f"PE {pe}: {'; '.join(parts) or 'no memory access'}"

    def _table(self, label: str, record: StepRecord) -> list[str]:
        """Return the lines of an array: before the step, then after it."""
        written = {access.cell.index for access in record.log.writes
                   if record.labels[access.cell.array] == label}
        after = None if record.after is None else record.after[label]
        return self.tables.lines(label, record.before[label], after, written)


def _describe_access(record: StepRecord, access: Access) -> str:
    """Describe the cell and its value."""
    label = record.labels[access.cell.array]
    return f"{label}[{access.cell.index}] = {text_of(access.value)}"
