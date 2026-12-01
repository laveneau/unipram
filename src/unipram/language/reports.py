"""What an observer receives at each step."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from unipram.language.memory import Cell, PeNumber
from unipram.source import SourceLine

__all__ = ["LanguageObserver", "StepReport"]


@dataclass
class StepReport:
    """What a step did.

    In these dictionaries, ``str(cell)`` is the name of a variable or of a cell:
    ``n`` or ``T[0]``. A PE is identified by its number, or by its tuple of numbers in a
    loop with ``product``. In the sequential part, its number is 0.

    :ivar number: the number of the step, from 1.
    :ivar line: the line, with its ``number`` and its ``text``.
    :ivar processors: the numbers of the active PEs.
    :ivar parallel: is the step in a parallel loop?
    :ivar reads: for each PE, the cells that it read in the **shared** memory, and their
        values.
    :ivar writes: for each PE, the cells that it wrote, **even private ones**, and their
        values.
    :ivar answers: for an ``if`` or a ``while``, the answer of each PE.
    :ivar changes: for each written cell, its values before and after the step.
    """

    number: int
    line: SourceLine
    processors: tuple[PeNumber, ...]
    parallel: bool
    reads: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    writes: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    answers: dict[PeNumber, bool] = field(default_factory=dict)
    changes: dict[Cell, tuple[Any, Any]] = field(default_factory=dict)


class LanguageObserver:
    """Receives each step; does nothing by default."""

    def step_finished(self, report: StepReport) -> None:
        """The step succeeded, and its writes are done."""

    def step_failed(self, report: StepReport, culprits: Sequence[Any]) -> None:
        """The step failed because of the PEs ``culprits``; nothing was written."""
