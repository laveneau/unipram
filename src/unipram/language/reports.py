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

    The reads are those of the shared memory. The writes are those of the whole memory,
    even private.
    """

    number: int
    line: SourceLine
    processors: tuple[PeNumber, ...]
    #: true in a parallel loop
    parallel: bool
    #: for each PE, the value of each cell that it read, or wrote
    reads: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    writes: dict[PeNumber, dict[Cell, Any]] = field(default_factory=dict)
    #: for an ``if`` or a ``while``: the answer of each PE
    answers: dict[PeNumber, bool] = field(default_factory=dict)
    #: each written cell, with its values before and after the step
    changes: dict[Cell, tuple[Any, Any]] = field(default_factory=dict)


class LanguageObserver:
    """Receives each step; does nothing by default."""

    def step_finished(self, report: StepReport) -> None:
        """The step succeeded, and its writes are done."""

    def step_failed(self, report: StepReport, culprits: Sequence[Any]) -> None:
        """The step failed because of the PEs ``culprits``; nothing was written."""
