"""Measure an algorithm while it runs."""

from __future__ import annotations

from collections import Counter

from unipram.language.memory import Cell, PeNumber
from unipram.language.reports import LanguageObserver, StepReport
from unipram.measures import Statistics, StepStats

__all__ = ["LanguageStatistics"]


class LanguageStatistics(Statistics, LanguageObserver):
    """Measure the concurrency and the accesses of each step.

    Only the shared memory counts. A PE that uses a cell several times to read it, or
    to write it, counts once.
    """

    def step_finished(self, report: StepReport) -> None:
        """Count the accesses to the shared memory during the step."""
        readers: Counter[Cell] = Counter()
        writers: Counter[Cell] = Counter()
        accesses: Counter[PeNumber] = Counter()
        for pe, reads in report.reads.items():
            readers.update(reads.keys())
            accesses[pe] += len(reads)
        for pe, writes in report.writes.items():
            shared = [cell for cell in writes if not cell.store.private]
            writers.update(shared)
            accesses[pe] += len(shared)
        self.history.append(StepStats.measure(
            readers.values(), writers.values(), accesses.values()))
