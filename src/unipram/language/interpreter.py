"""The interpreter: runs a step in Python, one PE after the other.

It accepts all values, gives the error messages and tells the observers. It is the
reference: the compiled code must give the same results.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NoReturn

from unipram.accesses import Referee
from unipram.language.code import Access
from unipram.language.errors import PramRuntimeError
from unipram.language.memory import Cell
from unipram.language.reports import LanguageObserver, StepReport
from unipram.language.steps import Place, Record, Scope, Split, Step
from unipram.language.teams import Listed
from unipram.model import AccessViolation

__all__ = ["Interpreter"]

_VERBS = {Access.READ: "read", Access.WRITE: "written"}


class Interpreter:
    """Runs a step, has it checked by the referee and tells the observers."""

    def __init__(self, referee: Referee, observers: Iterable[LanguageObserver] = ()) -> None:
        self.referee = referee
        self.observers = tuple(observers)

    def step(self, step: Step) -> Split:
        """Do a step.

        :raises AccessViolation: if the step does not respect the model.
        :raises PramRuntimeError: if a PE cannot run the action.
        """
        record = Record()
        self._run(step, step.action.act, record)
        values = self.decide(step, record)
        report = self._report(step, record)
        for cell, value in values.items():
            report.changes[cell] = (cell.value, value)
            cell.store.write(cell.number, value, step.team.names.parallel)
        for observer in self.observers:
            observer.step_finished(report)
        return Split(Listed([pe for pe, answer in record.answers if answer]),
                     Listed([pe for pe, answer in record.answers if not answer]))

    def trial(self, step: Step, pe: int) -> Record:
        """What a single PE would do, without changing anything.

        :raises PramRuntimeError: if it cannot run the action.
        """
        record = Record()
        alone = Place(step.number, step.line, step.team.only(Listed([pe])))
        self._run(alone, step.action.act, record)
        return record

    def evaluate(self, place: Place,
                 expression: Callable[[Scope], Any]) -> list[tuple[int, Any]]:
        """The value of an expression for each PE, without doing a step.

        This is for the bounds of a loop or the size of an array. In a parallel loop,
        they cannot read the shared memory: this access would be free and unchecked.
        """
        record = Record()
        values = self._run(place, expression, record)
        if place.team.names.parallel and record.reads:
            pe, cell = record.reads[0]
            number = place.team.names.number(pe)
            self._fail(place, record, (number,))
            raise PramRuntimeError(place.line, f"PE {number}: first copy {cell} to a "
                                               "private variable")
        return list(zip(place.team.members, values, strict=True))

    def _run(self, place: Place, action: Callable[[Scope], Any], record: Record) -> list[Any]:
        """Each PE runs the action."""
        scope, results = Scope(place.team.names, record), []
        try:
            for scope.pe in place.team.members:
                results.append(action(scope))
        except Exception as error:  # including in a function given by the user
            number = place.team.names.number(scope.pe)
            self._fail(place, record, (number,))
            who = f"PE {number}: " if place.team.names.parallel else ""
            raise PramRuntimeError(place.line, f"{who}{_explain(error)}") from error
        return results

    def forbid(self, step: Step, cell: Cell, access: Access, pes: Sequence[int],
               count: int) -> NoReturn:
        """Refuse that ``count`` PEs access a cell; ``pes`` contains the first ones.

        :raises AccessViolation: always.
        """
        violation = self.referee.violation(
            cell, _VERBS[access], sorted(map(step.team.names.number, pes)), step.where, count)
        violation.line = step.line
        raise violation

    def decide(self, step: Step, record: Record) -> Mapping[Cell, Any]:
        """The new value of each written cell.

        :raises AccessViolation: if the referee refuses the step.
        :raises PramRuntimeError: if the write policy fails, for example if it merges
            ``None`` and a number.
        """
        number = step.team.names.number
        readers = {cell: [number(pe) for pe in pes]
                   for cell, pes in record.readers().items() if len(pes) > 1}
        written = {cell: {number(pe): value for pe, value in values.items()}
                   for cell, values in record.written().items()}
        try:
            return self.referee.decide(readers, written, step.where)
        except AccessViolation as violation:
            violation.line = step.line
            self._fail(step, record, violation.culprits)
            raise
        except Exception as error:
            self._fail(step, record, ())
            raise PramRuntimeError(
                step.line, f"concurrent writes: {_explain(error)}") from error

    def _fail(self, place: Place, record: Record, culprits: Sequence[Any]) -> None:
        report = self._report(place, record)
        for observer in self.observers:
            observer.step_failed(report, culprits)

    def _report(self, place: Place, record: Record) -> StepReport:
        """The accesses of each PE; without observers, nobody looks at them."""
        names = place.team.names
        report = StepReport(place.number, place.line, (), names.parallel)
        if self.observers:
            report.processors = tuple(map(names.number, place.team.members))
            for pe, cell in record.reads:
                report.reads.setdefault(names.number(pe), {})[cell] = cell.value
            for pe, cell, value in record.writes:
                report.writes.setdefault(names.number(pe), {})[cell] = value
            report.answers = {names.number(pe): answer for pe, answer in record.answers}
        return report


def _explain(error: Exception) -> str:
    if isinstance(error, LookupError):
        return str(error.args[0]) if error.args else type(error).__name__
    if isinstance(error, ZeroDivisionError):
        return "division by zero"
    return f"{type(error).__name__}: {error}"
