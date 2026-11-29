"""L'exécution synchrone : tous les PE actifs exécutent la même instruction.

Une instruction (une affectation ou un test) est un **pas** de la machine : les PE lisent,
puis calculent, l'arbitre contrôle le modèle, et enfin les écritures prennent effet.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from unipram.accesses import Referee
from unipram.language.errors import PramRuntimeError
from unipram.language.memory import EMPTY, Cell, Names, Symbol, Variable
from unipram.model import AccessViolation
from unipram.source import SourceLine

__all__ = ["Costs", "LanguageObserver", "Machine", "PeNumber", "Processor", "Scope",
           "StepReport", "Team"]

#: Le numéro d'un PE : un entier, ou un couple ``(i, j)``.
PeNumber = int | tuple[int, ...]


#: Au-delà, une procédure s'appelle sans doute sans fin (avant la limite de Python).
MAX_DEPTH = 50


@dataclass(eq=False, slots=True)
class Processor:
    """Un PE, et tout ce qu'il voit."""

    number: PeNumber
    names: Names


@dataclass(frozen=True)
class Team:
    """Les PE actifs. Hors des boucles parallèles, il n'y en a qu'un."""

    processors: Sequence[Processor]
    parallel: bool

    @classmethod
    def sequential(cls, names: Names) -> Team:
        """Le PE de la partie séquentielle : ce qu'il crée est partagé."""
        return cls((Processor(0, names),), parallel=False)

    def spread(self, variables: Sequence[str], numbers: Iterable[tuple[int, ...]]) -> Team:
        """Un PE par numéro : il voit ce qui est partagé, et ce qu'il crée est privé."""
        (master,) = self.processors
        processors = []
        for number in numbers:
            private: dict[str, Symbol] = {
                name: Variable(name, value, private=True)
                for name, value in zip(variables, number, strict=True)}
            processors.append(Processor(number if len(number) > 1 else number[0],
                                        Names(private, master.names)))
        return Team(processors, parallel=True)

    def join(self, finished: Team) -> None:
        """La fin d'une boucle parallèle : les noms privés de ses PE disparaissent."""
        (master,) = self.processors
        for processor in finished.processors:
            master.names.forget(processor.names)

    def only(self, active: Iterable[Processor]) -> Team:
        """Les mêmes PE, dont seuls ``active`` restent actifs."""
        return replace(self, processors=tuple(active))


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
    reads: dict[PeNumber, dict[Cell, Any]] = field(
        default_factory=lambda: defaultdict(dict))
    writes: dict[PeNumber, dict[Cell, Any]] = field(
        default_factory=lambda: defaultdict(dict))
    #: pour un ``if`` ou un ``while`` : la réponse de chaque PE
    answers: dict[PeNumber, bool] = field(default_factory=dict)
    #: chaque case écrite, avec sa valeur d'avant et d'après
    changes: dict[Cell, tuple[Any, Any]] = field(default_factory=dict)

    def readers(self) -> dict[Cell, list[PeNumber]]:
        """Les PE qui lisent chaque case."""
        readers: dict[Cell, list[PeNumber]] = defaultdict(list)
        for pe, cells in self.reads.items():
            for cell in cells:
                readers[cell].append(pe)
        return readers

    def written(self) -> dict[Cell, dict[PeNumber, Any]]:
        """La valeur écrite par chaque PE dans chaque case."""
        written: dict[Cell, dict[PeNumber, Any]] = defaultdict(dict)
        for pe, cells in self.writes.items():
            for cell, value in cells.items():
                written[cell][pe] = value
        return written


class LanguageObserver:
    """Reçoit chaque pas ; par défaut, ne fait rien."""

    def step_finished(self, report: StepReport) -> None:
        """Le pas a réussi, ses écritures sont faites."""

    def step_failed(self, report: StepReport, culprits: Sequence[Any]) -> None:
        """Le pas a échoué à cause des PE ``culprits`` ; rien n'a été écrit."""


class Scope:
    """Ce que peut faire un PE pendant un pas ; ses accès à la mémoire sont notés."""

    def __init__(self, team: Team, processor: Processor, report: StepReport) -> None:
        self._parallel = team.parallel
        self._names = processor.names
        self._number = processor.number
        self._report = report

    def value(self, name: str) -> Any:
        """La valeur d'une variable."""
        return self._find(name).value(self.read)

    def argument(self, name: str) -> Any:
        """La valeur d'une variable, ou le tableau (ou la fonction) de ce nom."""
        return self._find(name).argument(self.read)

    def element(self, name: str, index: Any) -> Cell:
        """La case ``name[index]``."""
        return self._find(name).element(index)

    def target(self, name: str) -> Cell:
        """La case que modifie ``name = valeur`` ; si ce nom n'existe pas, il est créé.

        Il est alors partagé dans la partie séquentielle, et privé dans une boucle
        parallèle.
        """
        found = self._names.find(name)
        if found is None:
            found = Variable(name, EMPTY, private=self._parallel)
            self._names.bind(name, found)
        return found.target()

    def bind(self, name: str, found: Symbol) -> None:
        """Ce nom désigne maintenant ``found``."""
        self._names.bind(name, found)

    def function(self, name: str) -> Callable[..., Any]:
        found = self._names.find(name)
        if not callable(found):
            raise LookupError(f"{name} n'est pas une fonction")
        return found

    def read(self, cell: Cell) -> Any:
        if cell.value is EMPTY:
            raise LookupError(f"{cell} n'a pas encore de valeur")
        if cell.store.counted:
            self._report.reads[self._number][cell] = cell.value
        return cell.value

    def write(self, cell: Cell, value: Any) -> None:
        """Note une écriture : elle prend effet à la fin du pas."""
        self._report.writes[self._number][cell] = value

    def answer(self, value: Any) -> None:
        """Note la réponse à un test."""
        self._report.answers[self._number] = bool(value)

    def _find(self, name: str) -> Symbol:
        found = self._names.find(name)
        if found is None:
            raise LookupError(self._names.missing(name))
        return found


@dataclass
class Costs:
    """Les coûts : pas, travail, et plus grand nombre de PE actifs pendant un pas."""

    steps: int = 0
    work: int = 0
    processors: int = 0

    def add(self, processors: int) -> None:
        self.steps += 1
        self.work += processors
        self.processors = max(self.processors, processors)

    def __str__(self) -> str:
        return f"{self.steps} pas, travail {self.work}, {self.processors} PE au plus"


class Machine:
    """Exécute les pas, les compte et les fait contrôler par l'arbitre.

    :param max_steps: au-delà, l'algorithme est arrêté : une boucle est sans doute infinie.
    """

    def __init__(self, referee: Referee,
                 observers: Iterable[LanguageObserver] = (), max_steps: int = 1_000_000) -> None:
        self.costs = Costs()
        self._referee = referee
        self._observers = tuple(observers)
        self._max_steps = max_steps
        self._depth = 0

    def step(self, line: SourceLine, team: Team, action: Callable[[Scope], None]) -> StepReport:
        """Un pas : chaque PE de ``team`` exécute ``action``.

        :raises AccessViolation: si le pas ne respecte pas le modèle.
        :raises PramRuntimeError: si un PE ne peut pas exécuter l'instruction.
        """
        if self.costs.steps == self._max_steps:
            raise PramRuntimeError(line, f"arrêt après {self._max_steps} pas : cette boucle "
                                         "se termine-t-elle ?")
        report = self._report(line, team)
        self.costs.add(len(team.processors))
        for processor in team.processors:
            self._act(processor, team, report, action)
        self._commit(report)
        return report

    def test(self, line: SourceLine, team: Team,
             condition: Callable[[Scope], Any]) -> tuple[Team, Team]:
        """Un pas qui fait un test : les PE qui répondent oui, et les autres."""
        answers = self.step(line, team, lambda scope: scope.answer(condition(scope))).answers
        return (team.only(pe for pe in team.processors if answers[pe.number]),
                team.only(pe for pe in team.processors if not answers[pe.number]))

    def evaluate(self, line: SourceLine, team: Team,
                 expression: Callable[[Scope], Any]) -> list[tuple[Processor, Any]]:
        """La valeur d'une expression pour chaque PE, sans compter de pas.

        C'est pour les bornes d'une boucle ou la taille d'un tableau. Dans une boucle
        parallèle, elles ne peuvent pas lire la mémoire partagée : ce serait un accès
        gratuit et sans contrôle.
        """
        report = self._report(line, team)
        values = [(processor, self._act(processor, team, report, expression))
                  for processor in team.processors]
        if team.parallel:
            for pe, cells in report.reads.items():
                self._fail(report, (pe,))
                raise PramRuntimeError(line, f"PE {pe} : copiez d'abord {next(iter(cells))} "
                                             "dans une variable privée")
        return values

    def evaluate_once(self, line: SourceLine, team: Team,
                      expression: Callable[[Scope], Any]) -> Any:
        """La valeur d'une expression de la partie séquentielle, sans compter de pas."""
        ((_, value),) = self.evaluate(line, team, expression)
        return value

    @contextmanager
    def call(self, line: SourceLine, name: str) -> Iterator[None]:
        """Encadre l'appel d'une procédure ; refuse trop d'appels imbriqués."""
        if self._depth == MAX_DEPTH:
            raise PramRuntimeError(line, f"{name} s'appelle sans fin ({MAX_DEPTH} appels "
                                         "imbriqués)")
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1

    def _report(self, line: SourceLine, team: Team) -> StepReport:
        return StepReport(self.costs.steps + 1, line,
                          tuple(processor.number for processor in team.processors),
                          team.parallel)

    def _act[T](self, processor: Processor, team: Team, report: StepReport,
                action: Callable[[Scope], T]) -> T:
        try:
            return action(Scope(team, processor, report))
        except Exception as error:  # y compris dans une fonction donnée par l'utilisateur
            self._fail(report, (processor.number,))
            who = f"PE {processor.number} : " if team.parallel else ""
            raise PramRuntimeError(report.line, f"{who}{_explain(error)}") from error

    def _commit(self, report: StepReport) -> None:
        where = f"pas {report.number} ({report.line})"
        try:
            values = self._referee.decide(report.readers(), report.written(), where)
        except AccessViolation as violation:
            self._fail(report, violation.culprits)
            violation.line = report.line
            raise
        for cell, value in values.items():
            report.changes[cell] = (cell.value, value)
            cell.store.write(cell.index, value, report.parallel)
        for observer in self._observers:
            observer.step_finished(report)

    def _fail(self, report: StepReport, culprits: Sequence[Any]) -> None:
        for observer in self._observers:
            observer.step_failed(report, culprits)


def _explain(error: Exception) -> str:
    if isinstance(error, LookupError):
        return str(error.args[0]) if error.args else type(error).__name__
    if isinstance(error, ZeroDivisionError):
        return "division par zéro"
    return f"{type(error).__name__} : {error}"
