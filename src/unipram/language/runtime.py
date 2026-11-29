"""L'exécution synchrone : tous les PE actifs exécutent la même instruction.

Une instruction (une affectation ou un test) est un **pas** de la machine : les PE lisent,
puis calculent, l'arbitre contrôle le modèle, et enfin les écritures prennent effet.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from unipram.language.accelerator import Engine
from unipram.language.cells import fits
from unipram.language.errors import PramRuntimeError
from unipram.language.interpreter import Interpreter
from unipram.language.steps import Action, Place, Scope, Split, Step
from unipram.language.teams import Listed, Team
from unipram.language.turns import ListedTurns, Turns, UniformTurns
from unipram.source import SourceLine

__all__ = ["Costs", "Machine"]

#: Au-delà, une procédure s'appelle sans doute sans fin (avant la limite de Python).
MAX_DEPTH = 50

#: Au-delà, les tours d'une boucle ``for`` sont rangés dans des tableaux.
MANY = 256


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
    """Exécute les pas et les compte.

    :param engine: fait les pas qu'il peut ; ``interpreter`` fait les autres.
    :param max_steps: au-delà, l'algorithme est arrêté : une boucle est sans doute infinie.
    """

    def __init__(self, interpreter: Interpreter, engine: Engine,
                 max_steps: int = 1_000_000) -> None:
        self.costs = Costs()
        self._interpreter = interpreter
        self._engine = engine
        self._max_steps = max_steps
        self._depth = 0

    def step(self, line: SourceLine, team: Team, action: Action) -> Split:
        """Un pas : chaque PE de ``team`` exécute ``action``.

        :raises AccessViolation: si le pas ne respecte pas le modèle.
        :raises PramRuntimeError: si un PE ne peut pas exécuter l'instruction.
        """
        if self.costs.steps == self._max_steps:
            raise PramRuntimeError(line, f"arrêt après {self._max_steps} pas : cette boucle "
                                         "se termine-t-elle ?")
        self.costs.add(len(team.members))
        step = Step(self.costs.steps, line, team, action)
        return self._engine.step(step, self._interpreter) or self._interpreter.step(step)

    def turns(self, line: SourceLine, team: Team, action: Action) -> Turns:
        """Les tours d'une boucle ``for`` ; ``action`` donne le ``range`` de chaque PE."""
        place = self._place(line, team)
        names, members = team.names, team.members
        if names.shares(action.names):  # le même pour tous les PE
            ((_, values),) = self._interpreter.evaluate(
                self._place(line, team.only(Listed([next(iter(members))]))), action.act)
            if len(members) > MANY and fits(values):
                return UniformTurns(names, members, values)
            return ListedTurns(names, [(pe, values) for pe in members])
        return (self._engine.turns(place, action)
                or ListedTurns(names, self._interpreter.evaluate(place, action.act)))

    def evaluate(self, line: SourceLine, team: Team,
                 expression: Callable[[Scope], Any]) -> list[tuple[int, Any]]:
        """La valeur d'une expression pour chaque PE, sans compter de pas."""
        return self._interpreter.evaluate(self._place(line, team), expression)

    def evaluate_once(self, line: SourceLine, team: Team,
                      expression: Callable[[Scope], Any]) -> Any:
        """La valeur d'une expression de la partie séquentielle, sans compter de pas."""
        ((_, value),) = self.evaluate(line, team, expression)
        return value

    def _place(self, line: SourceLine, team: Team) -> Place:
        return Place(self.costs.steps + 1, line, team)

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
