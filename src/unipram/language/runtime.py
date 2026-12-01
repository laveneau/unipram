"""Synchronous execution: all the active PEs run the same statement.

A statement (an assignment or a test) is one **step** of the machine: the PEs read, then
compute, the referee checks the model, and finally the writes take effect.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from unipram.display import counted
from unipram.language.accelerator import Engine
from unipram.language.cells import fits
from unipram.language.errors import PramRuntimeError
from unipram.language.interpreter import Interpreter
from unipram.language.steps import Action, Place, Scope, Split, Step
from unipram.language.teams import Listed, Team
from unipram.language.turns import ListedTurns, Turns, UniformTurns
from unipram.source import SourceLine

__all__ = ["MAX_DEPTH", "MAX_INTERPRETED", "MAX_PROCESSORS", "Costs", "Machine"]

#: Beyond this, a procedure probably calls itself forever (before Python's own limit).
MAX_DEPTH = 50

#: The largest number of PEs of a parallel loop.
MAX_PROCESSORS = 1 << 32

#: The interpreter needs about 1 kB for each PE.
MAX_INTERPRETED = 1 << 22

#: Beyond this, the turns of a ``for`` loop are stored in arrays.
MANY = 256


@dataclass
class Costs:
    """The costs of a run; ``str(costs)`` summarises them.

    :ivar steps: the number of steps, which is the parallel time.
    :ivar work: the sum of the numbers of active PEs of all the steps.
    :ivar processors: the largest number of active PEs in one step.
    """

    steps: int = 0
    work: int = 0
    processors: int = 0

    def add(self, processors: int) -> None:
        """Add a step in which this many PEs are active."""
        self.steps += 1
        self.work += processors
        self.processors = max(self.processors, processors)

    def __str__(self) -> str:
        return (f"{counted(self.steps, 'step')}, work {self.work}, "
                f"at most {counted(self.processors, 'PE')}")


class Machine:
    """Runs the steps and counts them.

    :param engine: does the steps it can; ``interpreter`` does the others.
    :param max_steps: beyond this, the algorithm is stopped: a loop is probably infinite.
        This is also the limit of the consecutive turns without any step.
    :raises ValueError: if ``max_steps`` is less than 1.
    """

    def __init__(self, interpreter: Interpreter, engine: Engine,
                 max_steps: int = 1_000_000) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, not {max_steps}")
        self.costs = Costs()
        self._interpreter = interpreter
        self._engine = engine
        self._max_steps = max_steps
        self._depth = 0
        self._idle = 0

    def step(self, line: SourceLine, team: Team, action: Action) -> Split:
        """One step: each PE of ``team`` runs ``action``.

        :raises AccessViolation: if the step does not respect the model.
        :raises PramRuntimeError: if a PE cannot run the statement.
        """
        if self.costs.steps == self._max_steps:
            raise PramRuntimeError(line, f"stopped after {self._max_steps} steps: does this "
                                         "loop end?")
        self._idle = 0
        self.costs.add(len(team.members))
        step = Step(self.costs.steps, line, team, action)
        split = self._engine.step(step, self._interpreter)
        if split is None:
            self._check_size(line, team)
            split = self._interpreter.step(step)
        return split

    def _check_size(self, line: SourceLine, team: Team) -> None:
        """Can the interpreter be used for this team?"""
        if len(team.members) > MAX_INTERPRETED:
            raise PramRuntimeError(line, f"too many PEs (at most {MAX_INTERPRETED} when a "
                                         "line is interpreted, for example with an "
                                         "observer)")

    def turn(self, line: SourceLine) -> None:
        """Count a turn of a ``for`` loop: without any step, nothing else would stop it.

        :raises PramRuntimeError: if there are too many consecutive turns without any step.
        """
        if self._idle == self._max_steps:
            raise PramRuntimeError(line, f"stopped after {self._max_steps} turns without any "
                                         "step: is this loop useful?")
        self._idle += 1

    def turns(self, line: SourceLine, team: Team, action: Action) -> Turns:
        """The turns of a ``for`` loop; ``action`` gives the ``range`` of each PE."""
        place = self._place(line, team)
        names, members = team.names, team.members
        if names.shares(action.names):  # the same for all the PEs
            ((_, values),) = self._interpreter.evaluate(
                self._place(line, team.only(Listed([next(iter(members))]))), action.act)
            if len(members) > MANY and fits(values):
                return UniformTurns(names, members, values)
            self._check_size(line, team)
            return ListedTurns(names, [(pe, values) for pe in members])
        return (self._engine.turns(place, action)
                or ListedTurns(names, self.evaluate(line, team, action.act)))

    def evaluate(self, line: SourceLine, team: Team,
                 expression: Callable[[Scope], Any]) -> list[tuple[int, Any]]:
        """The value of an expression for each PE, without counting a step."""
        self._check_size(line, team)
        return self._interpreter.evaluate(self._place(line, team), expression)

    def evaluate_once(self, line: SourceLine, team: Team,
                      expression: Callable[[Scope], Any]) -> Any:
        """The value of an expression of the sequential part, without counting a step."""
        ((_, value),) = self.evaluate(line, team, expression)
        return value

    def _place(self, line: SourceLine, team: Team) -> Place:
        """The current line, with the number of the next step."""
        return Place(self.costs.steps + 1, line, team)

    @contextmanager
    def call(self, line: SourceLine, name: str) -> Iterator[None]:
        """Surround the call to a procedure; refuse too many nested calls."""
        if self._depth == MAX_DEPTH:
            raise PramRuntimeError(line, f"{name} calls itself forever ({MAX_DEPTH} nested "
                                         "calls)")
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
