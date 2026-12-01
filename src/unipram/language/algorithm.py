"""Read an algorithm written in the PRAM language, and run it on an ideal PRAM."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unipram.accesses import Referee
from unipram.language.accelerator import Accelerator, Engine
from unipram.language.inputs import share
from unipram.language.interpreter import Interpreter
from unipram.language.memory import Passable, Symbol
from unipram.language.nodes import Length, Operation, Procedure
from unipram.language.parser import parse
from unipram.language.reports import LanguageObserver
from unipram.language.runtime import Costs, Machine
from unipram.model import Model
from unipram.writes import ArbitraryWrite, WritePolicy

__all__ = ["Algorithm", "Outcome"]

_BUILTINS: dict[str, Symbol] = {
    "abs": Operation("abs", abs), "len": Length(),
    "max": Operation("max", max), "min": Operation("min", min)}

#: All runs share the compiled code.
_ENGINE = Accelerator()


@dataclass(frozen=True)
class Outcome:
    """The outcome of a run.

    An empty cell of an array is displayed as ``?``.

    :ivar result: the returned value (a list for an array); ``None`` without a
        ``return``.
    :ivar arrays: the final content of each array given to the algorithm, by parameter.
    :ivar costs: the steps, the work and the number of processors.
    """

    result: Any
    arrays: dict[str, list[Any]]
    costs: Costs


class Algorithm:
    """The procedures of a text; the last one is the algorithm to run.

    :param source: the text, in the PRAM language.
    :ivar source: the same text.
    :raises PramSyntaxError: if the text is not an algorithm.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        self.procedures = parse(source, _BUILTINS)

    @classmethod
    def read(cls, path: str | Path) -> Algorithm:
        """The algorithm written in a file."""
        return cls(Path(path).read_text(encoding="utf-8-sig"))

    @property
    def main(self) -> Procedure:
        """The last procedure of the text."""
        return list(self.procedures.values())[-1]

    @property
    def is_empty(self) -> bool:
        """Is the algorithm still to be written (only ``pass`` and texts)?"""
        return self.main.is_empty

    def run(self, *arguments: Any, model: Model = Model.EREW,
            writes: WritePolicy | None = None, observers: Iterable[LanguageObserver] = (),
            max_steps: int = 1_000_000, engine: Engine = _ENGINE) -> Outcome:
        """Run the algorithm. The arguments are copied, so they do not change.

        :param arguments: one per parameter; a list, a tuple, a ``range`` or a NumPy
            array becomes a shared array, and a function becomes an operation.
        :param model: the model to respect; EREW by default.
        :param writes: the value of a cell written by several PEs, if ``model`` allows
            it; ``ArbitraryWrite()`` by default.
        :param observers: receive each step, like ``StepPrinter()`` and
            ``LanguageStatistics()``. The run is then much slower for large sizes.
        :param max_steps: stops an infinite loop: at most ``max_steps`` steps, and as many
            turns of ``for`` loops without any step.
        :param engine: speeds up large runs, without changing the results. The default
            one is made for all algorithms.
        :raises AccessViolation: if a step does not respect ``model``.
        :raises PramRuntimeError: if a statement cannot be run.
        :raises TypeError: if the number of arguments is wrong, or if one is an array of
            arrays.
        :raises ValueError: if an argument is too large, or ``max_steps`` less than 1.
        """
        main = self.main
        if len(arguments) != len(main.parameters):
            raise TypeError(f"{main.name} expects {len(main.parameters)} argument(s) "
                            f"({', '.join(main.parameters)}), got {len(arguments)}")
        values = [share(value, name)
                  for name, value in zip(main.parameters, arguments, strict=True)]
        referee = Referee(model, writes or ArbitraryWrite())
        machine = Machine(Interpreter(referee, observers), engine, max_steps)
        result = main.run(machine, values).result()
        arrays = {name: content for value in values
                  for name, content in value.contents().items()}
        return Outcome(result, arrays, machine.costs)


@share.register
def _(algorithm: Algorithm, name: str) -> Passable:
    """Pass an algorithm as its main procedure."""
    return algorithm.main
