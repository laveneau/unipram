"""A step: one action, the same for all the active PEs, and what they see."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from unipram.language.cells import EMPTY
from unipram.language.code import Access, Code
from unipram.language.memory import Cell, Names, Passable, Symbol
from unipram.language.teams import Members, Team
from unipram.language.values import accepted
from unipram.source import SourceLine

if TYPE_CHECKING:
    from unipram.language.nodes import Function

__all__ = ["Action", "Place", "Record", "Scope", "Split", "Step"]


@dataclass
class Record:
    """The accesses of the PEs during a step, in order; a PE is given by its position."""

    reads: list[tuple[int, Cell]] = field(default_factory=list)
    writes: list[tuple[int, Cell, Any]] = field(default_factory=list)
    answers: list[tuple[int, bool]] = field(default_factory=list)

    def cells(self, access: Access) -> list[Cell]:
        """The cells that are read, or written, in order."""
        used = {Access.READ: [cell for _, cell in self.reads],
                Access.WRITE: [cell for _, cell, _ in self.writes]}
        return list(dict.fromkeys(used[access]))

    def readers(self) -> dict[Cell, list[int]]:
        """The PEs that read each cell; each PE appears only once."""
        readers: dict[Cell, list[int]] = defaultdict(list)
        for pe, cell in self.reads:
            pes = readers[cell]
            if not pes or pes[-1] != pe:
                pes.append(pe)
        return readers

    def written(self) -> dict[Cell, dict[int, Any]]:
        """The value written by each PE to each cell."""
        written: dict[Cell, dict[int, Any]] = defaultdict(dict)
        for pe, cell, value in self.writes:
            written[cell][pe] = value
        return written


class Scope:
    """What PE ``pe`` can do during a step; its accesses are recorded."""

    __slots__ = ("_names", "_record", "pe")

    def __init__(self, names: Names, record: Record) -> None:
        self.pe = 0
        self._names = names
        self._record = record

    def value(self, name: str) -> Any:
        """The value of a variable."""
        return self._find(name).value(self.read)

    def argument(self, name: str) -> Passable:
        """The value of a variable, or the array (or function) that has this name."""
        return self._find(name).argument(self.read)

    def size(self, name: str) -> int:
        """The size of the array that has this name."""
        return self._find(name).size()

    def element(self, name: str, index: Any) -> Cell:
        """The cell ``name[index]``."""
        advice = f"the array {name} does not exist. To create it: {name} = array(size)"
        return self._find(name, advice).element(index)

    def target(self, name: str) -> Cell:
        """The cell that ``name = value`` changes; if this name does not exist, create it.

        It is then shared in the sequential part, and private in a parallel loop.
        """
        found = self._names.find(name, self.pe) or self._names.create(name, self.pe)
        return found.target()

    def bind(self, name: str, found: Symbol) -> None:
        """This name now refers to ``found``."""
        self._names.bind(name, self.pe, found)

    def function(self, name: str) -> Function:
        """The function that has this name."""
        return self._names.function(name, self.pe)

    def read(self, cell: Cell) -> Any:
        """Read a cell that has a value; record the read if it is counted."""
        value = cell.value
        if value is EMPTY:
            raise LookupError(f"{cell} has no value yet")
        if cell.store.counted:
            self._record.reads.append((self.pe, cell))
        return value

    def write(self, cell: Cell, value: Any) -> None:
        """Record a write: it takes effect at the end of the step.

        :raises LookupError: if the value is too large.
        """
        self._record.writes.append((self.pe, cell, accepted(value)))

    def answer(self, value: Any) -> None:
        """Record the answer to a test."""
        self._record.answers.append((self.pe, bool(value)))

    def _find(self, name: str, advice: str = "") -> Symbol:
        """What this name refers to; if it does not exist, the error gives ``advice``."""
        found = self._names.find(name, self.pe)
        if found is None:
            raise LookupError(self._names.missing(
                name, advice or f"{name} has no value yet"))
        return found


class Action(ABC):
    """What each PE does: it can be interpreted, and sometimes compiled."""

    def __init__(self, names: frozenset[str], target: str | None = None) -> None:
        #: all the names it uses
        self.names = names
        #: the name it changes
        self.target = target

    @abstractmethod
    def act(self, scope: Scope) -> Any:
        """The work of one PE, for the interpreter."""

    @abstractmethod
    def lower(self, code: Code) -> None:
        """The same work, in compiled code.

        :raises UnsupportedError: if the interpreter is needed.
        """


@dataclass(frozen=True)
class Place:
    """Where the run is.

    :param number: the number of the step, or of the next one if this is not a step.
    """

    number: int
    line: SourceLine
    team: Team

    @property
    def where(self) -> str:
        """The step and its line, for the error messages."""
        return f"step {self.number} ({self.line})"


@dataclass(frozen=True)
class Step(Place):
    """A step to do."""

    action: Action


@dataclass(frozen=True)
class Split:
    """The result of a test: the PEs that answer yes, and the others."""

    yes: Members
    no: Members
