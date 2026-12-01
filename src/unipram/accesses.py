"""The accesses to the shared memory during a step: how they are recorded and checked."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import numpy as np

from unipram.machine import PramArray
from unipram.model import AccessViolation, Model
from unipram.writes import WriteConflict, WritePolicy

__all__ = ["Access", "Cell", "Location", "Referee", "SharedView", "StepLog"]


class Location(Hashable, Protocol):
    """What the referee checks: a cell or a variable."""

    @property
    def title(self) -> str:
        """Its name in the messages: "cell X[0]"."""


@dataclass(frozen=True, slots=True)
class Cell:
    """A cell of the shared memory; ``str(cell)`` is ``T[0]``, for example.

    :ivar array: its array.
    :ivar index: its position in the array, from 0.
    """

    array: PramArray
    index: int

    def __str__(self) -> str:
        return f"{self.array.name}[{self.index}]"

    @property
    def title(self) -> str:
        """The cell as shown in an error message."""
        return f"cell {self}"


class Access(NamedTuple):
    """One PE reads or writes one cell.

    :ivar pe: the number of the PE.
    :ivar cell: the cell.
    :ivar value: the value read or written.
    """

    pe: int
    cell: Cell
    value: Any


@dataclass
class StepLog:
    """A step, and the accesses of its PEs, in the order in which the simulator runs them.

    :ivar number: the number of the step, from 1.
    :ivar instruction: the name of the instruction.
    :ivar processors: the number of PEs.
    :ivar reads: one ``Access`` per read.
    :ivar writes: one ``Access`` per write.
    """

    number: int
    instruction: str
    processors: int
    reads: list[Access] = field(default_factory=list)
    writes: list[Access] = field(default_factory=list)

    def readers(self) -> dict[Cell, set[int]]:
        """The PEs that read each cell."""
        readers: dict[Cell, set[int]] = defaultdict(set)
        for access in self.reads:
            readers[access.cell].add(access.pe)
        return readers

    def written_values(self) -> dict[Cell, dict[int, Any]]:
        """For each written cell, the last value written by each PE."""
        values: dict[Cell, dict[int, Any]] = defaultdict(dict)
        for access in self.writes:
            values[access.cell][access.pe] = access.value
        return values

    def accesses_per_pe(self) -> Counter[int]:
        """The number of accesses of each PE."""
        return Counter(access.pe for access in [*self.reads, *self.writes])


class SharedView:
    """A shared array, as one PE sees it during a step: every access is recorded."""

    __slots__ = ("_array", "_log", "_pe")

    def __init__(self, array: PramArray, pe: int, log: StepLog) -> None:
        self._array = array
        self._pe = pe
        self._log = log

    @property
    def size(self) -> int:
        """The number of cells of the array."""
        return self._array.size

    def __len__(self) -> int:
        return self._array.size

    def __getitem__(self, index: Any) -> Any:
        cell = self._cell(index)
        value = self._array.storage[cell.index]
        self._log.reads.append(Access(self._pe, cell, value))
        return value

    def __setitem__(self, index: Any, value: Any) -> None:
        cell = self._cell(index)
        if self._array.dtype.kind in "iub" and _has_decimals(value):
            raise TypeError(f"{cell} = {value}: {self._array.name} contains integers "
                            "(use // for an integer division)")
        self._array.dtype.type(value)  # fails here, for this PE, if the value does not fit
        self._log.writes.append(Access(self._pe, cell, value))

    def _cell(self, index: Any) -> Cell:
        """Return the cell at ``index``, after checking that it exists."""
        name = self._array.name
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"{name}[{index!r}]: an index must be an integer "
                            "(one cell at a time, no slices)")
        if not 0 <= index < self._array.size:
            raise IndexError(f"step {self._log.number}, PE {self._pe}: {name}[{index}] "
                             f"is out of bounds (size {self._array.size})")
        return Cell(self._array, int(index))


def _has_decimals(value: Any) -> bool:
    """Return whether ``value`` is a float with a fractional part."""
    return isinstance(value, (float, np.floating)) and not float(value).is_integer()


class Referee:
    """The referee, at the end of a step: checks the model, then decides what is written."""

    def __init__(self, model: Model, writes: WritePolicy) -> None:
        self.model = model
        self.writes = writes

    def settle(self, log: StepLog) -> dict[Cell, Any]:
        """The cells to change and their new values, converted to the type of the array.

        :raises AccessViolation: if the step does not respect the model.
        """
        values = self.decide(log.readers(), log.written_values(), f"step {log.number}")
        # a merge can overflow the type
        return {cell: cell.array.dtype.type(value) for cell, value in values.items()}

    def decide[C: Location](self, readers: Mapping[C, Iterable[Any]],
                            written: Mapping[C, Mapping[Any, Any]], where: str) -> dict[C, Any]:
        """The value of each written cell, whatever the kind of cell.

        :param readers: the PEs that read each cell.
        :param written: the value written by each PE to each cell.
        :param where: the place, for the error messages ("step 3").
        :raises AccessViolation: if these accesses do not respect the model.
        """
        if not self.model.concurrent_writes:
            self._check_exclusive(written, "written", where)
        if not self.model.concurrent_reads:
            self._check_exclusive(readers, "read", where)
        return {cell: self._resolve(cell, values, where) for cell, values in written.items()}

    def _check_exclusive[C: Location](self, users: Mapping[C, Iterable[Any]], verb: str,
                         where: str) -> None:
        """Refuse a cell that several PEs use in the same step."""
        for cell, pes in users.items():
            culprits = sorted(pes)
            if len(culprits) > 1:
                raise self.violation(cell, verb, culprits, where, len(culprits))

    def violation(self, cell: Location, verb: str, culprits: Sequence[Any], where: str,
                  count: int) -> AccessViolation:
        """The error for a cell used by ``count`` PEs.

        :param culprits: these PEs, or only the first ones if there are too many.
        """
        listed = ", ".join(map(str, culprits[:8])) + (", ..." if count > 8 else "")
        return AccessViolation(f"{self.model.name} violated at {where}: {cell.title} "
                               f"is {verb} by {count} PEs ({listed})", culprits)

    def _resolve(self, cell: Location, values: Mapping[Any, Any], where: str) -> Any:
        """Choose the value that the write policy gives to ``cell``."""
        try:
            return self.writes.resolve([values[pe] for pe in sorted(values)])
        except WriteConflict as conflict:
            raise AccessViolation(f"{where}, {cell.title}: {conflict}",
                                  values) from conflict
