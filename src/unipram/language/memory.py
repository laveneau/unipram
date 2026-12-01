"""What names refer to: variables and arrays, shared or private.

What is created in the sequential part is shared. What is created in a parallel loop is
private: each PE has its own.

In this package, ``pe`` is the **position** of a PE in its parallel loop: 0, 1, 2... It
is 0 in the sequential part. Its number, which the user sees, can be different: a pair
``(i, j)``, for example.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from math import prod
from operator import index as to_integer
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from unipram.language.cells import (
    EMPTY,
    INT,
    IS_VALUE,
    AxisCells,
    BlankCells,
    Cells,
    ListCells,
    Patch,
)
from unipram.language.ledger import Ledger
from unipram.language.operands import (
    AxisOperand,
    BroadcastOperand,
    Operand,
    PrivateVariable,
    SharedArray,
    SharedVariable,
    UnsupportedError,
)
from unipram.language.values import count

if TYPE_CHECKING:
    from unipram.language.nodes import Function

__all__ = ["Array", "Cell", "Names", "Passable", "PeNumber", "PlainValue", "PrivateNames",
           "PrivateSlots", "Receiver", "SharedNames", "SharedSlot", "Slots", "Store", "Symbol",
           "Variable"]

#: The number of a PE: an integer, or a pair ``(i, j)``.
PeNumber = int | tuple[int, ...]


class Receiver(Protocol):
    """Where the result of a procedure goes."""

    def bind(self, found: Symbol) -> None:
        """Now refer to ``found``: this is not a step."""

    def assign(self, value: Any) -> None:
        """Copy a value: this is a step."""


class Passable(ABC):
    """What a procedure can receive or return: a value, an array or a function."""

    @abstractmethod
    def named(self, name: str) -> Symbol:
        """What the parameter ``name`` refers to, if it receives this."""

    @abstractmethod
    def give(self, receiver: Receiver) -> None:
        """Give itself to the receiver of a result."""

    def result(self) -> Any:
        """What Python receives if the algorithm returns this."""
        return self

    def contents(self) -> dict[str, list[Any]]:
        """The values of the array, by its name; empty if this is not an array."""
        return {}


class Symbol(Passable):
    """What a name refers to: a variable, an array or a function.

    A method raises ``LookupError`` when the name cannot be used that way.
    """

    def named(self, name: str) -> Symbol:
        """The parameter refers to the same object: it is not copied."""
        return self

    def give(self, receiver: Receiver) -> None:
        """The receiver refers to the same object."""
        receiver.bind(self)

    @abstractmethod
    def describe(self) -> str:
        """What it is, for the messages: "X is an array"."""

    def value(self, read: Callable[[Cell], Any]) -> Any:
        """Its value in a computation; ``read`` reads a cell."""
        raise LookupError(f"{self.describe()}, not a value")

    def argument(self, read: Callable[[Cell], Any]) -> Passable:
        """What a procedure receives: a copy of the value, or the object itself."""
        return self

    @abstractmethod
    def target(self) -> Cell:
        """The cell that ``name = value`` changes."""

    def element(self, index: Any) -> Cell:
        """The cell ``name[index]``."""
        raise LookupError(f"{self.describe()}, not an array")

    def size(self) -> int:
        """The number of cells of an array."""
        raise LookupError("len expects an array: len(T)")

    def function(self, name: str) -> Function:
        """Itself, to call it; ``name`` is the name used in the text."""
        raise LookupError(f"{name} is not a function")

    def operand(self, written: bool) -> Operand:
        """What it is for compiled code, which can change it if ``written``."""
        raise UnsupportedError(self.describe())


class Store(ABC):
    """Cells numbered from 0."""

    #: does each PE have its own?
    private = False
    #: what a cell is, for the messages
    word = "cell"

    def __init__(self, name: str, cells: Cells) -> None:
        self.name = name
        self.cells = cells

    @property
    def counted(self) -> bool:
        """Is reading a cell an access to the shared memory?"""
        return not self.private

    @property
    def in_tables(self) -> bool:
        """Does the trace show all its cells after each step?"""
        return False

    @cached_property
    def ledger(self) -> Ledger:
        """The accesses of the compiled code to these cells."""
        return Ledger(len(self.cells))

    def write(self, index: int, value: Any, parallel: bool) -> None:
        """Change one cell; ``parallel``: in a parallel loop."""
        self.cells = self.cells.put(index, value)

    def patch(self, patch: Patch) -> None:
        """Change several cells, in a parallel loop."""
        self.cells = self.cells.patch(patch)

    @abstractmethod
    def label(self, index: int) -> str:
        """The name of a cell, in the messages and the trace."""


class Cell(NamedTuple):
    """A memory cell."""

    store: Store
    number: int

    @property
    def value(self) -> Any:
        """The current value of the cell."""
        return self.store.cells.get(self.number)

    @property
    def title(self) -> str:
        """The cell as shown in an error message."""
        return f"{self.store.word} {self}"

    def __str__(self) -> str:
        return self.store.label(self.number)


class Array(Store, Symbol):
    """An array."""

    def __init__(self, name: str, cells: Cells, private: bool = False) -> None:
        super().__init__(name, cells)
        self.private = private

    def __len__(self) -> int:
        return len(self.cells)

    @property
    def in_tables(self) -> bool:
        """Only a shared array is shown."""
        return not self.private

    def describe(self) -> str:
        """"X is an array"."""
        return f"{self.name} is an array"

    def target(self) -> Cell:
        """Refused: an array needs an index."""
        raise LookupError(f"{self.describe()}: an index is missing")

    def element(self, index: Any) -> Cell:
        """Check the index, then return the cell."""
        try:
            position = to_integer(index)
        except TypeError:
            raise LookupError(f"{self.name}[{index}]: an index must be an integer "
                              "(// is the integer division)") from None
        if not 0 <= position < len(self):
            raise LookupError(f"{self.name}[{index}] is out of bounds (size {len(self)})")
        return Cell(self, position)

    def label(self, index: int) -> str:
        """The name and the index: ``X[3]``."""
        return f"{self.name}[{index}]"

    def size(self) -> int:
        """The number of cells."""
        return len(self)

    def result(self) -> list[Any]:
        """Python receives a list."""
        return self.cells.to_list()

    def contents(self) -> dict[str, list[Any]]:
        """The values of this array only."""
        return {self.name: self.cells.to_list()}

    def operand(self, written: bool) -> Operand:
        """A shared array: every access is checked."""
        return SharedArray(self)


class Slots(Store):
    """The cells where simple variables are stored."""

    word = "variable"

    def label(self, index: int) -> str:
        """The name of the variable, for every cell."""
        return self.name


class SharedSlot(Slots):
    """The cell of a shared variable.

    Its value is broadcast to all the PEs while it comes from the sequential part: reading
    it is not an access. It becomes one as soon as a PE changes it in a parallel loop, until
    the next write in the sequential part.
    """

    def __init__(self, name: str, value: Any) -> None:
        super().__init__(name, ListCells([value]))
        self._broadcast = True

    @property
    def counted(self) -> bool:
        """Not while its value is broadcast."""
        return not self._broadcast

    def write(self, index: int, value: Any, parallel: bool) -> None:
        """Change the value; it is broadcast if it comes from the sequential part."""
        super().write(index, value, parallel)
        self._broadcast = not parallel

    def patch(self, patch: Patch) -> None:
        """Change the value in a parallel loop: it is no longer broadcast."""
        super().patch(patch)
        self._broadcast = False


class PrivateSlots(Slots):
    """A private variable: one cell per PE."""

    private = True


class Variable(Symbol):
    """A simple variable, stored in a cell."""

    __slots__ = ("_cell",)

    def __init__(self, store: Slots, pe: int = 0) -> None:
        self._cell = Cell(store, pe)

    def describe(self) -> str:
        """"x is a variable"."""
        return f"{self._cell} is a variable"

    def value(self, read: Callable[[Cell], Any]) -> Any:
        """Read the cell."""
        return read(self._cell)

    def argument(self, read: Callable[[Cell], Any]) -> Passable:
        """A copy of the value."""
        return PlainValue(read(self._cell))

    def target(self) -> Cell:
        """The cell of the variable."""
        return self._cell

    def operand(self, written: bool) -> Operand:
        """A value known to all the PEs, or a cell whose accesses are checked."""
        if written or self._cell.store.counted:
            return SharedVariable(self._cell.store)
        return BroadcastOperand(self._cell.value)


@dataclass(frozen=True)
class PlainValue(Passable):
    """A value, which is always copied."""

    value: Any

    def named(self, name: str) -> Symbol:
        """A new shared variable, which contains the value."""
        return Variable(SharedSlot(name, self.value))

    def give(self, receiver: Receiver) -> None:
        """The receiver copies the value."""
        receiver.assign(self.value)

    def result(self) -> Any:
        """The value itself."""
        return self.value


class Names(ABC):
    """What the PEs see."""

    #: true in a parallel loop
    parallel = False
    #: are the PE numbers in ascending order?
    ascending = True
    #: the number of PEs, active or not
    size = 1

    @abstractmethod
    def find(self, name: str, pe: int) -> Symbol | None:
        """What this name refers to for a PE, or ``None``."""

    def function(self, name: str, pe: int) -> Function:
        """The function that has this name.

        :raises LookupError: if there is none.
        """
        found = self.find(name, pe)
        if found is None:
            raise LookupError(f"{name} is not a function")
        return found.function(name)

    @abstractmethod
    def create(self, name: str, pe: int) -> Symbol:
        """A new variable, still empty."""

    @abstractmethod
    def bind(self, name: str, pe: int, found: Symbol) -> None:
        """This name now refers to ``found``."""

    @abstractmethod
    def assign(self, name: str, pe: int, value: Any) -> None:
        """This name now refers to a variable that has this value."""

    @abstractmethod
    def missing(self, name: str, default: str) -> str:
        """The message for a name that refers to nothing: ``default`` if it never existed."""

    @abstractmethod
    def number(self, pe: int) -> PeNumber:
        """The number of a PE, as the user sees it."""

    def shares(self, names: Iterable[str]) -> bool:
        """Do these names refer to the same thing for all the PEs?"""
        return True

    def assign_all(self, name: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> None:
        """Like ``assign``, with integers, for many PEs.

        :param chunks: positions, and the value for each of them.
        """
        for positions, values in chunks:
            for pe, value in zip(positions.tolist(), values.tolist(), strict=True):
                self.assign(name, pe, value)

    @abstractmethod
    def forget(self, names: Iterable[str]) -> None:
        """Remember that these names were private, for ``missing``."""

    def operands(self, names: Iterable[str], written: str | None) -> dict[str, Operand]:
        """What these names refer to, for compiled code.

        :param written: the one that the statement changes; a variable is created if needed.
        :raises UnsupportedError: if a name does not refer to the same thing for all the
            PEs, or if the compiled code cannot use it.
        """
        raise UnsupportedError("the sequential part")


class SharedNames(Names):
    """What the PE of the sequential part sees: what it creates is shared."""

    def __init__(self, names: Mapping[str, Symbol]) -> None:
        self._names = dict(names)
        self._lost: set[str] = set()

    def find(self, name: str, pe: int) -> Symbol | None:
        """The shared variable, array or function, whatever the PE."""
        return self._names.get(name)

    def create(self, name: str, pe: int) -> Symbol:
        """A new shared variable."""
        self.assign(name, pe, EMPTY)
        return self._names[name]

    def bind(self, name: str, pe: int, found: Symbol) -> None:
        """The name refers to ``found`` for everyone."""
        self._names[name] = found

    def assign(self, name: str, pe: int, value: Any) -> None:
        """A new shared variable, which contains the value."""
        self._names[name] = Variable(SharedSlot(name, value))

    def forget(self, names: Iterable[str]) -> None:
        """Remember the private names of a loop that has ended."""
        self._lost.update(names)

    def missing(self, name: str, default: str) -> str:
        """Explain that a private variable disappears at the end of its loop."""
        if name in self._lost:
            return (f"{name} no longer exists: it was created in a parallel loop, so it was "
                    "private. To share it, create it before the loop")
        return default

    def number(self, pe: int) -> PeNumber:
        """The sequential PE has number 0."""
        return 0


class PrivateNames(Names):
    """What the PEs of a parallel loop see: what they create is private.

    A private variable is a column, with one cell per PE. It hides the shared variable of
    the same name, but only from the PEs that created it.

    :param axes: the values of the loop variables.
    """

    parallel = True

    def __init__(self, axes: Mapping[str, range], outer: Names) -> None:
        sizes = [count(values) for values in axes.values()]
        self.size = prod(sizes)
        self._axes = [AxisCells(values, prod(sizes[k + 1:]), self.size)
                      for k, values in enumerate(axes.values())]
        self._columns = {name: PrivateSlots(name, cells)
                         for name, cells in zip(axes, self._axes, strict=True)}
        self._arrays: dict[str, dict[int, Symbol]] = {}
        self._outer = outer
        self.ascending = all(values.step > 0 for values in axes.values())

    @property
    def own(self) -> set[str]:
        """The private names."""
        return {*self._columns, *self._arrays}

    def find(self, name: str, pe: int) -> Symbol | None:
        """Look in the private arrays, then the private variables, then outside the loop."""
        arrays = self._arrays.get(name)
        if arrays and pe in arrays:
            return arrays[pe]
        column = self._columns.get(name)
        if column is not None and column.cells.get(pe) is not EMPTY:
            return Variable(column, pe)
        return self._outer.find(name, 0)

    def create(self, name: str, pe: int) -> Symbol:
        """A new private variable."""
        return Variable(self._column(name), pe)

    def _column(self, name: str) -> PrivateSlots:
        """The cells of this private variable, created if needed."""
        if name not in self._columns:
            self._columns[name] = PrivateSlots(name, BlankCells(self.size))
        return self._columns[name]

    def bind(self, name: str, pe: int, found: Symbol) -> None:
        """A private array for this PE."""
        self._arrays.setdefault(name, {})[pe] = found

    def assign(self, name: str, pe: int, value: Any) -> None:
        """A private variable for this PE; it replaces its array of the same name."""
        self._arrays.get(name, {}).pop(pe, None)
        self._column(name).write(pe, value, parallel=True)

    def missing(self, name: str, default: str) -> str:
        """The same message as outside the loop."""
        return self._outer.missing(name, default)

    def forget(self, names: Iterable[str]) -> None:
        """Remember the names outside the loop."""
        self._outer.forget(names)

    def number(self, pe: int) -> PeNumber:
        """The index of the loop, or all the indices if there are several."""
        number = tuple(axis.get(pe) for axis in self._axes)
        return number if len(number) > 1 else number[0]

    def shares(self, names: Iterable[str]) -> bool:
        """True if none of these names is private."""
        return self.own.isdisjoint(names)

    def assign_all(self, name: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> None:
        """Change the whole column at once, unless some PEs have an array of this name."""
        if name in self._arrays:
            super().assign_all(name, chunks)
        else:
            self._column(name).patch(Patch(INT, (
                (positions, values, np.full(values.size, IS_VALUE, np.uint8))
                for positions, values in chunks)))

    def operands(self, names: Iterable[str], written: str | None) -> dict[str, Operand]:
        """Look for each name, in the private variables and outside the loop."""
        return {name: self._operand(name, name == written) for name in names}

    def _operand(self, name: str, written: bool) -> Operand:
        """What one name refers to, if it is the same thing for all the PEs."""
        shared = self._outer.find(name, 0)
        column = self._columns.get(name)
        if name in self._arrays or (column and shared and not column.cells.is_full):
            raise UnsupportedError(name)
        if column is None and shared is not None:
            return shared.operand(written)
        if column is None and not written:
            raise UnsupportedError(name)
        for axis in self._axes:
            if not written and column is not None and column.cells is axis:
                return AxisOperand(axis)
        return PrivateVariable(self._column(name))
