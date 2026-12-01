"""What compiled code can do with each kind of name."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from unipram.language.arithmetic import calculate, known
from unipram.language.cells import (
    INT,
    AxisCells,
    Cells,
    Kind,
    Patch,
    TypedCells,
    fits,
    kind_of,
)
from unipram.language.code import Access, Argument, Code, Mark, Operand, UnsupportedError, Value
from unipram.language.ledger import Ledger

if TYPE_CHECKING:
    from unipram.language.memory import Store

__all__ = ["AxisOperand", "BroadcastOperand", "FunctionOperand", "LengthOperand", "Operand",
           "PrivateVariable", "SharedArray", "SharedVariable", "StoredOperand",
           "UnsupportedError"]


class FunctionOperand(Operand):
    """A computation."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self._function = known(function)

    @property
    def key(self) -> Hashable:
        """The code depends on the function."""
        return self._function

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        """Compute the arguments, then the result."""
        return calculate(code, self._function, *(argument.lower(code) for argument in arguments))


class LengthOperand(Operand):
    """``len``: its argument is an array, not a value."""

    @property
    def key(self) -> Hashable:
        """The code is always the same."""
        return LengthOperand

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        """The size of the array, which must be the only argument."""
        if len(arguments) != 1:
            raise UnsupportedError(name)
        return arguments[0].length(code)


class BroadcastOperand(Operand):
    """A shared variable whose value is known to all the PEs."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self._kind = kind_of(value)
        if self._kind is None and value is not None:
            raise UnsupportedError(repr(value))

    @property
    def key(self) -> Hashable:
        """The code depends on the type of the value, not on the value."""
        return BroadcastOperand, self._kind

    def load(self, code: Code, name: str) -> Value:
        """``None``, or a parameter of the code."""
        if self._kind is None:
            return code.constant(None)
        return Value(self._kind, code.parameter(name, "value", lambda own: own.value))


class AxisOperand(Operand):
    """The index of a parallel loop: computed from the position of the PE."""

    def __init__(self, cells: AxisCells) -> None:
        values = self.values = cells.values
        self.period = cells.period
        if not fits(values):
            raise UnsupportedError("an index that is too large")

    @property
    def key(self) -> Hashable:
        """The code is always the same: the bounds are parameters."""
        return AxisOperand

    def load(self, code: Code, name: str) -> Value:
        """Compute the index from the position ``pe``."""
        period = code.parameter(name, "period", lambda axis: axis.period)
        size = code.parameter(name, "size", lambda axis: len(axis.values))
        start = code.parameter(name, "start", lambda axis: axis.values.start)
        step = code.parameter(name, "step", lambda axis: axis.values.step)
        return Value(INT, code.let(f"{start} + {step} * (pe // {period} % {size})"))


class StoredOperand(Operand):
    """Cells, typed or still all empty."""

    def __init__(self, memory: Store) -> None:
        self.memory = memory
        typed = memory.cells.typed()
        if typed is not None:
            memory.cells = typed
        elif not memory.cells.is_blank:
            raise UnsupportedError(memory.name)
        self._kind = typed.kind if typed else None

    @property
    def cells(self) -> Cells:
        """The current cells."""
        return self.memory.cells

    @property
    def key(self) -> Hashable:
        """The code depends on the type of the values."""
        return type(self), self._kind

    @abstractmethod
    def pending(self, kind: Kind) -> TypedCells:
        """Where the code prepares the values to write at the end of the step."""

    def _read(self, code: Code, name: str, cell: str) -> Value:
        """The value of a cell that exists."""
        if self._kind is None:
            raise UnsupportedError(f"{name} is empty")
        return code.stored(code.parameter(name, "values", lambda own: own.cells.values),
                           code.parameter(name, "states", lambda own: own.cells.states),
                           cell, self._kind)

    def _prepare(self, code: Code, name: str, value: Value) -> tuple[Value, Value]:
        """What the code prepares (the values and the states), and what to put there."""
        kind = code.written = value.kind or self._kind or INT
        prepared = Value(
            kind, code.parameter(name, "pending", lambda own: own.pending(kind).values),
            code.parameter(name, "pending_states", lambda own: own.pending(kind).states))
        return prepared, Value(kind, value.text if value.kind else f"{kind.cast}(0)",
                               code.state(value))


class PrivateVariable(StoredOperand):
    """A private variable: one cell per PE, so there is nothing to check."""

    def __init__(self, memory: Store) -> None:
        super().__init__(memory)
        self._pending: TypedCells | None = None

    def load(self, code: Code, name: str) -> Value:
        """Read the cell of the PE."""
        return self._read(code, name, "pe")

    def assign(self, code: Code, name: str, value: Value) -> None:
        """Prepare the new value of the PE."""
        prepared, new = self._prepare(code, name, value)
        code.line(f"{prepared.text}[pe] = {new.text}")
        code.line(f"{prepared.state}[pe] = {new.state}")

    def pending(self, kind: Kind) -> TypedCells:
        """New cells, as many as there are PEs."""
        if self._pending is None:
            size = len(self.cells)
            self._pending = TypedCells(kind, np.empty(size, kind.dtype),
                                       np.empty(size, np.uint8))
        return self._pending

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        """Change the cells of the active PEs."""
        new = self.pending(kind)
        whole = (new.values, new.states) if everyone else None
        self.memory.patch(Patch(kind, ((pes, new.values[pes], new.states[pes])
                                       for pes in positions), whole))


class SharedOperand(StoredOperand):
    """Shared memory: the model checks every access."""

    @property
    def ledger(self) -> Ledger:
        """The accesses to these cells."""
        return self.memory.ledger

    @property
    def key(self) -> Hashable:
        """The code also depends on whether reads are counted."""
        return super().key, self.memory.counted

    def pending(self, kind: Kind) -> TypedCells:
        """The cells prepared by the ledger."""
        return self.ledger.pending(kind)

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        """Change the written cells, or replace them all if they are all written."""
        if written == len(self.cells):
            new = self.ledger.release(kind)
            self.memory.patch(Patch(kind, (), (new.values, new.states)))
        else:
            new, cells = self.pending(kind), self.ledger.written[:written]
            self.memory.patch(Patch(kind, [(cells, new.values[cells], new.states[cells])]))

    def _checked(self, code: Code, name: str, cell: str) -> Value:
        """The value of a cell; the model checks this read."""
        if self.memory.counted:
            code.reads.check(code, name, cell)
        return self._read(code, name, cell)

    def _write(self, code: Code, name: str, cell: str, value: Value) -> None:
        """Prepare the new value; the write rule handles a cell already written."""
        prepared, new = self._prepare(code, name, value)
        writers = code.parameter(name, "writers", lambda own: own.ledger.writers)
        written = code.parameter(name, "written", lambda own: own.ledger.written)
        count = f"marks[{Mark.WRITTEN:d}]"
        old = Value(prepared.kind, f"{prepared.text}[{cell}]", f"{prepared.state}[{cell}]")
        with code.block(f"if {writers}[{cell}] < base:"):
            for line in (f"{writers}[{cell}] = tag", f"{old.text} = {new.text}",
                         f"{old.state} = {new.state}", f"{written}[{count}] = {cell}",
                         f"{count} += 1"):
                code.line(line)
        with code.block("else:"):
            code.writes.again(code, old, new, f"{writers}[{cell}]")
        code.watch(name, Access.WRITE, cell)


class SharedVariable(SharedOperand):
    """A shared variable: a single cell."""

    def load(self, code: Code, name: str) -> Value:
        """Read the only cell."""
        return self._checked(code, name, "0")

    def assign(self, code: Code, name: str, value: Value) -> None:
        """Write to the only cell."""
        self._write(code, name, "0", value)


class SharedArray(SharedOperand):
    """A shared array."""

    def __init__(self, memory: Store) -> None:
        if memory.private:
            raise UnsupportedError(memory.name)
        super().__init__(memory)

    def length(self, code: Code, name: str) -> Value:
        """The size of the array, as a parameter of the code."""
        return Value(INT, code.parameter(name, "length", lambda own: len(own.cells)))

    def element(self, code: Code, name: str, index: Value) -> Value:
        """Check the index, then read the cell."""
        return self._checked(code, name, self._position(code, name, index))

    def assign_element(self, code: Code, name: str, index: Value, value: Value) -> None:
        """Check the index, then write to the cell."""
        self._write(code, name, self._position(code, name, index), value)

    def _position(self, code: Code, name: str, index: Value) -> str:
        """The index, which must be an integer within the bounds."""
        position = code.integer(index)
        code.refuse(f"not (0 <= {position} < {self.length(code, name).text})")
        return position
