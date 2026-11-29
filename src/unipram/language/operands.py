"""Ce que le code compilé sait faire de chaque sorte de nom."""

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
    """Une fonction de calcul."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self._function = known(function)

    @property
    def key(self) -> Hashable:
        return self._function

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        return calculate(code, self._function, *(argument.lower(code) for argument in arguments))


class LengthOperand(Operand):
    """``len`` : son argument est un tableau, pas une valeur."""

    @property
    def key(self) -> Hashable:
        return LengthOperand

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        if len(arguments) != 1:
            raise UnsupportedError(name)
        return arguments[0].length(code)


class BroadcastOperand(Operand):
    """Une variable partagée dont tous les PE connaissent la valeur."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self._kind = kind_of(value)
        if self._kind is None and value is not None:
            raise UnsupportedError(repr(value))

    @property
    def key(self) -> Hashable:
        return BroadcastOperand, self._kind

    def load(self, code: Code, name: str) -> Value:
        if self._kind is None:
            return code.constant(None)
        return Value(self._kind, code.parameter(name, "value", lambda own: own.value))


class AxisOperand(Operand):
    """L'indice d'une boucle parallèle : il se calcule avec la position du PE."""

    def __init__(self, cells: AxisCells) -> None:
        values = self.values = cells.values
        self.period = cells.period
        if not fits(values):
            raise UnsupportedError("un indice trop grand")

    @property
    def key(self) -> Hashable:
        return AxisOperand

    def load(self, code: Code, name: str) -> Value:
        period = code.parameter(name, "period", lambda axis: axis.period)
        size = code.parameter(name, "size", lambda axis: len(axis.values))
        start = code.parameter(name, "start", lambda axis: axis.values.start)
        step = code.parameter(name, "step", lambda axis: axis.values.step)
        return Value(INT, code.let(f"{start} + {step} * (pe // {period} % {size})"))


class StoredOperand(Operand):
    """Des cases, typées ou encore toutes vides."""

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
        return self.memory.cells

    @property
    def key(self) -> Hashable:
        return type(self), self._kind

    @abstractmethod
    def pending(self, kind: Kind) -> TypedCells:
        """Là où le code prépare les valeurs à écrire à la fin du pas."""

    def _read(self, code: Code, name: str, cell: str) -> Value:
        """La valeur d'une case qui existe."""
        if self._kind is None:
            raise UnsupportedError(f"{name} est vide")
        return code.stored(code.parameter(name, "values", lambda own: own.cells.values),
                           code.parameter(name, "states", lambda own: own.cells.states),
                           cell, self._kind)

    def _prepare(self, code: Code, name: str, value: Value) -> tuple[Value, Value]:
        """Ce que le code prépare (les valeurs et les états), et ce qu'il faut y mettre."""
        kind = code.written = value.kind or self._kind or INT
        prepared = Value(
            kind, code.parameter(name, "pending", lambda own: own.pending(kind).values),
            code.parameter(name, "pending_states", lambda own: own.pending(kind).states))
        return prepared, Value(kind, value.text if value.kind else f"{kind.cast}(0)",
                               code.state(value))


class PrivateVariable(StoredOperand):
    """Une variable privée : une case par PE, donc rien à contrôler."""

    def __init__(self, memory: Store) -> None:
        super().__init__(memory)
        self._pending: TypedCells | None = None

    def load(self, code: Code, name: str) -> Value:
        return self._read(code, name, "pe")

    def assign(self, code: Code, name: str, value: Value) -> None:
        prepared, new = self._prepare(code, name, value)
        code.line(f"{prepared.text}[pe] = {new.text}")
        code.line(f"{prepared.state}[pe] = {new.state}")

    def pending(self, kind: Kind) -> TypedCells:
        if self._pending is None:
            size = len(self.cells)
            self._pending = TypedCells(kind, np.empty(size, kind.dtype),
                                       np.empty(size, np.uint8))
        return self._pending

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        new = self.pending(kind)
        whole = (new.values, new.states) if everyone else None
        self.memory.patch(Patch(kind, ((pes, new.values[pes], new.states[pes])
                                       for pes in positions), whole))


class SharedOperand(StoredOperand):
    """De la mémoire partagée : le modèle contrôle chaque accès."""

    @property
    def ledger(self) -> Ledger:
        return self.memory.ledger

    @property
    def key(self) -> Hashable:
        return super().key, self.memory.counted

    def pending(self, kind: Kind) -> TypedCells:
        return self.ledger.pending(kind)

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        if written == len(self.cells):
            new = self.ledger.release(kind)
            self.memory.patch(Patch(kind, (), (new.values, new.states)))
        else:
            new, cells = self.pending(kind), self.ledger.written[:written]
            self.memory.patch(Patch(kind, [(cells, new.values[cells], new.states[cells])]))

    def _checked(self, code: Code, name: str, cell: str) -> Value:
        """La valeur d'une case, dont le modèle contrôle la lecture."""
        if self.memory.counted:
            code.reads.check(code, name, cell)
        return self._read(code, name, cell)

    def _write(self, code: Code, name: str, cell: str, value: Value) -> None:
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
    """Une variable partagée : une seule case."""

    def load(self, code: Code, name: str) -> Value:
        return self._checked(code, name, "0")

    def assign(self, code: Code, name: str, value: Value) -> None:
        self._write(code, name, "0", value)


class SharedArray(SharedOperand):
    """Un tableau partagé."""

    def __init__(self, memory: Store) -> None:
        if memory.private:
            raise UnsupportedError(memory.name)
        super().__init__(memory)

    def length(self, code: Code, name: str) -> Value:
        return Value(INT, code.parameter(name, "length", lambda own: len(own.cells)))

    def element(self, code: Code, name: str, index: Value) -> Value:
        return self._checked(code, name, self._position(code, name, index))

    def assign_element(self, code: Code, name: str, index: Value, value: Value) -> None:
        self._write(code, name, self._position(code, name, index), value)

    def _position(self, code: Code, name: str, index: Value) -> str:
        position = code.integer(index)
        code.refuse(f"not (0 <= {position} < {self.length(code, name).text})")
        return position
