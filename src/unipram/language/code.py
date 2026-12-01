"""Translate a statement into a compiled loop that gives the same results.

The loop goes over the PEs. As soon as the result might differ from Python's (an error,
an integer that is too large...), it **refuses**: it stops without changing anything, and
the interpreter does the step again.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Protocol

import numpy as np

from unipram.language.cells import BOOL, INT, IS_EMPTY, IS_NONE, IS_VALUE, REAL, Kind, kind_of

__all__ = ["BLOCK", "GLOBALS", "Access", "Argument", "Code", "Mark", "Operand", "Parameter",
           "ReadRule", "UnsupportedError", "Value", "WriteRule"]

#: The bounds of a ``range`` stay below this: its computations fit in 64 bits.
FAR = 1 << 61

#: The largest number of PEs that one call to the compiled code handles.
BLOCK = 1 << 16

#: What the compiled code knows.
GLOBALS = {"np": np, "inf": np.inf,
           "MIN": np.int64(-(1 << 63)), "MAX": np.int64((1 << 63) - 1)}


class UnsupportedError(Exception):
    """Compiled code cannot do this statement: the interpreter will do it."""


class Access(IntEnum):
    """The kinds of access to the shared memory."""

    READ = 0
    WRITE = 1

    def site(self, memory: object) -> int:
        """The number of this kind of access to this memory, even if it has two names."""
        return 2 * id(memory) + self


class Mark(IntEnum):
    """What the compiled loop records, besides the signatures."""

    #: the first PE that read, or wrote to, a cell refused by the model
    READ = 0
    WRITE = 1
    #: the number of written cells
    WRITTEN = 2
    #: the number of PEs that used the watched cell
    SEEN = 3
    #: the first PE that wrote another value to the refused cell
    OTHER = 4


@dataclass(frozen=True)
class Value:
    """A value in the code: its type and its text.

    :param kind: ``None`` for the value ``None``.
    :param state: the variable that contains its state, if it can be ``None``.
    """

    kind: Kind | None
    text: str
    state: str | None = None


class Argument(Protocol):
    """The argument of a function."""

    def lower(self, code: Code) -> Value:
        """Its value."""

    def length(self, code: Code) -> Value:
        """The size of the array it refers to."""


class Operand(ABC):
    """What a name refers to in the statement; by default, it cannot be used at all."""

    @property
    @abstractmethod
    def key(self) -> Hashable:
        """What the code depends on; its other data are parameters."""

    def load(self, code: Code, name: str) -> Value:
        """The value of the variable ``name``."""
        raise UnsupportedError(name)

    def element(self, code: Code, name: str, index: Value) -> Value:
        """The value of the cell ``name[index]``."""
        raise UnsupportedError(name)

    def length(self, code: Code, name: str) -> Value:
        """The size of the array ``name``."""
        raise UnsupportedError(name)

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        """The result of the function ``name``."""
        raise UnsupportedError(name)

    def assign(self, code: Code, name: str, value: Value) -> None:
        """Change the variable ``name`` at the end of the step."""
        raise UnsupportedError(name)

    def assign_element(self, code: Code, name: str, index: Value, value: Value) -> None:
        """Change the cell ``name[index]`` at the end of the step."""
        raise UnsupportedError(name)

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        """Write the values that the code has prepared.

        :param kind: the type of these values.
        :param written: the number of shared cells to change.
        :param positions: the positions of the active PEs.
        :param everyone: are all the PEs of the parallel loop active?
        """
        raise UnsupportedError("nothing to write")


@dataclass(frozen=True)
class Parameter:
    """A parameter of the loop: some data of the operand ``operand``."""

    operand: str
    get: Callable[[Any], Any]


class ReadRule(ABC):
    """What the model allows when the shared memory is read."""

    @abstractmethod
    def check(self, code: Code, name: str, cell: str) -> None:
        """Check the read of a cell."""


class WriteRule(ABC):
    """What happens to a cell that has already been written during the step."""

    @abstractmethod
    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Another PE writes ``new``; the value ``old`` comes from ``writer``."""


class Code:
    """The code of the loop, which the nodes of a statement write.

    :param operands: what each name refers to.
    """

    def __init__(self, operands: Mapping[str, Operand], reads: ReadRule,
                 writes: WriteRule) -> None:
        self.reads = reads
        self.writes = writes
        #: the type of the values written at the end of the step
        self.written = INT
        self.parameters: dict[str, Parameter] = {}
        self._operands = operands
        self._numbers = {name: number for number, name in enumerate(operands)}
        self._lines: list[str] = []
        self._indent = 2
        self._count = 0

    @property
    def source(self) -> str:
        """The text of the loop."""
        head = ["def kernel(start, offsets, base, marks, watched, watched_cell, seen, "
                f"yes, no, bounds, {', '.join(self.parameters)}):",
                "    chosen = 0",
                "    for k in range(offsets.size):",
                "        pe = start + np.int64(offsets[k])",
                "        tag = base + pe"]
        return "\n".join([*head, *self._lines, "    return chosen", ""])

    # ---- lines ----

    def line(self, text: str) -> None:
        """Add a line, with the current indentation."""
        self._lines.append("    " * self._indent + text)

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        """The lines added next are in this block: an ``if``, for example."""
        self.line(header)
        self._indent += 1
        yield
        self._indent -= 1

    def fresh(self) -> str:
        """The name of a new variable."""
        self._count += 1
        return f"t{self._count}"

    def let(self, text: str) -> str:
        """A new variable that contains this result."""
        name = self.fresh()
        self.line(f"{name} = {text}")
        return name

    def refuse(self, condition: str) -> None:
        """If this condition is true, the interpreter must do the step again."""
        self.line(f"if {condition}: return -1")

    def answer(self, test: str) -> None:
        """Each PE answers a test."""
        self.line("yes[chosen] = offsets[k]")
        self.line("no[k - chosen] = offsets[k]")
        self.line(f"chosen += {test}")

    def turns(self, *bounds: str) -> None:
        """Each PE records the start, the stop and the step of its ``range``."""
        for number, bound in enumerate(bounds):
            self.refuse(f"not ({-FAR} <= {bound} <= {FAR})")
            self.line(f"bounds[{number}, k] = {bound}")
        self.refuse(f"bounds[{len(bounds) - 1}, k] == 0")

    # ---- names ----

    def operand(self, name: str) -> Operand:
        """What this name refers to."""
        return self._operands[name]

    def parameter(self, name: str, what: str, get: Callable[[Any], Any]) -> str:
        """A parameter of the loop, which ``get`` finds in the operand ``name``."""
        parameter = f"v{self._numbers[name]}_{what}"
        self.parameters[parameter] = Parameter(name, get)
        return parameter

    def watch(self, name: str, access: Access, cell: str) -> None:
        """If this cell is watched, record the PE (once)."""
        site = self.parameter(name, f"site{access:d}", lambda own: access.site(own.memory))
        count = f"marks[{Mark.SEEN:d}]"
        with self.block(f"if watched == {site} and watched_cell == {cell}:"):
            with self.block(f"if {count} == 0 or seen[{count} - 1] != pe:"):
                self.line(f"seen[{count}] = pe")
                self.line(f"{count} += 1")

    # ---- values ----

    def constant(self, value: Any) -> Value:
        """A Python value, with its type."""
        kind = kind_of(value)
        if value is None:
            return Value(None, "0")
        if kind is None:
            raise UnsupportedError(repr(value))
        return Value(kind, self.let(f"{kind.cast}({value!r})"))

    def solid(self, value: Value) -> Value:
        """The same value, which cannot be ``None``."""
        if value.kind is None:
            raise UnsupportedError("None")
        if value.state is not None:
            self.refuse(f"{value.state} != {IS_VALUE}")
        return Value(value.kind, value.text)

    def number(self, value: Value) -> Value:
        """The same number; a boolean becomes an integer."""
        value = self.solid(value)
        return self.converted(value, INT) if value.kind is BOOL else value

    def converted(self, value: Value, kind: Kind) -> Value:
        """The value converted to this type."""
        return Value(kind, self.let(f"{kind.cast}({value.text})"))

    def integer(self, value: Value) -> str:
        """The text of an integer."""
        value = self.number(value)
        if value.kind is REAL:
            raise UnsupportedError("a real number instead of an integer")
        return value.text

    def truth(self, value: Value) -> str:
        """The text of a test: is this value true?"""
        if value.kind is None:
            return "False"
        test = value.text if value.kind is BOOL else f"({value.text} != 0)"
        return test if value.state is None else f"({value.state} == {IS_VALUE} and {test})"

    def is_none(self, value: Value) -> str:
        """The text of a test: is this value ``None``?"""
        if value.kind is None:
            return "True"
        return "False" if value.state is None else f"({value.state} == {IS_NONE})"

    def state(self, value: Value) -> str:
        """The state of a value."""
        return value.state or str(IS_NONE if value.kind is None else IS_VALUE)

    def stored(self, values: str, states: str, cell: str, kind: Kind) -> Value:
        """The value of a cell, which must not be empty."""
        state = self.let(f"{states}[{cell}]")
        self.refuse(f"{state} == {IS_EMPTY}")
        return Value(kind, self.let(f"{values}[{cell}]"), state)

    def choose(self, test: str, yes: Callable[[], Value], no: Callable[[], Value]) -> Value:
        """One of the two values; the code of the other one is not run."""
        text, state = self.fresh(), self.fresh()
        kinds, ends = [], []
        for header, branch in ((f"if {test}:", yes), ("else:", no)):
            with self.block(header):
                value = branch()
                kinds.append(value.kind)
                ends.append((len(self._lines), "    " * self._indent, value))
                self.line("pass")
        kind, *others = {kind for kind in kinds if kind is not None} or {INT}
        if others:
            raise UnsupportedError("two different types")
        for place, indent, value in ends:
            result = value.text if value.kind else f"{kind.cast}(0)"
            self._lines[place] = (f"{indent}{text}, {state} = {result}, "
                                  f"np.uint8({self.state(value)})")
        return Value(kind if any(kinds) else None, text,
                     None if all(self.state(value) == str(IS_VALUE) for *_, value in ends)
                     else state)
