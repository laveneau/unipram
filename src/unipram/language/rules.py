"""How accesses are checked, in compiled code.

Each PE signs the cells it uses (see ``Ledger``). If a cell was signed by another PE
during the same step, then several PEs read it, or write to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from unipram.language.arithmetic import calculate, known
from unipram.language.cells import IS_VALUE
from unipram.language.code import (
    Access,
    Code,
    Mark,
    ReadRule,
    UnsupportedError,
    Value,
    WriteRule,
)
from unipram.model import Model
from unipram.writes import WritePolicy, WriteRules

__all__ = ["ANY_READ", "EXCLUSIVE_READ", "EXCLUSIVE_WRITE", "NO_READ", "read_rule", "write_rule"]


class AnyRead(ReadRule):
    """Several PEs can read the same cell."""

    def check(self, code: Code, name: str, cell: str) -> None:
        """Nothing to check."""
        pass


class ExclusiveRead(ReadRule):
    """Only one PE reads a cell; it can read it several times."""

    def check(self, code: Code, name: str, cell: str) -> None:
        """Mark the cell with the PE; record the mark of another PE, if there is one."""
        readers = code.parameter(name, "readers", lambda own: own.ledger.readers)
        reader, first = f"{readers}[{cell}]", f"marks[{Mark.READ:d}]"
        with code.block(f"if {reader} < base:"):
            code.line(f"{reader} = tag")
        with code.block(f"elif {reader} != tag and {reader} < {first}:"):
            code.line(f"{first} = {reader}")
        code.watch(name, Access.READ, cell)


class NoRead(ReadRule):
    """The shared memory cannot be read here: the interpreter will say why."""

    def check(self, code: Code, name: str, cell: str) -> None:
        """Never compile this read."""
        raise UnsupportedError(f"read of {name}")


def _refuse(code: Code, writer: str) -> None:
    """Record who first wrote to a refused cell, and the current PE."""
    first = f"marks[{Mark.WRITE:d}]"
    with code.block(f"if {writer} < {first}:"):
        code.line(f"{first} = {writer}")
        code.line(f"marks[{Mark.OTHER:d}] = tag")


class ExclusiveWrite(WriteRule):
    """Only one PE writes to a cell."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Refuse the second write."""
        _refuse(code, writer)


class FirstWrite(WriteRule):
    """The value of the first PE is kept."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Ignore the new value."""
        code.line("pass")


class SameWrite(WriteRule):
    """The values must be the same."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Refuse a different value."""
        with code.block(f"if {old.state} != {new.state} or "
                        f"({new.state} == {IS_VALUE} and {old.text} != {new.text}):"):
            _refuse(code, writer)


@dataclass(frozen=True)
class MergedWrite(WriteRule):
    """The values are merged, in the order of the PEs."""

    operator: Callable[[Any, Any], Any]

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Merge the new value with the old one, if the type stays the same."""
        merged = calculate(code, self.operator, old, new)
        if merged.kind is not old.kind:
            raise UnsupportedError("the merge changes the type")
        code.line(f"{old.text} = {merged.text}")


ANY_READ, EXCLUSIVE_READ, NO_READ = AnyRead(), ExclusiveRead(), NoRead()
EXCLUSIVE_WRITE, FIRST_WRITE, SAME_WRITE = ExclusiveWrite(), FirstWrite(), SameWrite()


class _Compiled(WriteRules[WriteRule]):
    """The rules of compiled code. The same rules are equal, so they are compiled once."""

    def first(self) -> WriteRule:
        """Keep the first value."""
        return FIRST_WRITE

    def same(self) -> WriteRule:
        """Refuse different values."""
        return SAME_WRITE

    def merged(self, operator: Callable[[Any, Any], Any]) -> WriteRule:
        """Merge the values, if compiled code knows the operator."""
        return MergedWrite(known(operator))

    def custom(self) -> WriteRule:
        """Not possible in compiled code."""
        raise UnsupportedError("an unknown write policy")


def read_rule(model: Model) -> ReadRule:
    """The read rule of this model."""
    return ANY_READ if model.concurrent_reads else EXCLUSIVE_READ


def write_rule(model: Model, policy: WritePolicy, ascending: bool) -> WriteRule:
    """The rule for this model and this policy.

    :param ascending: does the code handle the PEs in the order of their numbers?
    :raises UnsupportedError: if the interpreter is needed.
    """
    rule = policy.rule(_Compiled())
    if not model.concurrent_writes:
        return EXCLUSIVE_WRITE
    if not ascending:
        raise UnsupportedError("PEs in descending order")
    return rule
