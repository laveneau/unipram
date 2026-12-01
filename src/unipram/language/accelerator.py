"""The accelerator: uses numba to compile the actions that many PEs run.

Compiling takes time, so small runs stay interpreted. If the compiled code cannot do a
step exactly like Python, the interpreter does this step.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from unipram.language.code import (
    BLOCK,
    GLOBALS,
    Access,
    Code,
    Mark,
    Operand,
    ReadRule,
    UnsupportedError,
    WriteRule,
)
from unipram.language.interpreter import Interpreter
from unipram.language.ledger import Signatures
from unipram.language.memory import Cell
from unipram.language.rules import EXCLUSIVE_WRITE, NO_READ, read_rule, write_rule
from unipram.language.steps import Action, Place, Record, Split, Step
from unipram.language.teams import Block, Members, Packed, Team
from unipram.language.turns import BlockRanges, BlockTurns, Turns
from unipram.model import Model

__all__ = ["Accelerator", "Engine", "NoAccelerator", "compiled"]

#: Larger than all the signatures.
NEVER = (1 << 63) - 1

#: The largest number of faulty PEs given by an error.
MAX_CULPRITS = 1 << 16

Loop = Callable[..., int]


def compiled(function: Loop) -> Loop:
    """The same function, compiled by numba."""
    import numba  # slow to import, and often not needed

    loop: Loop = numba.njit(nogil=True, error_model="numpy")(function)
    return loop


def _allows(model: Model, access: Access, count: int) -> bool:
    """Can that many PEs use the same cell?"""
    return model.allows(*((count, 0) if access is Access.READ else (0, count)))


def _refuse(step: Step, interpreter: Interpreter, run: Run, access: Access,
            again: Run) -> None:
    """Raise the same error as the interpreter, for an access that the model refuses.

    The first faulty PE gives the possible cells. The code then runs again, without
    changing the memory, to find all the PEs that use the cell.

    :raises AccessViolation: if the cell is found.
    """
    first = int(run.marks[access]) - run.base
    for cell in interpreter.trial(step, first).cells(access):
        pes, count = again.users(access, cell)
        if not _allows(interpreter.referee.model, access, count):
            interpreter.forbid(step, cell, access, pes, count)
        if count > 1:  # different values: the write policy refuses them
            pes = sorted({*pes, int(run.marks[Mark.OTHER]) - run.base})
            interpreter.decide(step, Record(writes=[
                write for pe in pes for write in interpreter.trial(step, pe).writes]))


class Engine:
    """What can do a step faster than the interpreter; by default, nothing."""

    def step(self, step: Step, interpreter: Interpreter) -> Split | None:
        """Do a step like ``interpreter``, or change nothing and return ``None``."""
        return None

    def turns(self, place: Place, action: Action) -> Turns | None:
        """The turns of a ``for`` loop whose bounds are computed by ``action``, or ``None``."""
        return None


class NoAccelerator(Engine):
    """Everything is interpreted."""


class Kernel:
    """An action compiled for given types of data."""

    def __init__(self, action: Action, operands: Mapping[str, Operand], reads: ReadRule,
                 writes: WriteRule, compiler: Callable[[Loop], Loop]) -> None:
        code = Code(operands, reads, writes)
        action.lower(code)
        names: dict[str, Any] = dict(GLOBALS)
        exec(compile(code.source, "<unipram>", "exec"), names)
        self.loop = compiler(names["kernel"])
        # do not keep code: it knows the data of this run
        self.parameters = list(code.parameters.values())
        self.written = code.written


class Run:
    """A team runs some compiled code.

    :param base: the smallest signature; a PE adds its position to get its own.
    """

    def __init__(self, kernel: Kernel, operands: Mapping[str, Operand], members: Members,
                 base: int) -> None:
        self.members = members
        self.base = base
        self.marks = np.array([NEVER, NEVER, 0, 0, 0], np.int64)
        self.yes, self.no = np.empty((2, BLOCK), np.uint16)
        self.bounds = np.empty((3, BLOCK), np.int64)
        self.seen = np.empty(BLOCK, np.int64)
        self._loop = kernel.loop
        self._data = [parameter.get(operands[parameter.operand])
                      for parameter in kernel.parameters]

    def users(self, access: Access, cell: Cell) -> tuple[list[int], int]:
        """The first PEs that use this cell, and the total number of these PEs."""
        pes: list[int] = []
        count = 0
        for _ in self.blocks(access.site(cell.store), cell.number):
            seen = int(self.marks[Mark.SEEN])
            self.marks[Mark.SEEN] = 0
            pes += self.seen[:min(seen, MAX_CULPRITS - len(pes))].tolist()
            count += seen
        return pes, count

    def blocks(self, site: int = -1, cell: int = -1) -> Iterator[tuple[Block, int]]:
        """Each block, after it has run, and the number of PEs that answer yes.

        This number is negative if the code refuses this block.

        :param site: the kind of access to watch (see ``Access.site``).
        :param cell: the cell to watch.
        """
        for start, offsets in self.members.blocks():
            yield (start, offsets), self._loop(
                start, offsets, self.base, self.marks, site, cell, self.seen, self.yes,
                self.no, self.bounds, *self._data)


class Accelerator(Engine):
    """Compiles an action once enough PEs have run it.

    Two delays matter: the first import of numba, then the compilation of each action.
    The accelerator does not wait much longer than what they cost.

    Several threads can use the same accelerator.

    :param start: the work of all the actions before anything is compiled.
    :param work: the work of an action before it is compiled.
    :param team: a step with fewer PEs is interpreted.
    :param compiler: compiles the loop.
    """

    def __init__(self, start: int = 1 << 18, work: int = 1 << 16, team: int = 16,
                 compiler: Callable[[Loop], Loop] = compiled) -> None:
        self._start = start
        self._threshold = work
        self._team = team
        self._compiler = compiler
        self._total = 0
        self._signatures = Signatures()
        self._work: WeakKeyDictionary[Action, int] = WeakKeyDictionary()
        self._kernels: WeakKeyDictionary[Action, dict[Hashable, Kernel | None]] = (
            WeakKeyDictionary())

    def step(self, step: Step, interpreter: Interpreter) -> Split | None:
        """Run the compiled action, if it is worth it and can be compiled."""
        team, referee = step.team, interpreter.referee
        if interpreter.observers or not self._is_worth(step.action, len(team.members)):
            return None
        try:
            writes = write_rule(referee.model, referee.writes, team.names.ascending)
            operands = team.names.operands(sorted(step.action.names), step.action.target)
            kernel = self._kernel(step.action, operands, read_rule(referee.model), writes)
        except UnsupportedError:
            return None
        run = self._run(kernel, operands, team)
        yes: list[Block] = []
        no: list[Block] = []
        for (start, offsets), chosen in run.blocks():
            if chosen < 0:
                for pe in (start + offsets.astype(np.int64)).tolist():
                    interpreter.trial(step, pe)  # the error of a PE, if there is one
                return None
            rest = offsets.size - chosen
            yes.append((start, run.yes[:chosen].copy() if rest else offsets))
            no.append((start, run.no[:rest].copy() if chosen else offsets))
        for access in (Access.WRITE, Access.READ):  # in the order of the referee
            if run.marks[access] != NEVER:
                if team.names.ascending:
                    _refuse(step, interpreter, run, access, self._run(kernel, operands, team))
                return None
        if step.action.target is not None:
            operands[step.action.target].commit(
                kernel.written, int(run.marks[Mark.WRITTEN]), team.members.positions(),
                len(team.members) == team.names.size)
        return Split(Packed(yes), Packed(no))

    def turns(self, place: Place, action: Action) -> Turns | None:
        """Compute the bounds of all the PEs with compiled code, if it is worth it."""
        team = place.team
        if not self._is_worth(action, len(team.members)):
            return None
        try:
            operands = team.names.operands(sorted(action.names), None)
            kernel = self._kernel(action, operands, NO_READ, EXCLUSIVE_WRITE)
        except UnsupportedError:
            return None
        run = self._run(kernel, operands, team)
        ranges = []
        for (start, offsets), chosen in run.blocks():
            if chosen < 0:
                return None
            first, stop, step = run.bounds[:, :offsets.size].copy()
            length = np.maximum((stop - first + step - np.sign(step)) // step, 0)
            ranges.append(BlockRanges(start, offsets, first, step, length))
        return BlockTurns(team.names, ranges)

    def _is_worth(self, action: Action, size: int) -> bool:
        """Should this action, which ``size`` PEs are about to run, be compiled?"""
        if size < self._team:
            return False
        self._total += size
        self._work[action] = self._work.get(action, 0) + size
        return self._total >= self._start and self._work[action] >= self._threshold

    def _kernel(self, action: Action, operands: Mapping[str, Operand], reads: ReadRule,
                writes: WriteRule) -> Kernel:
        """The compiled action: only once for the same types and the same rules."""
        kernels = self._kernels.setdefault(action, {})
        key = (reads, writes, *(operand.key for operand in operands.values()))
        if key not in kernels:
            kernels[key] = None
            kernels[key] = Kernel(action, operands, reads, writes, self._compiler)
        kernel = kernels[key]
        if kernel is None:
            raise UnsupportedError("already tried")
        return kernel

    def _run(self, kernel: Kernel, operands: Mapping[str, Operand], team: Team) -> Run:
        """A run, with signatures that have never been used."""
        return Run(kernel, operands, team.members, self._signatures.take(team.names.size))
