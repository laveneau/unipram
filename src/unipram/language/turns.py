"""The turns of a ``for`` loop: each PE can have its own."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from unipram.language.memory import Names
from unipram.language.teams import Block, Listed, Members, Packed
from unipram.language.values import count

__all__ = ["BlockTurns", "ListedTurns", "Turns", "UniformTurns"]


class Turns(ABC):
    """The turns of a ``for`` loop: each PE can have its own ``range``."""

    @abstractmethod
    def play(self, name: str) -> Iterator[Members]:
        """At each turn, give its value to the variable ``name``, then the active PEs."""


class ListedTurns(Turns):
    """A list of PEs, each with its values."""

    def __init__(self, names: Names, ranges: Sequence[tuple[int, range]]) -> None:
        self._names = names
        self._ranges = [(pe, values, count(values)) for pe, values in ranges]

    def play(self, name: str) -> Iterator[Members]:
        """Give each active PE its own value."""
        for turn in range(max(size for _, _, size in self._ranges)):
            active = [(pe, values[turn]) for pe, values, size in self._ranges if turn < size]
            for pe, value in active:
                self._names.assign(name, pe, value)
            yield Listed([pe for pe, _ in active])


class UniformTurns(Turns):
    """Many PEs, all with the same values."""

    def __init__(self, names: Names, members: Members, values: range) -> None:
        self._names = names
        self._members = members
        self._values = values

    def play(self, name: str) -> Iterator[Members]:
        """Give all the PEs the same value."""
        for value in self._values:
            self._names.assign_all(name, (
                (positions, np.full(positions.size, value, np.int64))
                for positions in self._members.positions()))
            yield self._members


@dataclass(frozen=True)
class BlockRanges:
    """PEs of the same block, and the ``range`` of each: start, step and number of values."""

    start: int
    offsets: np.ndarray
    first: np.ndarray
    step: np.ndarray
    length: np.ndarray

    def after(self, turn: int) -> BlockRanges:
        """Only the PEs that still do turn ``turn``."""
        active = self.length > turn
        if active.all():
            return self
        return BlockRanges(self.start, self.offsets[active], self.first[active],
                           self.step[active], self.length[active])

    @property
    def block(self) -> Block:
        """The PEs of this block."""
        return self.start, self.offsets

    def values(self, turn: int) -> tuple[np.ndarray, np.ndarray]:
        """The positions of the PEs, and the value of each one during this turn."""
        return self.start + self.offsets.astype(np.int64), self.first + turn * self.step


class BlockTurns(Turns):
    """Many PEs, each with its values."""

    def __init__(self, names: Names, blocks: Sequence[BlockRanges]) -> None:
        self._names = names
        self._blocks = blocks

    def play(self, name: str) -> Iterator[Members]:
        """Give the values block by block, without the PEs that have finished."""
        blocks = self._blocks
        for turn in range(max(int(block.length.max()) for block in blocks)):
            blocks = [block for block in (block.after(turn) for block in blocks)
                      if block.offsets.size]
            self._names.assign_all(name, (block.values(turn) for block in blocks))
            yield Packed([block.block for block in blocks])
