"""Les tours d'une boucle ``for`` : chaque PE peut avoir les siens."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from unipram.language.memory import Names
from unipram.language.teams import Block, Listed, Members, Packed

__all__ = ["BlockTurns", "ListedTurns", "Turns", "UniformTurns"]


class Turns(ABC):
    @abstractmethod
    def play(self, name: str) -> Iterator[Members]:
        """À chaque tour, donne sa valeur à la variable ``name``, puis les PE actifs."""


class ListedTurns(Turns):
    """Une liste de PE, chacun avec ses valeurs."""

    def __init__(self, names: Names, ranges: Sequence[tuple[int, range]]) -> None:
        self._names = names
        self._ranges = ranges

    def play(self, name: str) -> Iterator[Members]:
        for turn in range(max(len(values) for _, values in self._ranges)):
            active = [(pe, values[turn]) for pe, values in self._ranges if turn < len(values)]
            for pe, value in active:
                self._names.assign(name, pe, value)
            yield Listed([pe for pe, _ in active])


class UniformTurns(Turns):
    """Beaucoup de PE, tous avec les mêmes valeurs."""

    def __init__(self, names: Names, members: Members, values: range) -> None:
        self._names = names
        self._members = members
        self._values = values

    def play(self, name: str) -> Iterator[Members]:
        for value in self._values:
            self._names.assign_all(name, (
                (positions, np.full(positions.size, value, np.int64))
                for positions in self._members.positions()))
            yield self._members


@dataclass(frozen=True)
class BlockRanges:
    """Des PE du même bloc, et le ``range`` de chacun : début, pas et nombre de valeurs."""

    start: int
    offsets: np.ndarray
    first: np.ndarray
    step: np.ndarray
    length: np.ndarray

    def after(self, turn: int) -> BlockRanges:
        """Seulement les PE qui font encore le tour ``turn``."""
        active = self.length > turn
        if active.all():
            return self
        return BlockRanges(self.start, self.offsets[active], self.first[active],
                           self.step[active], self.length[active])

    @property
    def block(self) -> Block:
        return self.start, self.offsets

    def values(self, turn: int) -> tuple[np.ndarray, np.ndarray]:
        """Les positions des PE, et la valeur de chacun pendant ce tour."""
        return self.start + self.offsets.astype(np.int64), self.first + turn * self.step


class BlockTurns(Turns):
    """Beaucoup de PE, chacun avec ses valeurs."""

    def __init__(self, names: Names, blocks: Sequence[BlockRanges]) -> None:
        self._names = names
        self._blocks = blocks

    def play(self, name: str) -> Iterator[Members]:
        blocks = self._blocks
        for turn in range(max(int(block.length.max()) for block in blocks)):
            blocks = [block for block in (block.after(turn) for block in blocks)
                      if block.offsets.size]
            self._names.assign_all(name, (block.values(turn) for block in blocks))
            yield Packed([block.block for block in blocks])
