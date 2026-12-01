"""The active PEs, given by their position in the parallel loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from unipram.language.code import BLOCK
from unipram.language.memory import Names

__all__ = ["Block", "Everyone", "Listed", "Members", "Packed", "Team"]

#: A block: its first position, and the distance from it to each active PE.
Block = tuple[int, np.ndarray]

_FULL = np.arange(BLOCK, dtype=np.uint16)


class Members(ABC):
    """Positions, in ascending order."""

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __iter__(self) -> Iterator[int]: ...

    @abstractmethod
    def blocks(self) -> Iterator[Block]:
        """The same positions, in blocks of nearby positions."""

    def positions(self) -> Iterator[np.ndarray]:
        """The same positions, in arrays."""
        return (start + offsets.astype(np.int64) for start, offsets in self.blocks())


class Everyone(Members):
    """All the PEs of the loop: uses no memory."""

    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self._size))

    def blocks(self) -> Iterator[Block]:
        """Full blocks; the last one can be smaller."""
        return ((start, _FULL[:self._size - start]) for start in range(0, self._size, BLOCK))


class Listed(Members):
    """A few PEs, in a list."""

    def __init__(self, positions: Sequence[int]) -> None:
        self._positions = positions

    def __len__(self) -> int:
        return len(self._positions)

    def __iter__(self) -> Iterator[int]:
        return iter(self._positions)

    def blocks(self) -> Iterator[Block]:
        """Cut the list where the number of the block changes."""
        positions = np.array(self._positions, np.int64)
        numbers = positions // BLOCK
        for chunk in np.split(positions, np.flatnonzero(np.diff(numbers)) + 1):
            if chunk.size:
                start = int(chunk[0]) // BLOCK * BLOCK
                yield start, (chunk - start).astype(np.uint16)


class Packed(Members):
    """Many PEs: two bytes for each."""

    def __init__(self, blocks: Sequence[Block]) -> None:
        self._blocks = [(start, offsets) for start, offsets in blocks if offsets.size]
        self._size = sum(offsets.size for _, offsets in self._blocks)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        return (pe for positions in self.positions() for pe in positions.tolist())

    def blocks(self) -> Iterator[Block]:
        """The blocks themselves."""
        return iter(self._blocks)


@dataclass(frozen=True)
class Team:
    """The active PEs, and what they see. Outside parallel loops, there is only one."""

    names: Names
    members: Members

    def only(self, active: Members) -> Team:
        """The same team, where only ``active`` stay active."""
        return Team(self.names, active)
