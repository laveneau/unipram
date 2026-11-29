"""Les PE actifs, désignés par leur position dans la boucle parallèle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from unipram.language.code import BLOCK
from unipram.language.memory import Names

__all__ = ["Block", "Everyone", "Listed", "Members", "Packed", "Team"]

#: Un bloc : sa première position, et la distance de chaque PE actif à cette position.
Block = tuple[int, np.ndarray]

_FULL = np.arange(BLOCK, dtype=np.uint16)


class Members(ABC):
    """Des positions, dans l'ordre croissant."""

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __iter__(self) -> Iterator[int]: ...

    @abstractmethod
    def blocks(self) -> Iterator[Block]:
        """Les mêmes, par blocs de positions proches."""

    def positions(self) -> Iterator[np.ndarray]:
        """Les mêmes, dans des tableaux."""
        return (start + offsets.astype(np.int64) for start, offsets in self.blocks())


class Everyone(Members):
    """Tous les PE de la boucle : ne prend pas de mémoire."""

    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self._size))

    def blocks(self) -> Iterator[Block]:
        return ((start, _FULL[:self._size - start]) for start in range(0, self._size, BLOCK))


class Listed(Members):
    """Quelques PE, dans une liste."""

    def __init__(self, positions: Sequence[int]) -> None:
        self._positions = positions

    def __len__(self) -> int:
        return len(self._positions)

    def __iter__(self) -> Iterator[int]:
        return iter(self._positions)

    def blocks(self) -> Iterator[Block]:
        positions = np.array(self._positions, np.int64)
        numbers = positions // BLOCK
        for chunk in np.split(positions, np.flatnonzero(np.diff(numbers)) + 1):
            if chunk.size:
                start = int(chunk[0]) // BLOCK * BLOCK
                yield start, (chunk - start).astype(np.uint16)


class Packed(Members):
    """Beaucoup de PE : deux octets pour chacun."""

    def __init__(self, blocks: Sequence[Block]) -> None:
        self._blocks = [(start, offsets) for start, offsets in blocks if offsets.size]
        self._size = sum(offsets.size for _, offsets in self._blocks)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        return (pe for positions in self.positions() for pe in positions.tolist())

    def blocks(self) -> Iterator[Block]:
        return iter(self._blocks)


@dataclass(frozen=True)
class Team:
    """Les PE actifs, et ce qu'ils voient. Hors des boucles parallèles, il n'y en a qu'un."""

    names: Names
    members: Members

    def only(self, active: Members) -> Team:
        """La même équipe, dont seuls ``active`` restent actifs."""
        return Team(self.names, active)
