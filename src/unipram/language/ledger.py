"""Where compiled code records its accesses to a shared array."""

from __future__ import annotations

from threading import Lock

import numpy as np

from unipram.language.cells import Kind, TypedCells

__all__ = ["Ledger", "Signatures"]


class Signatures:
    """Numbers that are used only once, even if several threads ask for some."""

    def __init__(self) -> None:
        self._next = 1
        self._lock = Lock()

    def take(self, count: int) -> int:
        """Reserve ``count`` consecutive numbers, and return the first one."""
        with self._lock:
            first = self._next
            self._next += count
        return first


class Ledger:
    """Who read or wrote each cell during the step, and the values to write at its end.

    During a step, each PE signs the cells it uses with a number that has never been used
    before. An older signature thus comes from a finished step: nothing has to be erased
    between two steps, and their cost does not depend on the size of the array.
    """

    def __init__(self, size: int) -> None:
        self.readers = np.zeros(size, np.int64)
        self.writers = np.zeros(size, np.int64)
        #: the written cells
        self.written = np.empty(size, np.int64)
        self._pending: dict[Kind, TypedCells] = {}

    def pending(self, kind: Kind) -> TypedCells:
        """The values of this type to write at the end of the step."""
        if kind not in self._pending:
            size = len(self.written)
            self._pending[kind] = TypedCells(kind, np.empty(size, kind.dtype),
                                             np.empty(size, np.uint8))
        return self._pending[kind]

    def release(self, kind: Kind) -> TypedCells:
        """The same values, which the ledger will no longer use."""
        return self._pending.pop(kind)
