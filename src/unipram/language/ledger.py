"""Le carnet des accès que fait du code compilé à un tableau partagé."""

from __future__ import annotations

from threading import Lock

import numpy as np

from unipram.language.cells import Kind, TypedCells

__all__ = ["Ledger", "Signatures"]


class Signatures:
    """Des numéros qui ne servent qu'une fois, même si plusieurs threads en demandent."""

    def __init__(self) -> None:
        self._next = 1
        self._lock = Lock()

    def take(self, count: int) -> int:
        """Réserve ``count`` numéros à la suite, et retourne le premier."""
        with self._lock:
            first = self._next
            self._next += count
        return first


class Ledger:
    """Qui a lu ou écrit chaque case pendant le pas, et les valeurs à écrire à la fin.

    Pendant un pas, chaque PE signe les cases qu'il utilise avec un numéro qui n'a encore
    jamais servi. Une signature plus ancienne vient donc d'un pas fini : il n'y a rien à
    effacer entre deux pas, qui coûtent le même temps quelle que soit la taille du tableau.
    """

    def __init__(self, size: int) -> None:
        self.readers = np.zeros(size, np.int64)
        self.writers = np.zeros(size, np.int64)
        #: les cases écrites
        self.written = np.empty(size, np.int64)
        self._pending: dict[Kind, TypedCells] = {}

    def pending(self, kind: Kind) -> TypedCells:
        """Les valeurs de ce type à écrire à la fin du pas."""
        if kind not in self._pending:
            size = len(self.written)
            self._pending[kind] = TypedCells(kind, np.empty(size, kind.dtype),
                                             np.empty(size, np.uint8))
        return self._pending[kind]

    def release(self, kind: Kind) -> TypedCells:
        """Les mêmes, que le carnet n'utilisera plus."""
        return self._pending.pop(kind)
