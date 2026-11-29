"""Les accès à la mémoire partagée pendant un pas : enregistrement et contrôle."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import numpy as np

from unipram.machine import PramArray
from unipram.model import AccessViolation, Model
from unipram.writes import WriteConflict, WritePolicy

__all__ = ["Access", "Cell", "Location", "Referee", "SharedView", "StepLog"]


class Location(Hashable, Protocol):
    """Ce que l'arbitre contrôle : une case ou une variable."""

    @property
    def title(self) -> str:
        """Son nom dans les messages : « case X[0] »."""


@dataclass(frozen=True, slots=True)
class Cell:
    """Une case de la mémoire partagée."""

    array: PramArray
    index: int

    def __str__(self) -> str:
        return f"{self.array.name}[{self.index}]"

    @property
    def title(self) -> str:
        return f"case {self}"


class Access(NamedTuple):
    """La lecture ou l'écriture d'une case par un PE."""

    pe: int
    cell: Cell
    value: Any


@dataclass
class StepLog:
    """Un pas, et les accès de ses PE, dans l'ordre où le simulateur les exécute."""

    number: int
    instruction: str
    processors: int
    reads: list[Access] = field(default_factory=list)
    writes: list[Access] = field(default_factory=list)

    def readers(self) -> dict[Cell, set[int]]:
        """Les PE qui lisent chaque case."""
        readers: dict[Cell, set[int]] = defaultdict(set)
        for access in self.reads:
            readers[access.cell].add(access.pe)
        return readers

    def written_values(self) -> dict[Cell, dict[int, Any]]:
        """Pour chaque case écrite, la dernière valeur écrite par chaque PE."""
        values: dict[Cell, dict[int, Any]] = defaultdict(dict)
        for access in self.writes:
            values[access.cell][access.pe] = access.value
        return values

    def accesses_per_pe(self) -> Counter[int]:
        """Le nombre d'accès de chaque PE."""
        return Counter(access.pe for access in [*self.reads, *self.writes])


class SharedView:
    """Un tableau partagé vu par un PE pendant un pas : chaque accès est enregistré."""

    __slots__ = ("_array", "_log", "_pe")

    def __init__(self, array: PramArray, pe: int, log: StepLog) -> None:
        self._array = array
        self._pe = pe
        self._log = log

    @property
    def size(self) -> int:
        return self._array.size

    def __len__(self) -> int:
        return self._array.size

    def __getitem__(self, index: Any) -> Any:
        cell = self._cell(index)
        value = self._array.storage[cell.index]
        self._log.reads.append(Access(self._pe, cell, value))
        return value

    def __setitem__(self, index: Any, value: Any) -> None:
        cell = self._cell(index)
        if self._array.dtype.kind in "iub" and _has_decimals(value):
            raise TypeError(f"{cell} = {value} : {self._array.name} contient des entiers "
                            "(utilisez // pour une division entière)")
        self._array.dtype.type(value)  # échoue ici, avec ce PE, si la valeur ne convient pas
        self._log.writes.append(Access(self._pe, cell, value))

    def _cell(self, index: Any) -> Cell:
        name = self._array.name
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"{name}[{index!r}] : un indice est un entier "
                            "(une case à la fois, pas de tranche)")
        if not 0 <= index < self._array.size:
            raise IndexError(f"pas {self._log.number}, PE {self._pe} : {name}[{index}] "
                             f"est hors du tableau (taille {self._array.size})")
        return Cell(self._array, int(index))


def _has_decimals(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and not float(value).is_integer()


class Referee:
    """L'arbitre, à la fin d'un pas : il contrôle le modèle, puis décide des écritures."""

    def __init__(self, model: Model, writes: WritePolicy) -> None:
        self.model = model
        self.writes = writes

    def settle(self, log: StepLog) -> dict[Cell, Any]:
        """Les cases à modifier et leur nouvelle valeur, du type du tableau.

        :raises AccessViolation: si le pas ne respecte pas le modèle.
        """
        values = self.decide(log.readers(), log.written_values(), f"pas {log.number}")
        # une fusion peut dépasser la capacité du type
        return {cell: cell.array.dtype.type(value) for cell, value in values.items()}

    def decide[C: Location](self, readers: Mapping[C, Iterable[Any]],
                            written: Mapping[C, Mapping[Any, Any]], where: str) -> dict[C, Any]:
        """La valeur de chaque case écrite, quelle que soit la sorte de case.

        :param readers: les PE qui lisent chaque case.
        :param written: la valeur écrite par chaque PE dans chaque case.
        :param where: l'endroit, pour les messages d'erreur (« pas 3 »).
        :raises AccessViolation: si ces accès ne respectent pas le modèle.
        """
        if not self.model.concurrent_writes:
            self._check_exclusive(written, "écrite", where)
        if not self.model.concurrent_reads:
            self._check_exclusive(readers, "lue", where)
        return {cell: self._resolve(cell, values, where) for cell, values in written.items()}

    def _check_exclusive[C: Location](self, users: Mapping[C, Iterable[Any]], verb: str,
                         where: str) -> None:
        for cell, pes in users.items():
            culprits = sorted(pes)
            if len(culprits) > 1:
                raise self.violation(cell, verb, culprits, where, len(culprits))

    def violation(self, cell: Location, verb: str, culprits: Sequence[Any], where: str,
                  count: int) -> AccessViolation:
        """L'erreur pour une case utilisée par ``count`` PE.

        :param culprits: ces PE, ou seulement les premiers s'il y en a trop.
        """
        listed = ", ".join(map(str, culprits[:8])) + (", ..." if count > 8 else "")
        return AccessViolation(f"{self.model.name} violé au {where} : la {cell.title} "
                               f"est {verb} par {count} PE ({listed})", culprits)

    def _resolve(self, cell: Location, values: Mapping[Any, Any], where: str) -> Any:
        try:
            return self.writes.resolve([values[pe] for pe in sorted(values)])
        except WriteConflict as conflict:
            raise AccessViolation(f"{where}, {cell.title} : {conflict}",
                                  values) from conflict
