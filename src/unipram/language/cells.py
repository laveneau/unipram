"""Comment des cases sont rangées : une liste Python, ou des tableaux que numba sait lire.

Une liste accepte toutes les valeurs, et elle est rapide pour quelques cases. Des tableaux
typés conviennent aux grandes tailles, si toutes les valeurs sont du même type (``None`` et
les cases vides sont permis). Passer de l'un à l'autre ne change aucune valeur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["EMPTY", "IS_EMPTY", "IS_NONE", "IS_VALUE", "AxisCells", "BlankCells", "Cells",
           "Kind", "ListCells", "Patch", "TypedCells", "filled", "fits",
           "from_array", "kind_of"]


class _Empty:
    """La valeur d'une case où rien n'a encore été écrit."""

    def __repr__(self) -> str:
        return "?"


EMPTY = _Empty()

#: L'état d'une case typée ; une case vide vaut 0.
IS_EMPTY, IS_VALUE, IS_NONE = 0, 1, 2

#: Au-delà, un nouveau tableau rempli d'une même valeur est typé.
LARGE = 1 << 12


@dataclass(frozen=True)
class Kind:
    """Un type de valeurs, pour Python et pour numba.

    :param cast: le texte d'une conversion vers ce type.
    """

    python: type
    dtype: type[np.generic]
    cast: str


INT = Kind(int, np.int64, "np.int64")
REAL = Kind(float, np.float64, "np.float64")
BOOL = Kind(bool, np.bool_, "np.bool_")
KINDS = {kind.python: kind for kind in (INT, REAL, BOOL)}

_MIN, _MAX = -(1 << 63), (1 << 63) - 1


def kind_of(value: Any) -> Kind | None:
    """Le type de cette valeur ; ``None`` si un tableau typé ne peut pas la contenir."""
    kind = KINDS.get(type(value))
    return None if kind is INT and not _MIN <= value <= _MAX else kind


def fits(values: range) -> bool:
    """Les entiers de ce ``range`` tiennent-ils dans un tableau typé ?"""
    return all(kind_of(bound) is INT for bound in (values.start, values.stop, values.step))


@dataclass(frozen=True)
class Patch:
    """De nouvelles valeurs, toutes du même type, pour certaines cases.

    :param chunks: des indices, avec la valeur et l'état de chaque case.
    :param whole: les valeurs et les états de toutes les cases, si toutes changent.
    """

    kind: Kind
    chunks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]
    whole: tuple[np.ndarray, np.ndarray] | None = None


class Cells(ABC):
    """Des cases numérotées à partir de 0.

    Une modification retourne les cases à utiliser ensuite : ce sont parfois les mêmes.
    """

    __slots__ = ()

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def get(self, index: int) -> Any:
        """La valeur d'une case, ou ``EMPTY``."""

    @abstractmethod
    def put(self, index: int, value: Any) -> Cells:
        """Modifie une case."""

    @abstractmethod
    def typed(self) -> TypedCells | None:
        """Les mêmes cases, typées ; ``None`` si c'est impossible."""

    @property
    def is_full(self) -> bool:
        """Est-on sûr qu'aucune case n'est vide ?"""
        return False

    @property
    def is_blank(self) -> bool:
        """Est-on sûr que toutes les cases sont vides ?"""
        return False

    def to_list(self) -> list[Any]:
        return [self.get(index) for index in range(len(self))]

    def patch(self, patch: Patch) -> Cells:
        """Modifie plusieurs cases."""
        if patch.whole is not None:
            return TypedCells(patch.kind, *patch.whole)
        return self._patch(patch)

    def _patch(self, patch: Patch) -> Cells:
        cells: Cells = self
        for indices, *new in patch.chunks:
            values = TypedCells(patch.kind, *new).to_list()
            for index, value in zip(indices.tolist(), values, strict=True):
                cells = cells.put(index, value)
        return cells


class ListCells(Cells):
    """Une liste Python : accepte toutes les valeurs.

    Après un échec, :meth:`typed` attend autant de modifications qu'il y a de cases avant de
    réessayer : ses essais ne coûtent donc pas plus cher que les modifications.

    :param mixed: a-t-on déjà vu plusieurs types ?
    """

    __slots__ = ("_values", "_wait")

    def __init__(self, values: Iterable[Any], mixed: bool = False) -> None:
        self._values = list(values)
        self._wait = len(self._values) if mixed else 0

    def __len__(self) -> int:
        return len(self._values)

    def get(self, index: int) -> Any:
        return self._values[index]

    def put(self, index: int, value: Any) -> Cells:
        self._values[index] = value
        self._wait -= 1
        return self

    @property
    def is_full(self) -> bool:
        return EMPTY not in self._values

    def to_list(self) -> list[Any]:
        return list(self._values)

    def typed(self) -> TypedCells | None:
        if self._wait > 0:
            return None
        self._wait = len(self._values)
        types = set(map(type, self._values))
        kinds = [KINDS.get(found) for found in types - {type(None), _Empty}]
        if len(kinds) != 1 or kinds[0] is None:
            return None
        kind, values = kinds[0], self._values
        states = np.full(len(values), IS_VALUE, np.uint8)
        if len(types) > 1:
            states[:] = [IS_EMPTY if value is EMPTY else IS_NONE if value is None else IS_VALUE
                         for value in values]
            values = [value if state == IS_VALUE else kind.python()
                      for value, state in zip(values, states, strict=True)]
        try:
            return TypedCells(kind, np.array(values, kind.dtype), states)
        except OverflowError:  # un entier trop grand
            return None


class TypedCells(Cells):
    """Des valeurs du même type ; ``None`` et les cases vides ont un état à part."""

    __slots__ = ("kind", "states", "values")

    def __init__(self, kind: Kind, values: np.ndarray, states: np.ndarray) -> None:
        self.kind = kind
        self.values = values
        self.states = states

    def __len__(self) -> int:
        return len(self.values)

    def get(self, index: int) -> Any:
        state = self.states[index]
        if state == IS_VALUE:
            return self.values[index].item()
        return None if state == IS_NONE else EMPTY

    def put(self, index: int, value: Any) -> Cells:
        if value is None:
            self.states[index] = IS_NONE
        elif kind_of(value) is self.kind:
            self.values[index] = value
            self.states[index] = IS_VALUE
        else:
            return ListCells(self.to_list(), mixed=True).put(index, value)
        return self

    def to_list(self) -> list[Any]:
        values: list[Any] = self.values.tolist()
        for index in np.flatnonzero(self.states != IS_VALUE).tolist():
            values[index] = self.get(index)
        return values

    @property
    def is_full(self) -> bool:
        return bool(self.states.all())  # IS_EMPTY vaut 0

    def typed(self) -> TypedCells | None:
        return self

    def _patch(self, patch: Patch) -> Cells:
        if patch.kind is not self.kind:
            return super()._patch(patch)
        for indices, values, states in patch.chunks:
            self.values[indices] = values
            self.states[indices] = states
        return self


class BlankCells(Cells):
    """Des cases toutes vides : leur type sera celui des premières valeurs écrites."""

    __slots__ = ("_size",)

    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    @property
    def is_blank(self) -> bool:
        return True

    def get(self, index: int) -> Any:
        return EMPTY

    def put(self, index: int, value: Any) -> Cells:
        return ListCells([EMPTY] * self._size).put(index, value)

    def typed(self) -> TypedCells | None:
        return None

    def _patch(self, patch: Patch) -> Cells:
        return TypedCells(patch.kind, np.zeros(self._size, patch.kind.dtype),
                          np.zeros(self._size, np.uint8)).patch(patch)


class AxisCells(Cells):
    """L'indice d'une boucle parallèle pour chaque PE : calculé, donc sans mémoire.

    :param period: chaque valeur est répétée pour ``period`` PE à la suite.
    """

    __slots__ = ("_size", "period", "values")

    def __init__(self, values: range, period: int, size: int) -> None:
        self.values = values
        self.period = period
        self._size = size

    def __len__(self) -> int:
        return self._size

    def get(self, index: int) -> Any:
        return self.values[index // self.period % len(self.values)]

    def put(self, index: int, value: Any) -> Cells:
        return ListCells(self.to_list()).put(index, value)

    @property
    def is_full(self) -> bool:
        return True

    def typed(self) -> TypedCells | None:
        if not fits(self.values):
            return None
        turns = np.arange(self._size) // self.period % len(self.values)
        return TypedCells(INT, self.values.start + self.values.step * turns,
                          np.full(self._size, IS_VALUE, np.uint8))


def filled(size: int, value: Any) -> Cells:
    """``size`` cases qui ont toutes cette valeur, ou vides si c'est ``EMPTY``."""
    if value is EMPTY:
        return BlankCells(size)
    kind = kind_of(value)
    if size < LARGE or kind is None:
        return ListCells([value] * size)
    return TypedCells(kind, np.full(size, value, kind.dtype),
                      np.full(size, IS_VALUE, np.uint8))


def from_array(array: np.ndarray) -> Cells:
    """Une copie des valeurs d'un tableau NumPy, qui deviennent des valeurs Python."""
    kind = next((kind for kind in KINDS.values() if array.dtype == kind.dtype), None)
    if array.ndim != 1 or array.size < LARGE or kind is None:
        return ListCells(array.tolist())
    return TypedCells(kind, np.array(array), np.full(array.size, IS_VALUE, np.uint8))
