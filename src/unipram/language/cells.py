"""How cells are stored: a Python list, or arrays that numba can read.

A list accepts all values, and it is fast for a few cells. Typed arrays suit large
sizes, if all the values have the same type (``None`` and empty cells are allowed).
Going from one to the other does not change any value.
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
    """The value of a cell that nothing has been written to."""

    def __repr__(self) -> str:
        return "?"


EMPTY = _Empty()

#: The state of a typed cell; an empty cell contains 0.
IS_EMPTY, IS_VALUE, IS_NONE = 0, 1, 2

#: From this size, a new array filled with one value is typed.
LARGE = 1 << 12


@dataclass(frozen=True)
class Kind:
    """A type of values, for Python and for numba.

    :param cast: the text of a conversion to this type.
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
    """The type of this value; ``None`` if a typed array cannot contain it."""
    kind = KINDS.get(type(value))
    return None if kind is INT and not _MIN <= value <= _MAX else kind


def fits(values: range) -> bool:
    """Do the integers of this ``range`` fit in a typed array?"""
    return all(kind_of(bound) is INT for bound in (values.start, values.stop, values.step))


@dataclass(frozen=True)
class Patch:
    """New values, all of the same type, for some cells.

    :param chunks: indices, with the value and the state of each cell.
    :param whole: the values and the states of all the cells, if they all change.
    """

    kind: Kind
    chunks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]
    whole: tuple[np.ndarray, np.ndarray] | None = None


class Cells(ABC):
    """Cells numbered from 0.

    A change returns the cells to use from then on: they are sometimes the same object.
    """

    __slots__ = ()

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def get(self, index: int) -> Any:
        """The value of a cell, or ``EMPTY``."""

    @abstractmethod
    def put(self, index: int, value: Any) -> Cells:
        """Change one cell."""

    @abstractmethod
    def typed(self) -> TypedCells | None:
        """The same cells, typed; ``None`` if this is not possible."""

    @property
    def is_full(self) -> bool:
        """Is it certain that no cell is empty?"""
        return False

    @property
    def is_blank(self) -> bool:
        """Is it certain that all the cells are empty?"""
        return False

    def to_list(self) -> list[Any]:
        """All the values, in a Python list."""
        return [self.get(index) for index in range(len(self))]

    def patch(self, patch: Patch) -> Cells:
        """Change several cells."""
        if patch.whole is not None:
            return TypedCells(patch.kind, *patch.whole)
        return self._patch(patch)

    def _patch(self, patch: Patch) -> Cells:
        """Change the cells one by one."""
        cells: Cells = self
        for indices, *new in patch.chunks:
            values = TypedCells(patch.kind, *new).to_list()
            for index, value in zip(indices.tolist(), values, strict=True):
                cells = cells.put(index, value)
        return cells


class ListCells(Cells):
    """A Python list: accepts all values.

    After a failure, ``typed`` waits for as many changes as there are cells before
    it tries again: its attempts thus cost no more than the changes.

    :param mixed: have several types already been seen?
    """

    __slots__ = ("_values", "_wait")

    def __init__(self, values: Iterable[Any], mixed: bool = False) -> None:
        self._values = list(values)
        self._wait = len(self._values) if mixed else 0

    def __len__(self) -> int:
        return len(self._values)

    def get(self, index: int) -> Any:
        """The element of the list."""
        return self._values[index]

    def put(self, index: int, value: Any) -> Cells:
        """Change the element; ``typed`` then has one change less to wait for."""
        self._values[index] = value
        self._wait -= 1
        return self

    @property
    def is_full(self) -> bool:
        """Look for an empty cell."""
        return EMPTY not in self._values

    def to_list(self) -> list[Any]:
        """A copy of the list."""
        return list(self._values)

    def typed(self) -> TypedCells | None:
        """Convert the list, if all its values have the same type."""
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
        except OverflowError:  # an integer that is too large
            return None


class TypedCells(Cells):
    """Values of the same type; ``None`` and empty cells have a separate state."""

    __slots__ = ("kind", "states", "values")

    def __init__(self, kind: Kind, values: np.ndarray, states: np.ndarray) -> None:
        self.kind = kind
        self.values = values
        self.states = states

    def __len__(self) -> int:
        return len(self.values)

    def get(self, index: int) -> Any:
        """The value, converted to a Python one."""
        state = self.states[index]
        if state == IS_VALUE:
            return self.values[index].item()
        return None if state == IS_NONE else EMPTY

    def put(self, index: int, value: Any) -> Cells:
        """Change the cell; a value of another type needs a list."""
        if value is None:
            self.states[index] = IS_NONE
        elif kind_of(value) is self.kind:
            self.values[index] = value
            self.states[index] = IS_VALUE
        else:
            return ListCells(self.to_list(), mixed=True).put(index, value)
        return self

    def to_list(self) -> list[Any]:
        """Convert all the values at once, then add ``None`` and the empty cells."""
        values: list[Any] = self.values.tolist()
        for index in np.flatnonzero(self.states != IS_VALUE).tolist():
            values[index] = self.get(index)
        return values

    @property
    def is_full(self) -> bool:
        """Look at the states of all the cells."""
        return bool(self.states.all())  # IS_EMPTY is 0

    def typed(self) -> TypedCells | None:
        """The cells themselves."""
        return self

    def _patch(self, patch: Patch) -> Cells:
        """Change the cells all at once, if the new values have the same type."""
        if patch.kind is not self.kind:
            return super()._patch(patch)
        for indices, values, states in patch.chunks:
            self.values[indices] = values
            self.states[indices] = states
        return self


class BlankCells(Cells):
    """Cells that are all empty: the first written values will set their type."""

    __slots__ = ("_size",)

    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    @property
    def is_blank(self) -> bool:
        """Always true."""
        return True

    def get(self, index: int) -> Any:
        """Every cell is empty."""
        return EMPTY

    def put(self, index: int, value: Any) -> Cells:
        """The cells become a list: a single value does not set their type."""
        return ListCells([EMPTY] * self._size).put(index, value)

    def typed(self) -> TypedCells | None:
        """Not possible: there is no type yet."""
        return None

    def _patch(self, patch: Patch) -> Cells:
        """The new values set the type of the cells."""
        return TypedCells(patch.kind, np.zeros(self._size, patch.kind.dtype),
                          np.zeros(self._size, np.uint8)).patch(patch)


class AxisCells(Cells):
    """The index of a parallel loop for each PE: computed, so it uses no memory.

    :param period: each value is repeated for ``period`` consecutive PEs.
    """

    __slots__ = ("_size", "period", "values")

    def __init__(self, values: range, period: int, size: int) -> None:
        self.values = values
        self.period = period
        self._size = size

    def __len__(self) -> int:
        return self._size

    def get(self, index: int) -> Any:
        """Compute the index of this PE."""
        return self.values[index // self.period % len(self.values)]

    def put(self, index: int, value: Any) -> Cells:
        """The cells become a list, because they can no longer be computed."""
        return ListCells(self.to_list()).put(index, value)

    @property
    def is_full(self) -> bool:
        """Always true."""
        return True

    def typed(self) -> TypedCells | None:
        """Compute all the indices."""
        if not fits(self.values):
            return None
        turns = np.arange(self._size) // self.period % len(self.values)
        return TypedCells(INT, self.values.start + self.values.step * turns,
                          np.full(self._size, IS_VALUE, np.uint8))


def filled(size: int, value: Any) -> Cells:
    """``size`` cells that all have this value, or empty cells if it is ``EMPTY``."""
    if value is EMPTY:
        return BlankCells(size)
    kind = kind_of(value)
    if size < LARGE or kind is None:
        return ListCells([value] * size)
    return TypedCells(kind, np.full(size, value, kind.dtype),
                      np.full(size, IS_VALUE, np.uint8))


def from_array(array: np.ndarray) -> Cells:
    """A copy of the values of a NumPy array, which become Python values."""
    kind = next((kind for kind in KINDS.values() if array.dtype == kind.dtype), None)
    if array.ndim != 1 or array.size < LARGE or kind is None:
        return ListCells(array.tolist())
    return TypedCells(kind, np.array(array), np.full(array.size, IS_VALUE, np.uint8))
