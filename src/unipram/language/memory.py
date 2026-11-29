"""Ce que désignent les noms : variables et tableaux, partagés ou privés.

Ce qui est créé dans la partie séquentielle est partagé. Ce qui est créé dans une boucle
parallèle est privé : chaque PE a le sien.

Dans ce paquet, ``pe`` est la **position** d'un PE dans sa boucle parallèle : 0, 1, 2...
Elle vaut 0 dans la partie séquentielle. Son numéro, montré à l'utilisateur, peut être
différent : un couple ``(i, j)``, par exemple.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from math import prod
from operator import index as to_integer
from typing import Any, NamedTuple

import numpy as np

from unipram.language.cells import (
    EMPTY,
    INT,
    IS_VALUE,
    AxisCells,
    BlankCells,
    Cells,
    ListCells,
    Patch,
)
from unipram.language.ledger import Ledger
from unipram.language.operands import (
    AxisOperand,
    BroadcastOperand,
    Operand,
    PrivateVariable,
    SharedArray,
    SharedVariable,
    UnsupportedError,
)

__all__ = ["Array", "Cell", "Names", "PeNumber", "PrivateNames", "PrivateSlots", "SharedNames",
           "SharedSlot", "Slots", "Store", "Symbol", "Variable", "symbol"]

#: Le numéro d'un PE : un entier, ou un couple ``(i, j)``.
PeNumber = int | tuple[int, ...]


class Symbol(ABC):
    """Ce que désigne un nom : une variable, un tableau ou une fonction.

    Une méthode lève ``LookupError`` quand ce nom ne peut pas être utilisé ainsi.
    """

    @abstractmethod
    def describe(self) -> str:
        """Ce que c'est, pour les messages : « X est un tableau »."""

    def value(self, read: Callable[[Cell], Any]) -> Any:
        """La valeur dans un calcul ; ``read`` lit une case."""
        raise LookupError(f"{self.describe()}, pas une valeur")

    def argument(self, read: Callable[[Cell], Any]) -> Any:
        """Ce que reçoit une fonction ou une procédure : une valeur, ou l'objet lui-même."""
        return self

    @abstractmethod
    def target(self) -> Cell:
        """La case que modifie ``nom = valeur``."""

    def element(self, index: Any) -> Cell:
        """La case ``nom[index]``."""
        raise LookupError(f"{self.describe()}, pas un tableau")

    def operand(self, written: bool) -> Operand:
        """Ce que c'est, pour du code compilé, qui peut le modifier si ``written``."""
        raise UnsupportedError(self.describe())


class Store(ABC):
    """Des cases numérotées à partir de 0."""

    #: chaque PE a-t-il les siennes ?
    private = False
    #: ce qu'est une case, pour les messages
    word = "case"

    def __init__(self, name: str, cells: Cells) -> None:
        self.name = name
        self.cells = cells

    @property
    def counted(self) -> bool:
        """Lire une case est-il un accès à la mémoire partagée ?"""
        return not self.private

    @property
    def in_tables(self) -> bool:
        """La trace affiche-t-elle toutes ses cases après chaque pas ?"""
        return False

    @cached_property
    def ledger(self) -> Ledger:
        """Les accès du code compilé à ces cases."""
        return Ledger(len(self.cells))

    def write(self, index: int, value: Any, parallel: bool) -> None:
        """Modifie une case ; ``parallel`` : dans une boucle parallèle."""
        self.cells = self.cells.put(index, value)

    def patch(self, patch: Patch) -> None:
        """Modifie plusieurs cases, dans une boucle parallèle."""
        self.cells = self.cells.patch(patch)

    @abstractmethod
    def label(self, index: int) -> str:
        """Le nom d'une case, dans les messages et la trace."""


class Cell(NamedTuple):
    """Une case de la mémoire."""

    store: Store
    number: int

    @property
    def value(self) -> Any:
        return self.store.cells.get(self.number)

    @property
    def title(self) -> str:
        return f"{self.store.word} {self}"

    def __str__(self) -> str:
        return self.store.label(self.number)


class Array(Store, Symbol):
    """Un tableau."""

    def __init__(self, name: str, cells: Cells, private: bool = False) -> None:
        super().__init__(name, cells)
        self.private = private

    def __len__(self) -> int:
        return len(self.cells)

    @property
    def in_tables(self) -> bool:
        return not self.private

    def describe(self) -> str:
        return f"{self.name} est un tableau"

    def target(self) -> Cell:
        raise LookupError(f"{self.describe()} : il manque un indice")

    def element(self, index: Any) -> Cell:
        try:
            position = to_integer(index)
        except TypeError:
            raise LookupError(f"{self.name}[{index}] : un indice est un entier "
                              "(// est la division entière)") from None
        if not 0 <= position < len(self):
            raise LookupError(f"{self.name}[{index}] est hors du tableau (taille {len(self)})")
        return Cell(self, position)

    def label(self, index: int) -> str:
        return f"{self.name}[{index}]"

    def operand(self, written: bool) -> Operand:
        return SharedArray(self)


class Slots(Store):
    """Les cases où sont rangées des variables simples."""

    word = "variable"

    def label(self, index: int) -> str:
        return self.name


class SharedSlot(Slots):
    """La case d'une variable partagée.

    Sa valeur est diffusée à tous les PE tant qu'elle vient de la partie séquentielle : la
    lire n'est pas un accès. Elle le devient dès qu'un PE la modifie dans une boucle
    parallèle, jusqu'à la prochaine écriture dans la partie séquentielle.
    """

    def __init__(self, name: str, value: Any) -> None:
        super().__init__(name, ListCells([value]))
        self._broadcast = True

    @property
    def counted(self) -> bool:
        return not self._broadcast

    def write(self, index: int, value: Any, parallel: bool) -> None:
        super().write(index, value, parallel)
        self._broadcast = not parallel

    def patch(self, patch: Patch) -> None:
        super().patch(patch)
        self._broadcast = False


class PrivateSlots(Slots):
    """Une variable privée : une case par PE."""

    private = True


class Variable(Symbol):
    """Une variable simple, rangée dans une case."""

    __slots__ = ("_cell",)

    def __init__(self, store: Slots, pe: int = 0) -> None:
        self._cell = Cell(store, pe)

    def describe(self) -> str:
        return f"{self._cell} est une variable"

    def value(self, read: Callable[[Cell], Any]) -> Any:
        return read(self._cell)

    def argument(self, read: Callable[[Cell], Any]) -> Any:
        return read(self._cell)

    def target(self) -> Cell:
        return self._cell

    def operand(self, written: bool) -> Operand:
        if written or self._cell.store.counted:
            return SharedVariable(self._cell.store)
        return BroadcastOperand(self._cell.value)


def symbol(name: str, value: Any) -> Symbol:
    """Ce que désignera ``name`` : un tableau ou une fonction, sinon une variable partagée."""
    return value if isinstance(value, Symbol) else Variable(SharedSlot(name, value))


class Names(ABC):
    """Ce que voient les PE."""

    #: vrai dans une boucle parallèle
    parallel = False
    #: les numéros des PE sont-ils dans l'ordre croissant ?
    ascending = True
    #: le nombre de PE, actifs ou non
    size = 1

    @abstractmethod
    def find(self, name: str, pe: int) -> Symbol | None:
        """Ce que désigne ce nom pour un PE, ou ``None``."""

    @abstractmethod
    def create(self, name: str, pe: int) -> Symbol:
        """Une nouvelle variable, encore vide."""

    @abstractmethod
    def bind(self, name: str, pe: int, found: Symbol) -> None:
        """Ce nom désigne maintenant ``found``."""

    @abstractmethod
    def assign(self, name: str, pe: int, value: Any) -> None:
        """Ce nom désigne maintenant une variable qui a cette valeur."""

    @abstractmethod
    def missing(self, name: str, default: str) -> str:
        """Le message pour un nom qui ne désigne rien : ``default`` s'il n'a jamais existé."""

    @abstractmethod
    def number(self, pe: int) -> PeNumber:
        """Le numéro d'un PE, montré à l'utilisateur."""

    def shares(self, names: Iterable[str]) -> bool:
        """Ces noms désignent-ils la même chose pour tous les PE ?"""
        return True

    def assign_all(self, name: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> None:
        """Comme :meth:`assign`, avec des entiers, pour beaucoup de PE.

        :param chunks: des positions, et la valeur pour chacune.
        """
        for positions, values in chunks:
            for pe, value in zip(positions.tolist(), values.tolist(), strict=True):
                self.assign(name, pe, value)

    @abstractmethod
    def forget(self, names: Iterable[str]) -> None:
        """Retient que ces noms étaient privés, pour :meth:`missing`."""

    def operands(self, names: Iterable[str], written: str | None) -> dict[str, Operand]:
        """Ce que désignent ces noms, pour du code compilé.

        :param written: celui que modifie l'instruction ; une variable est créée si besoin.
        :raises UnsupportedError: si un nom ne désigne pas la même chose pour tous les PE,
            ou si le code compilé ne sait pas l'utiliser.
        """
        raise UnsupportedError("la partie séquentielle")


class SharedNames(Names):
    """Ce que voit le PE de la partie séquentielle : ce qu'il crée est partagé."""

    def __init__(self, names: Mapping[str, Symbol]) -> None:
        self._names = dict(names)
        self._lost: set[str] = set()

    def find(self, name: str, pe: int) -> Symbol | None:
        return self._names.get(name)

    def create(self, name: str, pe: int) -> Symbol:
        self.assign(name, pe, EMPTY)
        return self._names[name]

    def bind(self, name: str, pe: int, found: Symbol) -> None:
        self._names[name] = found

    def assign(self, name: str, pe: int, value: Any) -> None:
        self._names[name] = Variable(SharedSlot(name, value))

    def forget(self, names: Iterable[str]) -> None:
        self._lost.update(names)

    def missing(self, name: str, default: str) -> str:
        if name in self._lost:
            return (f"{name} n'existe plus : créée dans une boucle parallèle, elle était "
                    "privée. Pour la partager, créez-la avant la boucle")
        return default

    def number(self, pe: int) -> PeNumber:
        return 0


class PrivateNames(Names):
    """Ce que voient les PE d'une boucle parallèle : ce qu'ils créent est privé.

    Une variable privée est une colonne, avec une case par PE. Elle cache la variable
    partagée de même nom, mais seulement aux PE qui l'ont créée.

    :param axes: les valeurs des variables de la boucle.
    """

    parallel = True

    def __init__(self, axes: Mapping[str, range], outer: Names) -> None:
        sizes = [len(values) for values in axes.values()]
        self.size = prod(sizes)
        self._axes = [AxisCells(values, prod(sizes[k + 1:]), self.size)
                      for k, values in enumerate(axes.values())]
        self._columns = {name: PrivateSlots(name, cells)
                         for name, cells in zip(axes, self._axes, strict=True)}
        self._arrays: dict[str, dict[int, Symbol]] = {}
        self._outer = outer
        self.ascending = all(values.step > 0 for values in axes.values())

    @property
    def own(self) -> set[str]:
        """Les noms privés."""
        return {*self._columns, *self._arrays}

    def find(self, name: str, pe: int) -> Symbol | None:
        arrays = self._arrays.get(name)
        if arrays and pe in arrays:
            return arrays[pe]
        column = self._columns.get(name)
        if column is not None and column.cells.get(pe) is not EMPTY:
            return Variable(column, pe)
        return self._outer.find(name, 0)

    def create(self, name: str, pe: int) -> Symbol:
        return Variable(self._column(name), pe)

    def _column(self, name: str) -> PrivateSlots:
        if name not in self._columns:
            self._columns[name] = PrivateSlots(name, BlankCells(self.size))
        return self._columns[name]

    def bind(self, name: str, pe: int, found: Symbol) -> None:
        self._arrays.setdefault(name, {})[pe] = found

    def assign(self, name: str, pe: int, value: Any) -> None:
        self._arrays.get(name, {}).pop(pe, None)
        self._column(name).write(pe, value, parallel=True)

    def missing(self, name: str, default: str) -> str:
        return self._outer.missing(name, default)

    def forget(self, names: Iterable[str]) -> None:
        self._outer.forget(names)

    def number(self, pe: int) -> PeNumber:
        number = tuple(axis.get(pe) for axis in self._axes)
        return number if len(number) > 1 else number[0]

    def shares(self, names: Iterable[str]) -> bool:
        return self.own.isdisjoint(names)

    def assign_all(self, name: str, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> None:
        if name in self._arrays:
            super().assign_all(name, chunks)
        else:
            self._column(name).patch(Patch(INT, (
                (positions, values, np.full(values.size, IS_VALUE, np.uint8))
                for positions, values in chunks)))

    def operands(self, names: Iterable[str], written: str | None) -> dict[str, Operand]:
        return {name: self._operand(name, name == written) for name in names}

    def _operand(self, name: str, written: bool) -> Operand:
        shared = self._outer.find(name, 0)
        column = self._columns.get(name)
        if name in self._arrays or (column and shared and not column.cells.is_full):
            raise UnsupportedError(name)
        if column is None and shared is not None:
            return shared.operand(written)
        if column is None and not written:
            raise UnsupportedError(name)
        for axis in self._axes:
            if not written and column is not None and column.cells is axis:
                return AxisOperand(axis)
        return PrivateVariable(self._column(name))
