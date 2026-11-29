"""Ce que désignent les noms : variables et tableaux, partagés ou privés.

Ce qui est créé dans la partie séquentielle est partagé. Ce qui est créé dans une boucle
parallèle est privé : chaque PE a le sien.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from operator import index as to_integer
from typing import Any

__all__ = ["EMPTY", "Array", "Cell", "Names", "Store", "Symbol", "Variable", "symbol"]


class _Empty:
    """La valeur d'une case où rien n'a encore été écrit."""

    def __repr__(self) -> str:
        return "?"


EMPTY = _Empty()


class Symbol(ABC):
    """Ce que désigne un nom : une variable, un tableau ou une fonction.

    Une méthode lève ``LookupError`` quand ce nom ne peut pas être utilisé ainsi.
    """

    __slots__ = ()  # il peut y avoir des millions de variables privées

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


class Names:
    """Ce que voit un PE : ce qui est à lui, puis ce que contient ``outer``."""

    __slots__ = ("_lost", "_outer", "_own")

    def __init__(self, own: dict[str, Symbol], outer: Names | None = None) -> None:
        self._own = own
        self._outer = outer
        self._lost: frozenset[str] = frozenset()

    def find(self, name: str) -> Symbol | None:
        """Ce que désigne ce nom, ou ``None``."""
        found = self._own.get(name)
        if found is None and self._outer is not None:
            return self._outer.find(name)
        return found

    def bind(self, name: str, found: Symbol) -> None:
        """Ce nom désigne maintenant ``found``, sans changer ``outer``."""
        self._own[name] = found

    def forget(self, inner: Names) -> None:
        """Retient les noms qui n'existaient que dans ``inner``, pour :meth:`missing`."""
        self._lost = self._lost.union(inner._own)

    def missing(self, name: str) -> str:
        """Le message pour un nom qui ne désigne rien."""
        if name in self._lost:
            return (f"{name} n'existe plus : créée dans une boucle parallèle, elle était "
                    "privée. Pour la partager, créez-la avant la boucle")
        return self._outer.missing(name) if self._outer else f"{name} n'a pas encore de valeur"


class Store(Symbol):
    """Des cases numérotées à partir de 0, partagées sauf si ``private`` est vrai."""

    __slots__ = ("name", "private", "values")

    def __init__(self, name: str, values: Iterable[Any], private: bool = False) -> None:
        self.name = name
        self.values = list(values)
        self.private = private

    @property
    def counted(self) -> bool:
        """Lire une case est-il un accès à la mémoire partagée ?"""
        return not self.private

    def write(self, index: int, value: Any, parallel: bool) -> None:
        """Modifie une case ; ``parallel`` : dans une boucle parallèle."""
        self.values[index] = value

    @abstractmethod
    def label(self, index: int) -> str:
        """Le nom d'une case, dans les messages et la trace."""


class Array(Store):
    """Un tableau."""

    __slots__ = ()

    def __len__(self) -> int:
        return len(self.values)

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


class Variable(Store):
    """Une variable : une seule case.

    La valeur d'une variable partagée est diffusée à tous les PE tant qu'elle vient de la
    partie séquentielle : la lire n'est pas un accès. Elle le devient dès qu'un PE la
    modifie dans une boucle parallèle, jusqu'à la prochaine écriture dans la partie
    séquentielle.
    """

    __slots__ = ("_broadcast",)

    def __init__(self, name: str, value: Any, private: bool = False) -> None:
        super().__init__(name, [value], private)
        self._broadcast = True

    @property
    def counted(self) -> bool:
        return super().counted and not self._broadcast

    def write(self, index: int, value: Any, parallel: bool) -> None:
        super().write(index, value, parallel)
        self._broadcast = not parallel

    def describe(self) -> str:
        return f"{self.name} est une variable"

    def value(self, read: Callable[[Cell], Any]) -> Any:
        return read(self.target())

    def argument(self, read: Callable[[Cell], Any]) -> Any:
        return self.value(read)

    def target(self) -> Cell:
        return Cell(self, 0)

    def label(self, index: int) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Cell:
    """Une case de la mémoire."""

    store: Store
    index: int

    @property
    def value(self) -> Any:
        return self.store.values[self.index]

    def __str__(self) -> str:
        return self.store.label(self.index)


def symbol(name: str, value: Any) -> Symbol:
    """Ce que désignera ``name`` : un tableau ou une fonction, sinon une variable partagée."""
    return value if isinstance(value, Symbol) else Variable(name, value)
