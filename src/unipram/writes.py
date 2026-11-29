"""Écritures concurrentes : que contient une case écrite par plusieurs PE (modèle CRCW) ?

Chaque réponse est une stratégie, injectée dans le simulateur. En ajouter une (par
exemple « un PE au hasard ») ne demande pas de modifier le simulateur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import reduce
from random import Random
from typing import Any, Protocol

__all__ = ["ArbitraryWrite", "ConsistentWrite", "MergeWrite", "WriteConflict", "WritePolicy",
           "WriteRules"]


class WriteConflict(ValueError):
    """Les valeurs écrites dans une même case sont incompatibles."""


class WriteRules[T](Protocol):
    """Ce qu'un moteur rapide sait faire ; chaque politique indique ce qui lui correspond."""

    def first(self) -> T:
        """Garder la valeur du plus petit PE."""

    def same(self) -> T:
        """Refuser des valeurs différentes."""

    def merged(self, operator: Callable[[Any, Any], Any]) -> T:
        """Fusionner les valeurs, dans l'ordre des PE."""

    def custom(self) -> T:
        """Il faut appeler ``resolve`` avec toutes les valeurs."""


class WritePolicy(ABC):
    """Choisit la valeur d'une case écrite par un ou plusieurs PE."""

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if "resolve" in vars(cls) and "rule" not in vars(cls):
            cls.rule = WritePolicy.rule  # type: ignore[method-assign]  # plus celle du parent

    def rule[T](self, rules: WriteRules[T]) -> T:
        """Ce qui donne le même résultat que :meth:`resolve`, parmi ``rules``."""
        return rules.custom()

    @abstractmethod
    def resolve(self, values: Sequence[Any]) -> Any:
        """La valeur de la case ; ``values`` (au moins une) suit l'ordre des PE.

        :raises WriteConflict: si ces valeurs sont incompatibles.
        """


class ArbitraryWrite(WritePolicy):
    """Une des valeurs l'emporte ; une vraie machine ne garantit pas laquelle.

    :param seed: si elle est donnée, le gagnant est tiré au hasard. Un algorithme juste
        marche avec toutes les graines. La même graine donne la même suite de tirages. Sans
        graine, c'est toujours le plus petit PE qui gagne.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._random = None if seed is None else Random(seed)

    def rule[T](self, rules: WriteRules[T]) -> T:
        return rules.first() if self._random is None else rules.custom()

    def resolve(self, values: Sequence[Any]) -> Any:
        return values[0] if self._random is None else self._random.choice(values)


class ConsistentWrite(WritePolicy):
    """Toutes les valeurs doivent être identiques."""

    def rule[T](self, rules: WriteRules[T]) -> T:
        return rules.same()

    def resolve(self, values: Sequence[Any]) -> Any:
        if any(value != values[0] for value in values[1:]):
            listed = ", ".join(str(value) for value in values[:8])
            raise WriteConflict(f"mode consistant violé, valeurs différentes : {listed}"
                                + (", ..." if len(values) > 8 else ""))
        return values[0]


class MergeWrite(WritePolicy):
    """Les valeurs sont fusionnées par un opérateur associatif (``max``, ``min``, +...)."""

    def __init__(self, operator: Callable[[Any, Any], Any]) -> None:
        self.operator = operator

    def rule[T](self, rules: WriteRules[T]) -> T:
        return rules.merged(self.operator)

    def resolve(self, values: Sequence[Any]) -> Any:
        return reduce(self.operator, values)
