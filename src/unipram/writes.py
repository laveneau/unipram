"""Écritures concurrentes : que contient une case écrite par plusieurs PE (modèle CRCW) ?

Chaque réponse est une stratégie, injectée dans le simulateur. En ajouter une (par
exemple « un PE au hasard ») ne demande pas de modifier le simulateur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import reduce
from typing import Any

__all__ = ["ArbitraryWrite", "ConsistentWrite", "MergeWrite", "WriteConflict", "WritePolicy"]


class WriteConflict(ValueError):
    """Les valeurs écrites dans une même case sont incompatibles."""


class WritePolicy(ABC):
    """Choisit la valeur d'une case écrite par un ou plusieurs PE."""

    @abstractmethod
    def resolve(self, values: Sequence[Any]) -> Any:
        """La valeur de la case ; ``values`` (au moins une) suit l'ordre des PE.

        :raises WriteConflict: si ces valeurs sont incompatibles.
        """


class ArbitraryWrite(WritePolicy):
    """Une des valeurs l'emporte.

    Ici, celle du plus petit PE, pour que les exécutions soient reproductibles ;
    une vraie machine ne garantit rien.
    """

    def resolve(self, values: Sequence[Any]) -> Any:
        return values[0]


class ConsistentWrite(WritePolicy):
    """Toutes les valeurs doivent être identiques."""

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

    def resolve(self, values: Sequence[Any]) -> Any:
        return reduce(self.operator, values)
