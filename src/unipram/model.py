"""Les modèles de concurrence de la PRAM (cours 2)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

from unipram.source import SourceLine

__all__ = ["AccessViolation", "Model"]


@dataclass(frozen=True)
class Model:
    """Un modèle dit si plusieurs PE peuvent lire, ou écrire, la même case dans un pas.

    C'est une simple valeur : le simulateur ne connaît aucun modèle en particulier.
    On peut donc en ajouter un sans rien modifier, par exemple
    ``Model("ERCW", concurrent_reads=False, concurrent_writes=True)``.
    """

    name: str
    concurrent_reads: bool
    concurrent_writes: bool

    #: lecture exclusive, écriture exclusive
    EREW: ClassVar[Model]
    #: lecture concurrente, écriture exclusive
    CREW: ClassVar[Model]
    #: lecture et écriture concurrentes (voir ``unipram.writes``)
    CRCW: ClassVar[Model]

    def allows(self, readers: int, writers: int) -> bool:
        """Une case peut-elle avoir autant de lecteurs et d'écrivains dans un pas ?"""
        return ((self.concurrent_reads or readers <= 1)
                and (self.concurrent_writes or writers <= 1))


Model.EREW = Model("EREW", concurrent_reads=False, concurrent_writes=False)
Model.CREW = Model("CREW", concurrent_reads=True, concurrent_writes=False)
Model.CRCW = Model("CRCW", concurrent_reads=True, concurrent_writes=True)


class AccessViolation(RuntimeError):
    """Levée quand un pas ne respecte pas le modèle.

    :param culprits: les PE responsables.
    """

    #: dans le langage du cours, la ligne fautive
    line: SourceLine | None = None

    def __init__(self, message: str, culprits: Iterable[Any] = ()) -> None:
        super().__init__(message)
        self.culprits = tuple(sorted(culprits))
