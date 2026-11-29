"""Un pas : une action, la même pour tous les PE actifs, et ce qu'ils en voient."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from unipram.language.cells import EMPTY
from unipram.language.code import Access, Code
from unipram.language.memory import Cell, Names, Symbol
from unipram.language.teams import Members, Team
from unipram.source import SourceLine

__all__ = ["Action", "Place", "Record", "Scope", "Split", "Step"]


@dataclass
class Record:
    """Les accès des PE pendant un pas, dans l'ordre ; un PE est désigné par sa position."""

    reads: list[tuple[int, Cell]] = field(default_factory=list)
    writes: list[tuple[int, Cell, Any]] = field(default_factory=list)
    answers: list[tuple[int, bool]] = field(default_factory=list)

    def cells(self, access: Access) -> list[Cell]:
        """Les cases lues, ou écrites, dans l'ordre."""
        used = {Access.READ: [cell for _, cell in self.reads],
                Access.WRITE: [cell for _, cell, _ in self.writes]}
        return list(dict.fromkeys(used[access]))

    def readers(self) -> dict[Cell, list[int]]:
        """Les PE qui lisent chaque case ; chacun n'y est qu'une fois."""
        readers: dict[Cell, list[int]] = defaultdict(list)
        for pe, cell in self.reads:
            pes = readers[cell]
            if not pes or pes[-1] != pe:
                pes.append(pe)
        return readers

    def written(self) -> dict[Cell, dict[int, Any]]:
        """La valeur écrite par chaque PE dans chaque case."""
        written: dict[Cell, dict[int, Any]] = defaultdict(dict)
        for pe, cell, value in self.writes:
            written[cell][pe] = value
        return written


class Scope:
    """Ce que peut faire le PE ``pe`` pendant un pas ; ses accès sont notés."""

    __slots__ = ("_names", "_record", "pe")

    def __init__(self, names: Names, record: Record) -> None:
        self.pe = 0
        self._names = names
        self._record = record

    def value(self, name: str) -> Any:
        """La valeur d'une variable."""
        return self._find(name).value(self.read)

    def argument(self, name: str) -> Any:
        """La valeur d'une variable, ou le tableau (ou la fonction) de ce nom."""
        return self._find(name).argument(self.read)

    def element(self, name: str, index: Any) -> Cell:
        """La case ``name[index]``."""
        advice = f"le tableau {name} n'existe pas. Pour le créer : {name} = array(taille)"
        return self._find(name, advice).element(index)

    def target(self, name: str) -> Cell:
        """La case que modifie ``name = valeur`` ; si ce nom n'existe pas, il est créé.

        Il est alors partagé dans la partie séquentielle, et privé dans une boucle
        parallèle.
        """
        found = self._names.find(name, self.pe) or self._names.create(name, self.pe)
        return found.target()

    def bind(self, name: str, found: Symbol) -> None:
        """Ce nom désigne maintenant ``found``."""
        self._names.bind(name, self.pe, found)

    def function(self, name: str) -> Callable[..., Any]:
        found = self._names.find(name, self.pe)
        if not callable(found):
            raise LookupError(f"{name} n'est pas une fonction")
        return found

    def read(self, cell: Cell) -> Any:
        value = cell.value
        if value is EMPTY:
            raise LookupError(f"{cell} n'a pas encore de valeur")
        if cell.store.counted:
            self._record.reads.append((self.pe, cell))
        return value

    def write(self, cell: Cell, value: Any) -> None:
        """Note une écriture : elle prend effet à la fin du pas."""
        self._record.writes.append((self.pe, cell, value))

    def answer(self, value: Any) -> None:
        """Note la réponse à un test."""
        self._record.answers.append((self.pe, bool(value)))

    def _find(self, name: str, advice: str = "") -> Symbol:
        found = self._names.find(name, self.pe)
        if found is None:
            raise LookupError(self._names.missing(
                name, advice or f"{name} n'a pas encore de valeur"))
        return found


class Action(ABC):
    """Ce que fait chaque PE : on peut l'interpréter, et parfois la compiler."""

    def __init__(self, names: frozenset[str], target: str | None = None) -> None:
        #: tous les noms utilisés
        self.names = names
        #: le nom modifié
        self.target = target

    @abstractmethod
    def act(self, scope: Scope) -> Any:
        """Le travail d'un PE, pour l'interpréteur."""

    @abstractmethod
    def lower(self, code: Code) -> None:
        """Le même travail, en code compilé.

        :raises UnsupportedError: s'il faut l'interpréteur.
        """


@dataclass(frozen=True)
class Place:
    """Où en est l'exécution.

    :param number: le numéro du pas, ou du suivant si ce n'en est pas un.
    """

    number: int
    line: SourceLine
    team: Team

    @property
    def where(self) -> str:
        """Le pas et sa ligne, pour les messages d'erreur."""
        return f"pas {self.number} ({self.line})"


@dataclass(frozen=True)
class Step(Place):
    """Un pas à faire."""

    action: Action


@dataclass(frozen=True)
class Split:
    """Le résultat d'un test : les PE qui répondent oui, et les autres."""

    yes: Members
    no: Members
