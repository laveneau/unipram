"""Traduire une instruction en une boucle compilée, qui donne les mêmes résultats.

La boucle parcourt les PE. Dès que le résultat pourrait ne pas être celui de Python (une
erreur, un entier trop grand...), elle **refuse** : elle s'arrête sans rien modifier, et
l'interpréteur refait le pas.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Protocol

import numpy as np

from unipram.language.cells import BOOL, INT, IS_EMPTY, IS_NONE, IS_VALUE, REAL, Kind, kind_of

__all__ = ["BLOCK", "GLOBALS", "Access", "Argument", "Code", "Mark", "Operand", "Parameter",
           "ReadRule", "UnsupportedError", "Value", "WriteRule"]

#: Les bornes d'un ``range`` restent en deçà : ses calculs tiennent dans 64 bits.
FAR = 1 << 61

#: Le nombre de PE qu'un appel du code compilé traite au plus.
BLOCK = 1 << 16

#: Ce que le code compilé connaît.
GLOBALS = {"np": np, "inf": np.inf,
           "MIN": np.int64(-(1 << 63)), "MAX": np.int64((1 << 63) - 1)}


class UnsupportedError(Exception):
    """Le code compilé ne sait pas faire cette instruction : l'interpréteur la fera."""


class Access(IntEnum):
    """Les sortes d'accès à la mémoire partagée."""

    READ = 0
    WRITE = 1

    def site(self, memory: object) -> int:
        """Le numéro de cette sorte d'accès à cette mémoire, même si elle a deux noms."""
        return 2 * id(memory) + self


class Mark(IntEnum):
    """Ce que la boucle compilée note, en plus des signatures."""

    #: le premier PE qui a lu, ou écrit, une case que le modèle refuse
    READ = 0
    WRITE = 1
    #: le nombre de cases écrites
    WRITTEN = 2
    #: le nombre de PE qui ont utilisé la case surveillée
    SEEN = 3
    #: le premier PE qui a écrit une autre valeur dans la case refusée
    OTHER = 4


@dataclass(frozen=True)
class Value:
    """Une valeur dans le code : son type et son texte.

    :param kind: ``None`` pour la valeur ``None``.
    :param state: la variable qui contient son état, si elle peut valoir ``None``.
    """

    kind: Kind | None
    text: str
    state: str | None = None


class Argument(Protocol):
    """L'argument d'une fonction."""

    def lower(self, code: Code) -> Value:
        """Sa valeur."""

    def length(self, code: Code) -> Value:
        """La taille du tableau qu'il désigne."""


class Operand(ABC):
    """Ce que désigne un nom dans l'instruction ; par défaut, aucun usage n'est permis."""

    @property
    @abstractmethod
    def key(self) -> Hashable:
        """Ce dont le code dépend ; ses autres données sont des paramètres."""

    def load(self, code: Code, name: str) -> Value:
        """La valeur de la variable ``name``."""
        raise UnsupportedError(name)

    def element(self, code: Code, name: str, index: Value) -> Value:
        """La valeur de la case ``name[index]``."""
        raise UnsupportedError(name)

    def length(self, code: Code, name: str) -> Value:
        """La taille du tableau ``name``."""
        raise UnsupportedError(name)

    def call(self, code: Code, name: str, arguments: Sequence[Argument]) -> Value:
        """Le résultat de la fonction ``name``."""
        raise UnsupportedError(name)

    def assign(self, code: Code, name: str, value: Value) -> None:
        """Modifie la variable ``name`` à la fin du pas."""
        raise UnsupportedError(name)

    def assign_element(self, code: Code, name: str, index: Value, value: Value) -> None:
        """Modifie la case ``name[index]`` à la fin du pas."""
        raise UnsupportedError(name)

    def commit(self, kind: Kind, written: int, positions: Iterable[np.ndarray],
               everyone: bool) -> None:
        """Écrit les valeurs que le code a préparées.

        :param kind: le type de ces valeurs.
        :param written: le nombre de cases partagées à modifier.
        :param positions: les positions des PE actifs.
        :param everyone: tous les PE de la boucle parallèle sont-ils actifs ?
        """
        raise UnsupportedError("rien à écrire")


@dataclass(frozen=True)
class Parameter:
    """Un paramètre de la boucle : une donnée de l'opérande ``operand``."""

    operand: str
    get: Callable[[Any], Any]


class ReadRule(ABC):
    """Ce que le modèle permet pour les lectures de la mémoire partagée."""

    @abstractmethod
    def check(self, code: Code, name: str, cell: str) -> None:
        """Contrôle la lecture d'une case."""


class WriteRule(ABC):
    """Ce que devient une case déjà écrite pendant le pas."""

    @abstractmethod
    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        """Un autre PE écrit ``new`` ; la valeur ``old`` vient de ``writer``."""


class Code:
    """Le code de la boucle, que les nœuds d'une instruction écrivent.

    :param operands: ce que désigne chaque nom.
    """

    def __init__(self, operands: Mapping[str, Operand], reads: ReadRule,
                 writes: WriteRule) -> None:
        self.reads = reads
        self.writes = writes
        #: le type des valeurs écrites à la fin du pas
        self.written = INT
        self.parameters: dict[str, Parameter] = {}
        self._operands = operands
        self._numbers = {name: number for number, name in enumerate(operands)}
        self._lines: list[str] = []
        self._indent = 2
        self._count = 0

    @property
    def source(self) -> str:
        """Le texte de la boucle."""
        head = ["def kernel(start, offsets, base, marks, watched, watched_cell, seen, "
                f"yes, no, bounds, {', '.join(self.parameters)}):",
                "    chosen = 0",
                "    for k in range(offsets.size):",
                "        pe = start + np.int64(offsets[k])",
                "        tag = base + pe"]
        return "\n".join([*head, *self._lines, "    return chosen", ""])

    # ---- les lignes ----

    def line(self, text: str) -> None:
        self._lines.append("    " * self._indent + text)

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        """Les lignes ajoutées ensuite sont dans ce bloc : un ``if``, par exemple."""
        self.line(header)
        self._indent += 1
        yield
        self._indent -= 1

    def fresh(self) -> str:
        """Le nom d'une nouvelle variable."""
        self._count += 1
        return f"t{self._count}"

    def let(self, text: str) -> str:
        """Une nouvelle variable qui contient ce résultat."""
        name = self.fresh()
        self.line(f"{name} = {text}")
        return name

    def refuse(self, condition: str) -> None:
        """Si cette condition est vraie, l'interpréteur doit refaire le pas."""
        self.line(f"if {condition}: return -1")

    def answer(self, test: str) -> None:
        """Chaque PE répond à un test."""
        self.line("yes[chosen] = offsets[k]")
        self.line("no[k - chosen] = offsets[k]")
        self.line(f"chosen += {test}")

    def turns(self, *bounds: str) -> None:
        """Chaque PE note le début, la fin et le pas de son ``range``."""
        for number, bound in enumerate(bounds):
            self.refuse(f"not ({-FAR} <= {bound} <= {FAR})")
            self.line(f"bounds[{number}, k] = {bound}")
        self.refuse(f"bounds[{len(bounds) - 1}, k] == 0")

    # ---- les noms ----

    def operand(self, name: str) -> Operand:
        return self._operands[name]

    def parameter(self, name: str, what: str, get: Callable[[Any], Any]) -> str:
        """Un paramètre de la boucle, que ``get`` trouve dans l'opérande ``name``."""
        parameter = f"v{self._numbers[name]}_{what}"
        self.parameters[parameter] = Parameter(name, get)
        return parameter

    def watch(self, name: str, access: Access, cell: str) -> None:
        """Si cette case est surveillée, note le PE (une fois)."""
        site = self.parameter(name, f"site{access:d}", lambda own: access.site(own.memory))
        count = f"marks[{Mark.SEEN:d}]"
        with self.block(f"if watched == {site} and watched_cell == {cell}:"):
            with self.block(f"if {count} == 0 or seen[{count} - 1] != pe:"):
                self.line(f"seen[{count}] = pe")
                self.line(f"{count} += 1")

    # ---- les valeurs ----

    def constant(self, value: Any) -> Value:
        kind = kind_of(value)
        if value is None:
            return Value(None, "0")
        if kind is None:
            raise UnsupportedError(repr(value))
        return Value(kind, self.let(f"{kind.cast}({value!r})"))

    def solid(self, value: Value) -> Value:
        """La même valeur, qui ne peut pas être ``None``."""
        if value.kind is None:
            raise UnsupportedError("None")
        if value.state is not None:
            self.refuse(f"{value.state} != {IS_VALUE}")
        return Value(value.kind, value.text)

    def number(self, value: Value) -> Value:
        """Le même nombre ; un booléen devient un entier."""
        value = self.solid(value)
        return self.converted(value, INT) if value.kind is BOOL else value

    def converted(self, value: Value, kind: Kind) -> Value:
        return Value(kind, self.let(f"{kind.cast}({value.text})"))

    def integer(self, value: Value) -> str:
        """Le texte d'un entier."""
        value = self.number(value)
        if value.kind is REAL:
            raise UnsupportedError("un réel à la place d'un entier")
        return value.text

    def truth(self, value: Value) -> str:
        """Le texte d'un test : cette valeur est-elle vraie ?"""
        if value.kind is None:
            return "False"
        test = value.text if value.kind is BOOL else f"({value.text} != 0)"
        return test if value.state is None else f"({value.state} == {IS_VALUE} and {test})"

    def is_none(self, value: Value) -> str:
        """Le texte d'un test : cette valeur est-elle ``None`` ?"""
        if value.kind is None:
            return "True"
        return "False" if value.state is None else f"({value.state} == {IS_NONE})"

    def state(self, value: Value) -> str:
        """L'état d'une valeur."""
        return value.state or str(IS_NONE if value.kind is None else IS_VALUE)

    def stored(self, values: str, states: str, cell: str, kind: Kind) -> Value:
        """La valeur d'une case, qui ne doit pas être vide."""
        state = self.let(f"{states}[{cell}]")
        self.refuse(f"{state} == {IS_EMPTY}")
        return Value(kind, self.let(f"{values}[{cell}]"), state)

    def choose(self, test: str, yes: Callable[[], Value], no: Callable[[], Value]) -> Value:
        """Une des deux valeurs ; le code de l'autre n'est pas exécuté."""
        text, state = self.fresh(), self.fresh()
        kinds, ends = [], []
        for header, branch in ((f"if {test}:", yes), ("else:", no)):
            with self.block(header):
                value = branch()
                kinds.append(value.kind)
                ends.append((len(self._lines), "    " * self._indent, value))
                self.line("pass")
        kind, *others = {kind for kind in kinds if kind is not None} or {INT}
        if others:
            raise UnsupportedError("deux types différents")
        for place, indent, value in ends:
            result = value.text if value.kind else f"{kind.cast}(0)"
            self._lines[place] = (f"{indent}{text}, {state} = {result}, "
                                  f"np.uint8({self.state(value)})")
        return Value(kind if any(kinds) else None, text,
                     None if all(self.state(value) == str(IS_VALUE) for *_, value in ends)
                     else state)
