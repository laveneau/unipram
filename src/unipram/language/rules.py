"""Le contrôle des accès, dans le code compilé.

Chaque PE signe les cases qu'il utilise (voir ``Ledger``). Une case signée par un autre PE
pendant le même pas est donc lue, ou écrite, par plusieurs PE.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from unipram.language.arithmetic import calculate, known
from unipram.language.cells import IS_VALUE
from unipram.language.code import (
    Access,
    Code,
    Mark,
    ReadRule,
    UnsupportedError,
    Value,
    WriteRule,
)
from unipram.model import Model
from unipram.writes import WritePolicy, WriteRules

__all__ = ["ANY_READ", "EXCLUSIVE_READ", "EXCLUSIVE_WRITE", "NO_READ", "read_rule", "write_rule"]


class AnyRead(ReadRule):
    """Plusieurs PE peuvent lire la même case."""

    def check(self, code: Code, name: str, cell: str) -> None:
        pass


class ExclusiveRead(ReadRule):
    """Une case est lue par un seul PE ; il peut la lire plusieurs fois."""

    def check(self, code: Code, name: str, cell: str) -> None:
        readers = code.parameter(name, "readers", lambda own: own.ledger.readers)
        reader, first = f"{readers}[{cell}]", f"marks[{Mark.READ:d}]"
        with code.block(f"if {reader} < base:"):
            code.line(f"{reader} = tag")
        with code.block(f"elif {reader} != tag and {reader} < {first}:"):
            code.line(f"{first} = {reader}")
        code.watch(name, Access.READ, cell)


class NoRead(ReadRule):
    """La mémoire partagée ne peut pas être lue ici : l'interpréteur dira pourquoi."""

    def check(self, code: Code, name: str, cell: str) -> None:
        raise UnsupportedError(f"lecture de {name}")


def _refuse(code: Code, writer: str) -> None:
    """Note l'auteur de la première écriture dans une case refusée, et le PE actuel."""
    first = f"marks[{Mark.WRITE:d}]"
    with code.block(f"if {writer} < {first}:"):
        code.line(f"{first} = {writer}")
        code.line(f"marks[{Mark.OTHER:d}] = tag")


class ExclusiveWrite(WriteRule):
    """Une case est écrite par un seul PE."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        _refuse(code, writer)


class FirstWrite(WriteRule):
    """La valeur du premier PE est gardée."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        code.line("pass")


class SameWrite(WriteRule):
    """Les valeurs doivent être identiques."""

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        with code.block(f"if {old.state} != {new.state} or "
                        f"({new.state} == {IS_VALUE} and {old.text} != {new.text}):"):
            _refuse(code, writer)


@dataclass(frozen=True)
class MergedWrite(WriteRule):
    """Les valeurs sont fusionnées, dans l'ordre des PE."""

    operator: Callable[[Any, Any], Any]

    def again(self, code: Code, old: Value, new: Value, writer: str) -> None:
        merged = calculate(code, self.operator, old, new)
        if merged.kind is not old.kind:
            raise UnsupportedError("la fusion change de type")
        code.line(f"{old.text} = {merged.text}")


ANY_READ, EXCLUSIVE_READ, NO_READ = AnyRead(), ExclusiveRead(), NoRead()
EXCLUSIVE_WRITE, FIRST_WRITE, SAME_WRITE = ExclusiveWrite(), FirstWrite(), SameWrite()


class _Compiled(WriteRules[WriteRule]):
    """Les règles du code compilé. Les mêmes règles sont égales : on compile une fois."""

    def first(self) -> WriteRule:
        return FIRST_WRITE

    def same(self) -> WriteRule:
        return SAME_WRITE

    def merged(self, operator: Callable[[Any, Any], Any]) -> WriteRule:
        return MergedWrite(known(operator))

    def custom(self) -> WriteRule:
        raise UnsupportedError("une politique d'écriture inconnue")


def read_rule(model: Model) -> ReadRule:
    return ANY_READ if model.concurrent_reads else EXCLUSIVE_READ


def write_rule(model: Model, policy: WritePolicy, ascending: bool) -> WriteRule:
    """La règle de ce modèle et de cette politique.

    :param ascending: le code traite-t-il les PE dans l'ordre de leurs numéros ?
    :raises UnsupportedError: s'il faut l'interpréteur.
    """
    rule = policy.rule(_Compiled())
    if not model.concurrent_writes:
        return EXCLUSIVE_WRITE
    if not ascending:
        raise UnsupportedError("des PE dans l'ordre décroissant")
    return rule
