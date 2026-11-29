"""Lire un algorithme écrit dans le langage du cours, et l'exécuter sur une PRAM idéale."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from unipram.accesses import Referee
from unipram.language.accelerator import Accelerator, Engine
from unipram.language.cells import ListCells, from_array
from unipram.language.interpreter import Interpreter
from unipram.language.memory import Array, Symbol, symbol
from unipram.language.nodes import Length, Operation, Procedure
from unipram.language.parser import parse
from unipram.language.reports import LanguageObserver
from unipram.language.runtime import Costs, Machine
from unipram.model import Model
from unipram.writes import ArbitraryWrite, WritePolicy

__all__ = ["Algorithm", "Outcome"]

_BUILTINS: dict[str, Symbol] = {
    "abs": Operation("abs", abs), "len": Length(),
    "max": Operation("max", max), "min": Operation("min", min)}

#: Les exécutions partagent le code compilé.
_ENGINE = Accelerator()


@dataclass(frozen=True)
class Outcome:
    """Le résultat d'une exécution : la valeur de ``return``, les tableaux et les coûts."""

    result: Any
    arrays: dict[str, list[Any]]
    costs: Costs


class Algorithm:
    """Les procédures d'un texte ; la dernière est l'algorithme à lancer."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.procedures = parse(source, _BUILTINS)

    @classmethod
    def read(cls, path: str | Path) -> Algorithm:
        """L'algorithme écrit dans un fichier."""
        return cls(Path(path).read_text(encoding="utf-8-sig"))

    @property
    def main(self) -> Procedure:
        """La dernière procédure du texte."""
        return list(self.procedures.values())[-1]

    @property
    def is_empty(self) -> bool:
        """L'algorithme reste-t-il à écrire (seulement ``pass`` et des textes) ?"""
        return self.main.is_empty

    def run(self, *arguments: Any, model: Model = Model.EREW,
            writes: WritePolicy | None = None, observers: Iterable[LanguageObserver] = (),
            max_steps: int = 1_000_000, engine: Engine = _ENGINE) -> Outcome:
        """Exécute l'algorithme.

        :param arguments: un par paramètre ; une liste ou un tableau NumPy devient un
            tableau partagé, une fonction devient une opération.
        :param max_steps: arrête une boucle infinie.
        :param engine: accélère les grands calculs, sans changer les résultats ;
            ``NoAccelerator()`` interprète tout.
        :raises AccessViolation: si un pas ne respecte pas ``model``.
        :raises PramRuntimeError: si une instruction ne peut pas être exécutée.
        """
        main = self.main
        if len(arguments) != len(main.parameters):
            raise TypeError(f"{main.name} attend {len(main.parameters)} argument(s) "
                            f"({', '.join(main.parameters)}), {len(arguments)} reçu(s)")
        values = [_share(name, value)
                  for name, value in zip(main.parameters, arguments, strict=True)]
        referee = Referee(model, writes or ArbitraryWrite())
        machine = Machine(Interpreter(referee, observers), engine, max_steps)
        result = main.run(machine, values)
        arrays = {value.name: value.cells.to_list()
                  for value in values if isinstance(value, Array)}
        return Outcome(result.cells.to_list() if isinstance(result, Array) else result,
                       arrays, machine.costs)


def _share(name: str, value: Any) -> Symbol:
    if isinstance(value, np.ndarray) and value.ndim:
        return Array(name, from_array(value))
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()  # un nombre Python, qui ne déborde pas
    if isinstance(value, (list, tuple)):
        return Array(name, ListCells(value))
    if isinstance(value, Algorithm):
        return value.main
    return Operation(name, value) if callable(value) else symbol(name, value)
