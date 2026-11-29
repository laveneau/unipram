"""L'accélérateur : il compile avec numba les actions que beaucoup de PE exécutent.

Compiler prend du temps : les petits calculs restent interprétés. Si le code compilé ne peut
pas faire un pas comme Python, l'interpréteur fait ce pas.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from unipram.language.code import (
    BLOCK,
    GLOBALS,
    Access,
    Code,
    Mark,
    Operand,
    ReadRule,
    UnsupportedError,
    WriteRule,
)
from unipram.language.interpreter import Interpreter
from unipram.language.ledger import Signatures
from unipram.language.memory import Cell
from unipram.language.rules import EXCLUSIVE_WRITE, NO_READ, read_rule, write_rule
from unipram.language.steps import Action, Place, Record, Split, Step
from unipram.language.teams import Block, Members, Packed, Team
from unipram.language.turns import BlockRanges, BlockTurns, Turns
from unipram.model import Model

__all__ = ["Accelerator", "Engine", "NoAccelerator", "compiled"]

#: Plus grand que toutes les signatures.
NEVER = (1 << 63) - 1

#: Le plus grand nombre de PE fautifs donnés par une erreur.
MAX_CULPRITS = 1 << 16

Loop = Callable[..., int]


def compiled(function: Loop) -> Loop:
    """La même fonction, compilée par numba."""
    import numba  # long à importer, et souvent inutile

    loop: Loop = numba.njit(nogil=True, error_model="numpy")(function)
    return loop


def _allows(model: Model, access: Access, count: int) -> bool:
    """Autant de PE peuvent-ils utiliser la même case ?"""
    return model.allows(*((count, 0) if access is Access.READ else (0, count)))


def _refuse(step: Step, interpreter: Interpreter, run: Run, access: Access,
            again: Run) -> None:
    """Lève la même erreur que l'interpréteur, pour un accès que le modèle refuse.

    Le premier PE fautif donne les cases possibles. On exécute ensuite de nouveau le code,
    sans modifier la mémoire, pour trouver tous les PE qui utilisent la case.

    :raises AccessViolation: si la case est trouvée.
    """
    first = int(run.marks[access]) - run.base
    for cell in interpreter.trial(step, first).cells(access):
        pes, count = again.users(access, cell)
        if not _allows(interpreter.referee.model, access, count):
            interpreter.forbid(step, cell, access, pes, count)
        if count > 1:  # des valeurs différentes : la politique d'écriture les refuse
            pes = sorted({*pes, int(run.marks[Mark.OTHER]) - run.base})
            interpreter.decide(step, Record(writes=[
                write for pe in pes for write in interpreter.trial(step, pe).writes]))


class Engine:
    """Ce qui peut faire un pas plus vite que l'interpréteur ; par défaut, rien."""

    def step(self, step: Step, interpreter: Interpreter) -> Split | None:
        """Fait un pas comme ``interpreter``, ou ne change rien et retourne ``None``."""
        return None

    def turns(self, place: Place, action: Action) -> Turns | None:
        """Les tours d'une boucle ``for`` dont ``action`` calcule les bornes, ou ``None``."""
        return None


class NoAccelerator(Engine):
    """Tout est interprété."""


class Kernel:
    """Une action compilée, pour certains types de données."""

    def __init__(self, action: Action, operands: Mapping[str, Operand], reads: ReadRule,
                 writes: WriteRule, compiler: Callable[[Loop], Loop]) -> None:
        code = Code(operands, reads, writes)
        action.lower(code)
        names: dict[str, Any] = dict(GLOBALS)
        exec(compile(code.source, "<unipram>", "exec"), names)
        self.loop = compiler(names["kernel"])
        # ne pas garder code : il connaît les données de cette exécution
        self.parameters = list(code.parameters.values())
        self.written = code.written


class Run:
    """Une exécution d'un code compilé par une équipe.

    :param base: la plus petite signature ; celle d'un PE ajoute sa position.
    """

    def __init__(self, kernel: Kernel, operands: Mapping[str, Operand], members: Members,
                 base: int) -> None:
        self.members = members
        self.base = base
        self.marks = np.array([NEVER, NEVER, 0, 0, 0], np.int64)
        self.yes, self.no = np.empty((2, BLOCK), np.uint16)
        self.bounds = np.empty((3, BLOCK), np.int64)
        self.seen = np.empty(BLOCK, np.int64)
        self._loop = kernel.loop
        self._data = [parameter.get(operands[parameter.operand])
                      for parameter in kernel.parameters]

    def users(self, access: Access, cell: Cell) -> tuple[list[int], int]:
        """Les premiers PE qui utilisent cette case, et le nombre total de ces PE."""
        pes: list[int] = []
        count = 0
        for _ in self.blocks(access.site(cell.store), cell.number):
            seen = int(self.marks[Mark.SEEN])
            self.marks[Mark.SEEN] = 0
            pes += self.seen[:min(seen, MAX_CULPRITS - len(pes))].tolist()
            count += seen
        return pes, count

    def blocks(self, site: int = -1, cell: int = -1) -> Iterator[tuple[Block, int]]:
        """Chaque bloc, après son exécution, et le nombre de PE qui répondent oui.

        Ce nombre est négatif si le code refuse ce bloc.

        :param site: la sorte d'accès à surveiller (voir ``Access.site``).
        :param cell: la case à surveiller.
        """
        for start, offsets in self.members.blocks():
            yield (start, offsets), self._loop(
                start, offsets, self.base, self.marks, site, cell, self.seen, self.yes,
                self.no, self.bounds, *self._data)


class Accelerator(Engine):
    """Compile une action quand assez de PE l'ont exécutée.

    Deux durées comptent : le premier import de numba, puis la compilation de chaque action.
    On n'attend pas beaucoup plus longtemps que ce qu'elles coûtent.

    Plusieurs threads peuvent utiliser le même accélérateur.

    :param start: le travail de toutes les actions avant de commencer à compiler.
    :param work: le travail d'une action avant de la compiler.
    :param team: s'il y a moins de PE, un pas est interprété.
    :param compiler: compile la boucle.
    """

    def __init__(self, start: int = 1 << 18, work: int = 1 << 16, team: int = 16,
                 compiler: Callable[[Loop], Loop] = compiled) -> None:
        self._start = start
        self._threshold = work
        self._team = team
        self._compiler = compiler
        self._total = 0
        self._signatures = Signatures()
        self._work: WeakKeyDictionary[Action, int] = WeakKeyDictionary()
        self._kernels: WeakKeyDictionary[Action, dict[Hashable, Kernel | None]] = (
            WeakKeyDictionary())

    def step(self, step: Step, interpreter: Interpreter) -> Split | None:
        team, referee = step.team, interpreter.referee
        if interpreter.observers or not self._is_worth(step.action, len(team.members)):
            return None
        try:
            writes = write_rule(referee.model, referee.writes, team.names.ascending)
            operands = team.names.operands(sorted(step.action.names), step.action.target)
            kernel = self._kernel(step.action, operands, read_rule(referee.model), writes)
        except UnsupportedError:
            return None
        run = self._run(kernel, operands, team)
        yes: list[Block] = []
        no: list[Block] = []
        for (start, offsets), chosen in run.blocks():
            if chosen < 0:
                for pe in (start + offsets.astype(np.int64)).tolist():
                    interpreter.trial(step, pe)  # l'erreur d'un PE, s'il y en a une
                return None
            rest = offsets.size - chosen
            yes.append((start, run.yes[:chosen].copy() if rest else offsets))
            no.append((start, run.no[:rest].copy() if chosen else offsets))
        for access in (Access.WRITE, Access.READ):  # dans l'ordre de l'arbitre
            if run.marks[access] != NEVER:
                if team.names.ascending:
                    _refuse(step, interpreter, run, access, self._run(kernel, operands, team))
                return None
        if step.action.target is not None:
            operands[step.action.target].commit(
                kernel.written, int(run.marks[Mark.WRITTEN]), team.members.positions(),
                len(team.members) == team.names.size)
        return Split(Packed(yes), Packed(no))

    def turns(self, place: Place, action: Action) -> Turns | None:
        team = place.team
        if not self._is_worth(action, len(team.members)):
            return None
        try:
            operands = team.names.operands(sorted(action.names), None)
            kernel = self._kernel(action, operands, NO_READ, EXCLUSIVE_WRITE)
        except UnsupportedError:
            return None
        run = self._run(kernel, operands, team)
        ranges = []
        for (start, offsets), chosen in run.blocks():
            if chosen < 0:
                return None
            first, stop, step = run.bounds[:, :offsets.size].copy()
            length = np.maximum((stop - first + step - np.sign(step)) // step, 0)
            ranges.append(BlockRanges(start, offsets, first, step, length))
        return BlockTurns(team.names, ranges)

    def _is_worth(self, action: Action, size: int) -> bool:
        """Faut-il compiler cette action, que ``size`` PE vont exécuter ?"""
        if size < self._team:
            return False
        self._total += size
        self._work[action] = self._work.get(action, 0) + size
        return self._total >= self._start and self._work[action] >= self._threshold

    def _kernel(self, action: Action, operands: Mapping[str, Operand], reads: ReadRule,
                writes: WriteRule) -> Kernel:
        """L'action compilée : une seule fois pour les mêmes types et les mêmes règles."""
        kernels = self._kernels.setdefault(action, {})
        key = (reads, writes, *(operand.key for operand in operands.values()))
        if key not in kernels:
            kernels[key] = None
            kernels[key] = Kernel(action, operands, reads, writes, self._compiler)
        kernel = kernels[key]
        if kernel is None:
            raise UnsupportedError("déjà essayé")
        return kernel

    def _run(self, kernel: Kernel, operands: Mapping[str, Operand], team: Team) -> Run:
        """Une exécution, avec des signatures qui n'ont jamais servi."""
        return Run(kernel, operands, team.members, self._signatures.take(team.names.size))
