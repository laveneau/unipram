"""Interface commune des machines PRAM : simulateur, threads et GPU.

Un algorithme PRAM s'écrit une seule fois, en deux parties :

* des **instructions** : une fonction Python ``step(pe, ...)`` exécutée par
  chaque processeur (PE) pendant un pas synchrone ; elle lit et écrit des cases
  de tableaux partagés avec la syntaxe habituelle ``t[i]`` ;
* un **programme** : du code Python ordinaire qui crée les tableaux partagés et
  enchaîne les pas avec ``PRAM.parallel_for`` (« pour i de 0 à n-1 en
  parallèle »).

    def max_step(pe, stride, m):                 # instruction (un PE)
        if pe + stride < m.size:
            m[pe] = max(m[pe], m[pe + stride])

    def maximum(machine, values):                # programme
        m = machine.array(values)
        stride = 1
        while stride < m.size:
            machine.parallel_for(m.size, max_step, stride, m)
            stride *= 2
        return machine.read(m)[0]

    maximum(SimulatedPRAM(Model.CREW), x)    # vérifie le modèle, compte les pas
    maximum(ThreadedPRAM(nb_threads=8), x)   # p threads (théorème de Brent)
    maximum(GpuPRAM(), x)                    # un thread GPU par PE

Toutes les machines ont la même sémantique, celle de la PRAM : pendant un pas,
chaque lecture voit la mémoire du début du pas, et les écritures prennent effet
à la fin du pas. Seul le simulateur vérifie le modèle (EREW, CREW, CRCW) : une
instruction se met au point sur le simulateur, puis s'exécute sur les autres. Un
programme dépend donc de la classe abstraite ``PRAM``, jamais d'une machine.

Une instruction ne contient que ce qu'un noyau GPU accepte : des entiers et des
réels, des opérations arithmétiques, ``if``, ``while``, ``for i in range(...)``,
``min`` et ``max``, des accès ``t[i]`` et ``t.size``. Elle reçoit des nombres et des
tableaux partagés, et n'écrit que dans ces tableaux et ses variables locales
(voir ``unipram.instruction``). Une case vide (le NIL des listes chaînées) est
représentée par ``NIL`` (-1).
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np

from unipram.instruction import Instruction, parse

__all__ = ["NIL", "PRAM", "PramArray", "Step"]

#: Case vide, ou fin de liste chaînée.
NIL = -1

#: Une instruction PRAM : ``step(pe, *arguments)``.
Step = Callable[..., None]

#: Les arguments possibles d'une instruction, en plus des tableaux partagés.
_NUMBERS = (int, float, np.integer, np.floating, np.bool_)


class PramArray:
    """Tableau de la mémoire partagée d'une machine PRAM (une poignée).

    Le contenu est rangé par la machine (liste NumPy, tableau GPU...) ; on le lit
    avec ``PRAM.read``. Dans une instruction, le tableau s'utilise comme un
    tableau NumPy à une dimension : ``t[i]``, ``t.size``.
    """

    def __init__(self, machine: PRAM, name: str, size: int, dtype: np.dtype) -> None:
        self.machine = machine
        self.name = name
        self.size = size
        self.dtype = dtype
        self.storage: Any = None  # rempli par la machine

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"PramArray({self.name}, size={self.size}, dtype={self.dtype})"


class PRAM(ABC):
    """Machine PRAM : mémoire partagée et exécution de pas synchrones.

    Les compteurs suivent les mesures du cours : ``steps`` est le temps
    parallèle (nombre de pas), ``work`` le travail (somme, sur les pas, du
    nombre de PE actifs) et ``processors`` le plus grand nombre de PE
    utilisés dans un pas.
    """

    def __init__(self) -> None:
        self._names = itertools.count()
        self._instructions: dict[Step, Instruction] = {}
        self.steps = 0
        self.work = 0
        self.processors = 0

    # ---- mémoire partagée --------------------------------------------------

    def array(self, values: Sequence[Any] | np.ndarray, dtype: Any = None,
              name: str | None = None) -> PramArray:
        """Crée un tableau partagé initialisé avec ``values``."""
        data = np.array(values, dtype=dtype)
        if data.ndim != 1:
            raise ValueError("la mémoire de la PRAM ne contient que des tableaux à une dimension")
        if data.dtype == np.float64 and dtype is None:
            data = data.astype(np.float32)  # les GPU Apple n'ont pas de float64
        handle = PramArray(self, name or f"t{next(self._names)}", data.size, data.dtype)
        self._allocate(handle, data)
        return handle

    def zeros(self, size: int, dtype: Any = np.int32, name: str | None = None) -> PramArray:
        """Crée un tableau partagé de ``size`` zéros."""
        return self.array(np.zeros(size, dtype), name=name)

    def full(self, size: int, value: Any, dtype: Any = np.int32,
             name: str | None = None) -> PramArray:
        """Crée un tableau partagé de ``size`` cases valant ``value``."""
        return self.array(np.full(size, value, dtype), name=name)

    def read(self, array: PramArray) -> np.ndarray:
        """Copie du contenu d'un tableau (lecture par l'hôte, hors des pas)."""
        self._own(array)
        return self._read(array)

    # ---- exécution ---------------------------------------------------------

    def parallel_for(self, nb_pe: int, step: Step, *arguments: Any) -> None:
        """Un pas synchrone : les PE ``0..nb_pe-1`` exécutent ``step(pe, *arguments)``.

        Les arguments sont des nombres et des tableaux partagés. Un même tableau
        n'est passé qu'une fois. Si plusieurs PE écrivent une même case, une des
        valeurs écrites l'emporte, sauf si la machine en décide autrement (c'est
        une option du simulateur).

        :raises TypeError: si ``step`` n'est pas une instruction (voir
            ``unipram.instruction.parse``), ou si un argument ne convient pas.
        :raises AccessViolation: si la machine contrôle les accès, et que le pas ne
            respecte pas son modèle.
        """
        if nb_pe < 0:
            raise ValueError("le nombre de PE est positif")
        self._check_arguments(self._instruction(step), arguments)
        self.steps += 1
        self.work += nb_pe
        self.processors = max(self.processors, nb_pe)
        if nb_pe > 0:
            self._execute(nb_pe, step, arguments)

    def costs(self) -> str:
        """Résumé des coûts : temps, travail et nombre de processeurs."""
        return f"{self.steps} pas, travail {self.work}, {self.processors} PE au plus"

    # ---- à écrire par chaque machine -----------------------------------------

    @abstractmethod
    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        """Range ``data`` dans la mémoire de la machine (attribut ``array.storage``)."""

    @abstractmethod
    def _read(self, array: PramArray) -> np.ndarray:
        """Copie du contenu de ``array``."""

    @abstractmethod
    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        """Exécute un pas synchrone."""

    # ---- outils --------------------------------------------------------------

    def _instruction(self, step: Step) -> Instruction:
        if step not in self._instructions:
            self._instructions[step] = parse(step)
        return self._instructions[step]

    def _check_arguments(self, instruction: Instruction, arguments: tuple[Any, ...]) -> None:
        name, expected = instruction.name, len(instruction.parameters) - 1
        if len(arguments) != expected:
            raise TypeError(f"{name}() attend {expected} argument(s) après le numéro de PE, "
                            f"{len(arguments)} reçu(s)")
        arrays = [argument for argument in arguments if isinstance(argument, PramArray)]
        for number, argument in enumerate(arguments, start=1):
            if not isinstance(argument, (PramArray, *_NUMBERS)):
                raise TypeError(f"{name}() : l'argument {number} doit être un nombre "
                                "ou un tableau partagé")
        for position in instruction.written_positions:
            if not isinstance(arguments[position], PramArray):
                raise TypeError(f"{name}() : l'argument {position + 1} est écrit ; "
                                "ce doit être un tableau partagé")
        for array in arrays:
            self._own(array)
        if len(set(arrays)) < len(arrays):
            raise ValueError("le même tableau est passé deux fois à une instruction")

    def _own(self, array: PramArray) -> None:
        if array.machine is not self:
            raise ValueError(f"le tableau {array.name} appartient à une autre machine")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027 (facultative : rien à libérer par défaut)
        """Libère les ressources de la machine (threads...)."""
