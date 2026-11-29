"""PRAM exécutée par ``p`` threads : chaque thread joue plusieurs PE (théorème de Brent).

Un pas de ``n`` PE est découpé en ``p`` blocs contigus de PE, un par thread ; la
fin du pas est une barrière (on attend tous les threads). Les tableaux écrits
pendant le pas sont doublés (voir ``unipram.synchronous``) pour que toutes
les lectures voient la mémoire du début du pas.

Avec un Python classique, le GIL empêche les threads de calculer en même temps :
le résultat est juste, mais il n'y a pas d'accélération. Avec Python 3.14t
(sans GIL), les threads calculent vraiment en parallèle, à condition de ne pas
partager d'objets Python très utilisés (voir ``_private``).
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import pairwise
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from unipram.machine import PRAM, PramArray, Step
from unipram.synchronous import StepCache, SynchronousStep

__all__ = ["ThreadedPRAM"]


def _warn_if_gil() -> None:
    is_enabled = getattr(sys, "_is_gil_enabled", None)  # absente avant Python 3.13
    if is_enabled is None or is_enabled():
        warnings.warn("Le GIL est actif : les threads n'accéléreront pas le code Python pur. "
                      "Utilisez Python 3.14t (sans GIL).", RuntimeWarning, stacklevel=3)


def _private(value: Any) -> Any:
    """Une copie de ``value`` propre au thread : même valeur, autre objet Python.

    Sans GIL, le compteur de références d'un objet utilisé par plusieurs
    threads est modifié par des opérations atomiques sur la même ligne de
    cache. Un tableau NumPy partagé rend 8 threads plus lents qu'un seul ; un
    entier partagé aussi (sauf les petits entiers de -5 à 256 et les
    constantes du code, qui sont immortels). Une vue d'un tableau partage la
    même mémoire, mais c'est un autre objet.
    """
    if isinstance(value, np.ndarray):
        return value.view()
    if type(value) in (int, float):
        return value + 0  # un nouvel objet (sauf pour les petits entiers, immortels)
    return value


def _run_block(function: Callable[..., None], first: int, last: int,
               arguments: tuple[Any, ...]) -> None:
    local = tuple(_private(a) for a in arguments)
    for pe in range(first, last):
        function(pe, *local)


class ThreadedPRAM(PRAM):
    """PRAM dont les PE sont répartis sur ``nb_threads`` threads.

    Le modèle n'est pas vérifié (voir ``unipram.simulated.SimulatedPRAM``) ;
    en CRCW, une écriture simultanée laisse une des valeurs écrites.
    """

    def __init__(self, nb_threads: int | None = None) -> None:
        super().__init__()
        _warn_if_gil()
        self.nb_threads = nb_threads or os.cpu_count() or 1  # None : tous les cœurs
        self._pool = ThreadPoolExecutor(self.nb_threads)
        self._steps = StepCache[SynchronousStep](lambda synchronous: synchronous)
        self._old: WeakKeyDictionary[PramArray, np.ndarray] = WeakKeyDictionary()

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        array.storage = data.copy()

    def _read(self, array: PramArray) -> np.ndarray:
        return np.array(array.storage)

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        synchronous = self._steps.get(step)
        values = tuple(a.storage if isinstance(a, PramArray) else a for a in arguments)
        olds = tuple(self._snapshot(array) for array in synchronous.written_arrays(arguments))
        all_arguments = values + olds

        nb_blocks = min(self.nb_threads, nb_pe)
        bounds = [nb_pe * b // nb_blocks for b in range(nb_blocks + 1)]
        futures = [
            self._pool.submit(_run_block, synchronous.function, first, last, all_arguments)
            for first, last in pairwise(bounds)
        ]
        wait(futures)  # barrière de fin de pas, même si un thread a échoué
        for future in futures:
            future.result()

    def _snapshot(self, array: PramArray) -> np.ndarray:
        old = self._old.get(array)
        if old is None:
            old = self._old[array] = np.empty_like(array.storage)
        np.copyto(old, array.storage)
        return old

    def close(self) -> None:
        self._pool.shutdown()
