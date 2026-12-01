"""A PRAM run by ``p`` threads: each thread plays several PEs (Brent's theorem).

A step of ``n`` PEs is cut into ``p`` contiguous blocks of PEs, one per thread. The end
of the step is a barrier: all the threads are waited for. The arrays written during the
step are doubled (see ``unipram.synchronous``), so that all the reads see the memory as
it was at the start of the step.

With classic Python, the GIL prevents the threads from computing at the same time: the
result is right, but there is no speedup. With Python 3.14t (without the GIL), the
threads really compute in parallel, provided that they do not share heavily used Python
objects (see ``_private``).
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
    """Warn that the GIL prevents any speed-up."""
    is_enabled = getattr(sys, "_is_gil_enabled", None)  # does not exist before Python 3.13
    if is_enabled is None or is_enabled():
        warnings.warn("The GIL is enabled: threads will not speed up pure Python code. "
                      "Use Python 3.14t (without the GIL).", RuntimeWarning, stacklevel=3)


def _private(value: Any) -> Any:
    """A copy of ``value`` for this thread: the same value, but another Python object.

    Without the GIL, when several threads use an object, they change its reference count
    with atomic operations on the same cache line. A shared NumPy array makes 8 threads
    slower than one. So does a shared integer, except the small integers from -5 to 256
    and the constants of the code, which are immortal. A view of an array uses the same
    memory, but it is another object.
    """
    if isinstance(value, np.ndarray):
        return value.view()
    if type(value) in (int, float):
        return value + 0  # a new object (except for small integers, which are immortal)
    return value


def _run_block(function: Callable[..., None], first: int, last: int,
               arguments: tuple[Any, ...]) -> None:
    """Run the PEs from ``first`` to ``last`` (excluded), one after another."""
    local = tuple(_private(a) for a in arguments)
    for pe in range(first, last):
        function(pe, *local)


class ThreadedPRAM(PRAM):
    """A PRAM whose PEs are shared out among ``nb_threads`` threads.

    The model is not checked: use ``SimulatedPRAM`` first. If several PEs write to the
    same cell, it contains one of the written values.

    :param nb_threads: by default, as many as there are cores.
    """

    def __init__(self, nb_threads: int | None = None) -> None:
        super().__init__()
        _warn_if_gil()
        self.nb_threads = nb_threads or os.cpu_count() or 1  # None: all the cores
        self._pool = ThreadPoolExecutor(self.nb_threads)
        self._steps = StepCache[SynchronousStep](lambda synchronous: synchronous)
        self._old: WeakKeyDictionary[PramArray, np.ndarray] = WeakKeyDictionary()

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        """Copy the data."""
        array.storage = data.copy()

    def _read(self, array: PramArray) -> np.ndarray:
        """Return a copy of the array."""
        return np.array(array.storage)

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        """Copy the written arrays, then share the PEs between the threads."""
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
        wait(futures)  # the barrier at the end of the step, even if a thread failed
        for future in futures:
            future.result()

    def _snapshot(self, array: PramArray) -> np.ndarray:
        """Copy an array as it is before the step; the copy's memory is reused."""
        old = self._old.get(array)
        if old is None:
            old = self._old[array] = np.empty_like(array.storage)
        np.copyto(old, array.storage)
        return old

    def close(self) -> None:
        """Stop the threads."""
        self._pool.shutdown()
