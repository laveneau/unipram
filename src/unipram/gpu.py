"""PRAM exécutée sur un GPU avec unigpu : un thread GPU par PE, un noyau par pas.

L'instruction ``step(pe, ...)`` est réécrite en noyau (un thread par PE,
``pe = grid(1)``) ; la fin du noyau sert de barrière entre deux pas. Comme sur
les threads, les tableaux écrits sont doublés pour garder la sémantique
synchrone de la PRAM. Le même programme tourne donc sur CUDA, OpenCL, Metal, ou
sur le simulateur d'unigpu (``device="sim"``).
"""

from __future__ import annotations

import ast
import types
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import unigpu as gpu

from unipram.machine import PRAM, PramArray, Step
from unipram.synchronous import SynchronousStep, compile_function, rewrite

__all__ = ["GpuPRAM"]

_GPU = "pram_gpu"
_SIZE = "pram_nb_pe"


@cache
def _device_function(function: Callable[..., Any]) -> Any:
    """La fonction compilée pour le GPU, une seule fois."""
    return gpu.jit(device=True)(function)


def _device_environment(environment: dict[str, Any], body: tuple[ast.stmt, ...]) -> dict[str, Any]:
    """Environnement du noyau : les fonctions Python appelées deviennent des fonctions device."""
    environment = dict(environment)
    called = {node.func.id for statement in body for node in ast.walk(statement)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    for name in called:
        value = environment.get(name)
        if isinstance(value, types.FunctionType):
            environment[name] = _device_function(value)
    return environment


class GpuPRAM(PRAM):
    """PRAM dont chaque PE est un thread GPU.

    :param device: périphérique unigpu (``"metal"``, ``"opencl"``, ``"cuda"``,
        ``"sim"``...) ; par défaut, celui qui est sélectionné.
    :param block_size: nombre de threads par bloc.
    """

    def __init__(self, device: Any = None, block_size: int = 256) -> None:
        super().__init__()
        self.device = gpu.select_device(device) if device is not None else gpu.get_current_device()
        self.block_size = block_size
        self._kernels: dict[Step, tuple[Any, SynchronousStep]] = {}
        self._old: dict[PramArray, Any] = {}

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        array.storage = gpu.to_device(data)

    def _read(self, array: PramArray) -> np.ndarray:
        return np.asarray(array.storage.copy_to_host())

    def kernel(self, step: Step) -> tuple[Any, SynchronousStep]:
        """Le noyau unigpu de l'instruction, et l'instruction réécrite."""
        cached = self._kernels.get(step)
        if cached is None:
            synchronous = rewrite(step)
            name = f"pram_{synchronous.name}"
            source = synchronous.kernel_source(name, _GPU, _SIZE)
            environment = _device_environment(synchronous.environment, synchronous.body)
            environment[_GPU] = gpu
            kernel = gpu.jit(compile_function(source, name, environment))
            cached = self._kernels[step] = (kernel, synchronous)
        return cached

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        kernel, synchronous = self.kernel(step)
        values = tuple(self._device_value(a) for a in arguments)
        olds = tuple(self._snapshot(array) for array in synchronous.written_arrays(arguments))
        nb_blocks = (nb_pe + self.block_size - 1) // self.block_size
        kernel[nb_blocks, self.block_size](np.int32(nb_pe), *values, *olds)

    @staticmethod
    def _device_value(argument: Any) -> Any:
        if isinstance(argument, PramArray):
            return argument.storage
        if isinstance(argument, bool):
            return np.int32(argument)
        if isinstance(argument, int):
            return np.int32(argument) if -2**31 <= argument < 2**31 else np.int64(argument)
        if isinstance(argument, float):
            return np.float32(argument)  # les GPU Apple n'ont pas de float64
        return argument

    def _snapshot(self, array: PramArray) -> Any:
        old = self._old.get(array)
        if old is None:
            old = self._old[array] = gpu.device_array(array.size, array.dtype)
        old.copy_to_device(array.storage)
        return old
