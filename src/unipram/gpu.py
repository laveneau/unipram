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
from weakref import WeakKeyDictionary

import numpy as np

from unipram._codegen import compile_function
from unipram.machine import PRAM, PramArray, Step
from unipram.synchronous import StepCache, SynchronousStep

try:
    import unigpu as gpu
except ModuleNotFoundError as error:
    raise ImportError('GpuPRAM utilise le paquet unigpu : python -m pip install "unipram[gpu]" '
                      "(metal, cuda, cuda13 ou opencl à la place de gpu, selon votre GPU)"
                      ) from error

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


def _build_kernel(synchronous: SynchronousStep) -> tuple[Any, SynchronousStep]:
    """Le noyau unigpu d'une instruction, et l'instruction réécrite."""
    name = f"pram_{synchronous.instruction.name}"
    source = synchronous.kernel_source(name, _GPU, _SIZE)
    environment = _device_environment(synchronous.environment, synchronous.body)
    environment[_GPU] = gpu
    return gpu.jit(compile_function(source, name, environment)), synchronous


class GpuPRAM(PRAM):
    """PRAM dont chaque PE est un thread GPU.

    La machine garde son périphérique, même si un autre est sélectionné ensuite.

    :param device: périphérique unigpu (``"metal"``, ``"opencl"``, ``"cuda"``,
        ``"sim"``...) ; par défaut, celui qui est sélectionné.
    :param block_size: nombre de threads par bloc.
    """

    def __init__(self, device: Any = None, block_size: int = 256) -> None:
        super().__init__()
        self.device = gpu.select_device(device) if device is not None else gpu.get_current_device()
        self.block_size = block_size
        self._kernels = StepCache(_build_kernel)
        self._old: WeakKeyDictionary[PramArray, Any] = WeakKeyDictionary()

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        with gpu.device_scope(self.device):
            array.storage = gpu.to_device(data)

    def _read(self, array: PramArray) -> np.ndarray:
        with gpu.device_scope(self.device):
            return np.asarray(array.storage.copy_to_host())

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        kernel, synchronous = self._kernels.get(step)
        values = tuple(self._device_value(a) for a in arguments)
        nb_blocks = (nb_pe + self.block_size - 1) // self.block_size
        with gpu.device_scope(self.device):
            olds = tuple(self._snapshot(array) for array in synchronous.written_arrays(arguments))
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
