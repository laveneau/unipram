"""A PRAM that runs on a GPU with unigpu: one GPU thread per PE, one kernel per step.

The instruction ``step(pe, ...)`` is rewritten as a kernel (one thread per PE,
``pe = grid(1)``); the end of the kernel is the barrier between two steps. As with
threads, the written arrays are doubled to keep the synchronous semantics of the
PRAM. The same program thus runs on CUDA, OpenCL, Metal, or on the simulator of
unigpu (``device="sim"``).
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
    raise ImportError(
        "GpuPRAM uses another package, unigpu: python -m pip install unigpu (simulator only). "
        "For a GPU, see https://laveneau.github.io/unipram/machines/#gpu") from error

__all__ = ["GpuPRAM"]

_GPU = "pram_gpu"
_SIZE = "pram_nb_pe"


@cache
def _device_function(function: Callable[..., Any]) -> Any:
    """The function compiled for the GPU, only once."""
    return gpu.jit(device=True)(function)


def _device_environment(environment: dict[str, Any], body: tuple[ast.stmt, ...]) -> dict[str, Any]:
    """The environment of the kernel: the Python functions it calls become device functions."""
    environment = dict(environment)
    called = {node.func.id for statement in body for node in ast.walk(statement)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    for name in called:
        value = environment.get(name)
        if isinstance(value, types.FunctionType):
            environment[name] = _device_function(value)
    return environment


def _build_kernel(synchronous: SynchronousStep) -> tuple[Any, SynchronousStep]:
    """The unigpu kernel of an instruction, and the rewritten instruction."""
    name = f"pram_{synchronous.instruction.name}"
    source = synchronous.kernel_source(name, _GPU, _SIZE)
    environment = _device_environment(synchronous.environment, synchronous.body)
    environment[_GPU] = gpu
    return gpu.jit(compile_function(source, name, environment)), synchronous


class GpuPRAM(PRAM):
    """A PRAM where each PE is a GPU thread.

    The machine keeps its device, even if another one is selected later.

    :param device: the unigpu device (``"metal"``, ``"opencl"``, ``"cuda"``,
        ``"sim"``...); by default, the selected one.
    :param block_size: the number of threads per block.
    """

    def __init__(self, device: Any = None, block_size: int = 256) -> None:
        super().__init__()
        self.device = gpu.select_device(device) if device is not None else gpu.get_current_device()
        self.block_size = block_size
        self._kernels = StepCache(_build_kernel)
        self._old: WeakKeyDictionary[PramArray, Any] = WeakKeyDictionary()

    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        """Copy the data to the GPU."""
        with gpu.device_scope(self.device):
            array.storage = gpu.to_device(data)

    def _read(self, array: PramArray) -> np.ndarray:
        """Copy the array from the GPU."""
        with gpu.device_scope(self.device):
            return np.asarray(array.storage.copy_to_host())

    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        """Copy the written arrays, then run the kernel with one thread per PE."""
        kernel, synchronous = self._kernels.get(step)
        values = tuple(self._device_value(a) for a in arguments)
        nb_blocks = (nb_pe + self.block_size - 1) // self.block_size
        with gpu.device_scope(self.device):
            olds = tuple(self._snapshot(array) for array in synchronous.written_arrays(arguments))
            kernel[nb_blocks, self.block_size](np.int32(nb_pe), *values, *olds)

    @staticmethod
    def _device_value(argument: Any) -> Any:
        """Convert an argument to a type that every GPU accepts."""
        if isinstance(argument, PramArray):
            return argument.storage
        if isinstance(argument, bool):
            return np.int32(argument)
        if isinstance(argument, int):
            return np.int32(argument) if -2**31 <= argument < 2**31 else np.int64(argument)
        if isinstance(argument, float):
            return np.float32(argument)  # Apple GPUs do not have float64
        return argument

    def _snapshot(self, array: PramArray) -> Any:
        """Copy an array as it is before the step; the copy's memory is reused."""
        old = self._old.get(array)
        if old is None:
            old = self._old[array] = gpu.device_array(array.size, array.dtype)
        old.copy_to_device(array.storage)
        return old
