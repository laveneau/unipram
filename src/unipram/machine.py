"""The common interface of the PRAM machines: simulator, threads and GPU.

A PRAM algorithm is written only once, in two parts:

* **instructions**: a Python function ``step(pe, ...)`` that each processor (PE)
  runs during a synchronous step; it reads and writes cells of shared arrays with
  the usual syntax ``t[i]``;
* a **program**: ordinary Python code that creates the shared arrays and runs the
  steps one after the other with ``PRAM.parallel_for`` ("for i from 0 to n-1 in
  parallel").

    def max_step(pe, stride, m):                 # instruction (one PE)
        if pe + stride < m.size:
            m[pe] = max(m[pe], m[pe + stride])

    def maximum(machine, values):                # program
        m = machine.array(values)
        stride = 1
        while stride < m.size:
            machine.parallel_for(m.size, max_step, stride, m)
            stride *= 2
        return machine.read(m)[0]

    maximum(SimulatedPRAM(Model.CREW), x)    # checks the model, counts the steps
    maximum(ThreadedPRAM(nb_threads=8), x)   # p threads (Brent's theorem)
    maximum(GpuPRAM(), x)                    # one GPU thread per PE

All machines have the semantics of the PRAM: during a step, each read sees the
memory as it was at the start of the step, and the writes take effect at its end.
Only the simulator checks the model (EREW, CREW, CRCW): debug an instruction on the
simulator, then run it on the other machines. A program thus depends on the abstract
class ``PRAM``, never on a given machine.

An instruction only contains what a GPU kernel accepts: integers and real numbers,
arithmetic operations, ``if``, ``while``, ``for i in range(...)``, ``min`` and
``max``, accesses ``t[i]`` and ``t.size``. It receives numbers and shared arrays, and
only writes to these arrays and to its local variables. It uses no outside array (see
``unipram.instruction``). An empty cell (the NIL of linked lists) is represented by
``NIL`` (-1).
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, MutableMapping, MutableSequence, Sequence
from typing import Any, Self

import numpy as np

from unipram.display import counted
from unipram.instruction import Instruction, captured, parse

__all__ = ["NIL", "PRAM", "PramArray", "Step"]

#: An empty cell, or the end of a linked list.
NIL = -1

#: A PRAM instruction: ``step(pe, *arguments)``.
Step = Callable[..., None]

#: The possible arguments of an instruction, besides shared arrays.
_NUMBERS = (int, float, np.integer, np.floating, np.bool_)


class PramArray:
    """An array in the shared memory of a machine; ``PRAM.array`` creates it.

    The machine stores its contents (NumPy array, GPU array...); read them with
    ``PRAM.read``. In an instruction, use the array like a one-dimensional NumPy
    array: ``t[i]``, ``t.size``.

    :ivar name: its name, in the messages.
    :ivar size: its number of cells.
    :ivar dtype: the NumPy type of its cells.
    """

    def __init__(self, machine: PRAM, name: str, size: int, dtype: np.dtype) -> None:
        self.machine = machine
        self.name = name
        self.size = size
        self.dtype = dtype
        self.storage: Any = None  # filled by the machine

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"PramArray({self.name}, size={self.size}, dtype={self.dtype})"


#: An instruction cannot read these outside values: nothing would check their reads.
_CONTAINERS = (PramArray, np.ndarray, MutableSequence, MutableMapping)


class PRAM(ABC):
    """A PRAM machine: a shared memory that runs synchronous steps.

    :ivar steps: the number of steps, which is the parallel time.
    :ivar work: the sum of the numbers of PEs of all the steps.
    :ivar processors: the largest number of PEs in one step.
    """

    def __init__(self) -> None:
        self._names = itertools.count()
        self._instructions: dict[Step, Instruction] = {}
        self.steps = 0
        self.work = 0
        self.processors = 0

    # ---- shared memory -----------------------------------------------------

    def array(self, values: Sequence[Any] | np.ndarray, dtype: Any = None,
              name: str | None = None) -> PramArray:
        """Create a shared array.

        :param values: its values, which are copied.
        :param dtype: the NumPy type of the cells; by default, the type that NumPy
            chooses, but ``float32`` instead of ``float64``.
        :param name: its name, in the messages; by default ``t0``, ``t1``...
        :raises ValueError: if ``values`` does not have exactly one dimension.
        """
        data = np.array(values, dtype=dtype)
        if data.ndim != 1:
            raise ValueError("the PRAM memory only contains one-dimensional arrays")
        if data.dtype == np.float64 and dtype is None:
            data = data.astype(np.float32)  # Apple GPUs do not have float64
        handle = PramArray(self, name or f"t{next(self._names)}", data.size, data.dtype)
        self._allocate(handle, data)
        return handle

    def zeros(self, size: int, dtype: Any = np.int32, name: str | None = None) -> PramArray:
        """Create a shared array of ``size`` zeros."""
        return self.array(np.zeros(size, dtype), name=name)

    def full(self, size: int, value: Any, dtype: Any = np.int32,
             name: str | None = None) -> PramArray:
        """Create a shared array of ``size`` cells that contain ``value``."""
        return self.array(np.full(size, value, dtype), name=name)

    def read(self, array: PramArray) -> np.ndarray:
        """A copy of the contents of an array (the host reads it, outside the steps)."""
        self._own(array)
        return self._read(array)

    # ---- execution ---------------------------------------------------------

    def parallel_for(self, nb_pe: int, step: Step, *arguments: Any) -> None:
        """One synchronous step: the PEs ``0..nb_pe-1`` run ``step(pe, *arguments)``.

        If several PEs write to the same cell, one of the written values wins, unless
        the machine decides otherwise (an option of the simulator).

        :param nb_pe: the number of PEs.
        :param step: the instruction.
        :param arguments: numbers and shared arrays; an array can be passed only once.
        :raises TypeError: if ``step`` does not follow the rules of an instruction, or if
            an argument is neither a number nor a shared array.
        :raises ValueError: if the number of PEs is negative, or if an array is passed
            twice or belongs to another machine.
        :raises AccessViolation: if the machine checks the accesses and the step does
            not respect its model.
        """
        if nb_pe < 0:
            raise ValueError("the number of PEs cannot be negative")
        instruction = self._instruction(step)
        self._check_outside(instruction, captured(step))
        self._check_arguments(instruction, arguments)
        self.steps += 1
        self.work += nb_pe
        self.processors = max(self.processors, nb_pe)
        if nb_pe > 0:
            self._execute(nb_pe, step, arguments)

    def costs(self) -> str:
        """A summary of the costs: time, work and number of processors."""
        return (f"{counted(self.steps, 'step')}, work {self.work}, "
                f"at most {counted(self.processors, 'PE')}")

    # ---- to be written by each machine -----------------------------------------

    @abstractmethod
    def _allocate(self, array: PramArray, data: np.ndarray) -> None:
        """Store ``data`` in the memory of the machine (attribute ``array.storage``)."""

    @abstractmethod
    def _read(self, array: PramArray) -> np.ndarray:
        """A copy of the contents of ``array``."""

    @abstractmethod
    def _execute(self, nb_pe: int, step: Step, arguments: tuple[Any, ...]) -> None:
        """Run one synchronous step."""

    # ---- tools ---------------------------------------------------------------

    def _instruction(self, step: Step) -> Instruction:
        """Return the analysed instruction; each one is analysed only once."""
        if step not in self._instructions:
            self._instructions[step] = parse(step)
        return self._instructions[step]

    def _check_outside(self, instruction: Instruction, values: Mapping[str, Any]) -> None:
        """Refuse an instruction that uses an outside array, list or dictionary."""
        for name in instruction.outside:
            if isinstance(values.get(name), _CONTAINERS):
                raise TypeError(f"{instruction.name}(): {name} is an array, a list or a "
                                "dictionary defined outside; pass a shared array as an "
                                "argument instead")

    def _check_arguments(self, instruction: Instruction, arguments: tuple[Any, ...]) -> None:
        """Check the number and types of the arguments, and who owns the arrays."""
        name, expected = instruction.name, len(instruction.parameters) - 1
        if len(arguments) != expected:
            raise TypeError(f"{name}() expects {expected} argument(s) after the PE number, "
                            f"got {len(arguments)}")
        arrays = [argument for argument in arguments if isinstance(argument, PramArray)]
        for number, argument in enumerate(arguments, start=1):
            if not isinstance(argument, (PramArray, *_NUMBERS)):
                raise TypeError(f"{name}(): argument {number} must be a number "
                                "or a shared array")
        for position in instruction.written_positions:
            if not isinstance(arguments[position], PramArray):
                raise TypeError(f"{name}(): argument {position + 1} is written; "
                                "it must be a shared array")
        for array in arrays:
            self._own(array)
        if len(set(arrays)) < len(arrays):
            raise ValueError("the same array is passed twice to an instruction")

    def _own(self, array: PramArray) -> None:
        """Check that the array belongs to this machine."""
        if array.machine is not self:
            raise ValueError(f"the array {array.name} belongs to another machine")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027 (optional: nothing to release by default)
        """Release the resources of the machine (threads...)."""
